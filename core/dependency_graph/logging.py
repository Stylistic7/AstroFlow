import socket
import time
import traceback
import structlog
import functools
from collections.abc import Callable
from typing import Any, Optional


# Captured structlog event dicts can carry arbitrarily large objects (a
# logged Graph, Stack or MetadataDict), which made single entries 100+ MB.
# Everything is turned into bounded text before it reaches the cache: the
# record is only ever shown as text.
_LOG_FIELD_MAX = 4000
_LOG_MAX_ENTRIES = 1000


def stringify(v: Any) -> str:
    if isinstance(v, str):
        return v
    try:
        return repr(v)
    except Exception:
        return f"<unreprable {type(v).__name__}>"


def truncate(s: str) -> str:
    if len(s) <= _LOG_FIELD_MAX:
        return s
    return s[:_LOG_FIELD_MAX] + f"…[+{len(s) - _LOG_FIELD_MAX} chars]"


def _bounded_logs(logs: list) -> list:
    out: list = []
    if len(logs) > _LOG_MAX_ENTRIES:
        out.append({"event": f"[{len(logs) - _LOG_MAX_ENTRIES} earlier entries elided]"})
    for e in logs[-_LOG_MAX_ENTRIES:]:
        if isinstance(e, dict):
            out.append({k: truncate(stringify(v)) for k, v in e.items()})
        else:
            out.append({"event": truncate(stringify(e))})
    return out


def run_key(name: str, call_hash: str) -> tuple:
    """Where the record of a step's run is kept: beside its cached result,
    under the same name and call hash. A step whose result is found in the
    cache is not run, so its record stays the one of the run that made it."""
    return ("node_run", name, call_hash)


def node_report(cache, node_id: str, run: Optional[str] = None) -> Optional[dict]:
    """What is known of one step, for the dialog a click on it opens: how it
    ended in the last pass that reached it (`workflow_graph_adapter.
    store_node_status`), and the record of the run that made its result
    (when, where, how long, its logs), whenever that was. Read from `cache`.

    `node_id` is a skeleton id; `run` is the node's `options.run`,
    `<op>/<call hash>`. A step inside a subgraph that was skipped whole has
    only the second: no pass of this session reached it."""
    report = dict(cache.get(("node_status", node_id.partition("@")[0])) or {})
    if run:
        name, _, call_hash = run.partition("/")
        made = cache.get(run_key(name, call_hash)) or {}
        for field in ("at", "elapsed_s", "host", "logs"):
            if field in made:
                report[field] = made[field]
        # The worker's own traceback, when the run it describes is the one
        # that failed this pass.
        if "exception" in report and "stack_trace" in made:
            report["stack_trace"] = made["stack_trace"]
    return report or None


def _print_first_line(fn_name: str, event_dict: dict) -> None:
    """Echo the first structlog event of a captured task to stdout.

    Heavyweight `@capture_logs`-wrapped functions tend to open with a
    `log.info(...)` describing what they're about to do (which stack,
    which mosaic, which target). Surfacing that single line gives
    real-time visibility into "what's running right now" without
    drowning the terminal in every subsequent event from every task.
    Ray forwards stdout to the driver, so the user sees it directly.
    """
    msg = event_dict.get("event", "")
    extras = " ".join(f"{k}={v!r}" for k, v in event_dict.items() if k != "event")
    suffix = f" {extras}" if extras else ""
    print(f"[{fn_name}] {msg}{suffix}", flush=True)


def _concerns_keys_for(func: Callable, args: tuple, kwargs: dict) -> list[tuple]:
    """Per-object cache keys to side-write concerns under.

    Only artifact-producing ops surface concerns per-object — concerns
    originate in the stacking producers (the `concerns.warn/error`
    callers), and `/api/concerns/<object>` reads them per Stack/Mosaic.
    Non-producer tasks (UI prep, identification) keep their concerns in
    the per-call log only.

    The producer's first positional arg is the entity. We key under
    `('concerns', type(entity).__name__, entity.stable_hash)`. Mosaic
    producers carry a `filter` second arg we splice in to match the
    `/api/concerns/<mosaic>` lookup shape.

    Returns one key (the producer's entity key). Empty list if the op
    isn't a registered producer, has no positional args, or its first
    arg has no `stable_hash` to attribute concerns to.

    The stored value is `{op_name: [concerns...]}` so distinct ops
    that contribute to the same object don't overwrite each other.
    """
    if not args:
        return []
    entity = args[0]
    stable_hash = getattr(entity, "stable_hash", None)
    if not stable_hash:
        return []
    from products.registry import _producers
    if not getattr(func, "_reports_concerns", False) and not any(
        func.__name__ == w.__name__
        for wrappers in _producers.values()
        for w in wrappers
    ):
        return []
    type_name = type(entity).__name__
    # Mosaic-keyed concerns include the filter (`/api/concerns/mosaic`
    # passes `?filter=H`; that filter is part of the key shape the
    # endpoint constructs). Detect by the second positional arg being
    # a string — the per-filter convention.
    if type_name == "Mosaic" and len(args) >= 2 and isinstance(args[1], str):
        identity_key = f"{stable_hash}_{args[1]}"
    else:
        identity_key = stable_hash
    return [("concerns", type_name, identity_key)]


def make_capture_logs_decorator(cache):
    """Create a @capture_logs decorator that keeps a record of each run in
    the given cache, at `run_key(function name, call hash)`:

        {"at": when it started (epoch seconds), "elapsed_s", "host",
         "logs": its structlog events, bounded,
         "exception", "stack_trace": only when it raised}

    The first event of each captured task echoes to stdout for real-time
    visibility. Events tagged with a `_concern` field are also side-written
    to per-object keys ("concerns", object_type, level, impl, object_key)
    so the UI can look them up by the produced object's identity rather
    than by call hash.

    `call_hash(*args, **kwargs)` is the hash the step's result is cached
    under (`@node` passes its own), so the record and the result share a key.
    """
    def decorator(
        func: Callable = None,
        *,
        call_hash: Optional[Callable[..., str]] = None,
    ):
        # Support both @capture_logs and @capture_logs(call_hash=...)
        if func is None:
            return lambda f: decorator(f, call_hash=call_hash)

        def key_of(args, kwargs) -> str:
            if call_hash is not None:
                return call_hash(*args, **kwargs)
            from hashing import hash_call, hash_source_code
            return hash_call(hash_source_code(func), *args, **kwargs)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any):
            captured_logs = []
            first_emitted = False

            def log_capture_processor(_, __, event_dict):
                nonlocal first_emitted
                captured_logs.append(event_dict)
                if not first_emitted:
                    first_emitted = True
                    _print_first_line(func.__name__, event_dict)
                return event_dict

            structlog.configure(
                processors=[
                    log_capture_processor,
                    structlog.processors.add_log_level,
                    structlog.processors.TimeStamper(fmt="iso"),
                    structlog.processors.JSONRenderer(),
                ],
                logger_factory=structlog.stdlib.LoggerFactory(),
                wrapper_class=structlog.make_filtering_bound_logger(10),
            )

            run = {"at": time.time(), "host": socket.gethostname().removesuffix(".local")}
            try:
                result = func(*args, **kwargs)
            except BaseException as e:
                run["exception"] = truncate(stringify(e))
                run["stack_trace"] = traceback.format_exc()
                raise
            finally:
                structlog.reset_defaults()
                run["elapsed_s"] = time.time() - run["at"]
                run["logs"] = _bounded_logs(captured_logs)
                try:
                    cache[run_key(func.__name__, key_of(args, kwargs))] = run
                except Exception as e:      # a record never fails the step it describes
                    print(f"### run record of {func.__name__} not kept: {e!r}")

                # Always overwrite this op's slot in the per-object
                # concerns dict (even with []) so a successful re-run
                # that emitted no concerns clears the previous run's.
                # `or_equals` is the ContextActor's atomic dict merge, so
                # the write lands in the head's store — the one
                # `/api/concerns` reads — from any node; a worker has no
                # cache of its own to write. Empty for non-producers (see
                # `_concerns_keys_for`).
                concern_keys = _concerns_keys_for(func, args, kwargs)
                if concern_keys:
                    from context import context
                    concerns = [e for e in captured_logs if e.get("_concern")]
                    for key in concern_keys:
                        context.or_equals(key, {func.__name__: concerns})

            return result

        return wrapper

    return decorator
