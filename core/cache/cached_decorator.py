"""Single-concern: cache a function's results.

`cached.remote(func, *, canonical_call_hash, **ray_opts)` builds a Ray-
remote wrapper that:

1. Computes a cache key from args via `canonical_call_hash(*args, **kwargs)`.
2. Returns the cached result if present.
3. Otherwise runs `func`, stores the result under that key, and returns it.

WHERE the check runs: steps 1-3 are ALL inside the Ray task body — a
`.remote()` call ships the lookup to whatever worker Ray schedules; it does
NOT check on the driver first. Callers that want a dispatch-free hit use
`wrapper.cached_value` (a read-only probe): the graph executor's
`_complete_if_cached` does exactly that before submitting any node, which is
what makes reruns over cached work fast — a remote "hit" on a `max_calls=1`
op would cost a full worker boot just to read one entry.

That's the entire concern. There is no filename construction, no content-
hash stamping, no identity routing, no narrowing logic — all of those are
image-lifecycle concerns owned elsewhere (`makes_image_wrap`) and
orchestrated by `@node`, which passes the resulting `canonical_call_hash`
closure in.

This file used to interleave caching with the call-hash construction and
the on-disk filename_fn build. Those were folded out so that this module
can't silently disagree with the filename about which call_hash it's
using — the only call_hash that exists is the one its caller provides.
"""
import ray
import inspect
from functools import wraps
from typing import Any, Callable, Optional, get_origin, TypeVar, Generic
from pathlib import Path
import time
import objsize
from beartype import beartype as _beartype
from dataclasses import dataclass
from ray.runtime_context import get_runtime_context

from cache.context_ref import ContextRef, strip_refs
from cache.types import NeverRun
from protocols import CacheProtocol


import os
TRACE_TASKS = os.environ.get("ASTROFLOW_TRACE_TASKS", "") == "1"


T = TypeVar("T")


@dataclass(frozen=True)
class Injected(Generic[T]):
    value: T


def _cached_path_missing(cached: Any) -> Optional[Path]:
    """If `cached` represents a file path that no longer exists on disk,
    return the missing path; otherwise None.

    Handles bare Path / FitsFilePath / XisfFilePath / TiffFilePath
    (all subclass `Path`) plus `WithSidecar` wrappers around them, and
    any result type carrying a `.filename: Path` (e.g. ImageMetadata).

    Lets the cache self-heal when an output file gets deleted out from
    under us — the next read on a stale entry is treated as a miss.
    """
    from file_io.types import WithSidecar
    if isinstance(cached, WithSidecar):
        cached = cached.path
    if not isinstance(cached, Path):
        # A str filename counts too: an ImageMetadata whose filename was a
        # plain string slipped past this check and served a hit for a
        # product the orphan sweep had removed (2026-10-28).
        inner = getattr(cached, "filename", None)
        if isinstance(inner, (Path, str)) and inner:
            cached = Path(inner)
        else:
            return None
    return cached if not cached.exists() else None


def _scratch_file(cached: Any) -> Optional[Path]:
    """A cached result's file when it lies in scratch (`file_io.scratch`)."""
    from file_io.scratch import in_scratch
    from file_io.types import WithSidecar
    if isinstance(cached, WithSidecar):
        cached = cached.path
    if not isinstance(cached, Path):
        cached = getattr(cached, "filename", None)
    if isinstance(cached, (Path, str)) and cached and in_scratch(cached):
        return Path(cached)
    return None


def _witness_carrier(result: Any, bound: inspect.BoundArguments) -> Optional[Path]:
    """The file a witness belongs to: the result's own when it carries one
    (`plate_solve_image(image)` returns `image`), else the first argument's
    (`analyze_master(master) -> dict`, `channel_psf(channel) -> PsfWidth`)."""
    for carrier in (result, *bound.args, *bound.kwargs.values()):
        inner = getattr(carrier, "filename", None)
        if isinstance(inner, (Path, str)) and inner:
            return Path(inner)
    return None


def _witness_key(op: str) -> str:
    return f"witness:{op}"


def _witness_missing(op: str, cached: Any, bound: inspect.BoundArguments,
                     call_hash: str) -> Optional[Path]:
    """The file whose sidecar no longer witnesses this call, or None.

    An op whose result is not a file of its own — a plate solution, a
    master's analysis, a PSF width — cannot be caught by
    `_cached_path_missing`: when its input file is RE-MADE under the same
    call (2026-12-10: 661 masters deleted and re-integrated, Siril choosing
    other reference frames), the entry and the file both still exist and the
    hit serves the result for the OLD pixels. So such an op stamps the call
    hash it ran under into the carrier's sidecar (`_write_witness`); a re-made
    file has a fresh sidecar, and the entry is a miss until the op has run
    again on the new pixels."""
    path = _witness_carrier(cached, bound)
    if path is None:
        return None
    from file_io.sidecar import get_section
    return None if call_hash in _witnessed(get_section(path, _witness_key(op))) else path


def _witnessed(stamp: Any) -> list[str]:
    """The calls a sidecar's stamp vouches for. One file can carry many calls
    of one op: `fit_flat_gain(stack, star_flat, ...)` stamps the group's flat
    once per stack, and while the stamp held a single call each stack's fit
    erased the one before it, so all but the last ran again on every pass
    (236 fits of ~71 s, 2026-12-13). Stamps from before that name one call."""
    if not isinstance(stamp, dict):
        return []
    return stamp.get("call_hashes") or [stamp["call_hash"]]


def _write_witness(op: str, result: Any, bound: inspect.BoundArguments, call_hash: str) -> None:
    path = _witness_carrier(result, bound)
    if path is None:
        print(f"### witness: {op} declares sidecar_witness but neither its result nor an "
              f"argument carries a file; nothing to stamp")
        return
    from file_io.sidecar import update_sidecar
    key = _witness_key(op)

    def add(root: dict) -> None:
        calls = _witnessed(root["astroflow"].get(key))
        root["astroflow"][key] = {"call_hashes": calls if call_hash in calls else [*calls, call_hash]}

    update_sidecar(path, add)


class MissingInjectedValueError(Exception):
    pass


_MISSING = object()  # sentinel: a cache miss, distinct from a stored None

# Resolved cache handles, one per provider, PER PROCESS. A module global on
# purpose: the `inner` a decorator builds is a nested function Ray must pickle
# by value, closure and all, and a handle memoized in that closure rides to
# every worker — a `diskcache.Cache` bound to the head's cache PATH, which
# then opens that path on whatever machine the task lands on. Found
# 2026-09-14: the MacBook held 170k @node results in a local cache the head
# never saw, and re-did each one that was later placed on the head. A
# module-level function is pickled by reference, so a worker resolves for
# itself (`_head_aware_cache` -> the ContextActor off the head).
_RESOLVED: dict = {}


def _cache_for(cache_provider: Callable[[], "CacheProtocol"]) -> "CacheProtocol":
    cache = _RESOLVED.get(cache_provider)
    if cache is None:
        cache = _RESOLVED[cache_provider] = cache_provider()
    return cache


def _is_head_node() -> bool:
    """True iff this process runs on the node carrying the canonical
    diskcache. Detected via the head-only `diskcache` custom resource —
    the same invariant the orchestrator actors pin on. (The prior
    `node:__internal_head__` marker isn't reliably published in this Ray
    version; see ray_init.py.) Returns False if the node can't be located,
    which safely routes cache access to the canonical ContextActor."""
    node_id = get_runtime_context().get_node_id()
    for n in ray.nodes():
        if n["NodeID"] == node_id:
            return "diskcache" in n.get("Resources", {})
    return False


# Whether THIS worker process runs on the head node that owns the canonical
# diskcache. Constant for a process's lifetime, so compute it once (the check
# does a `ray.nodes()` RPC) and reuse.
_PROCESS_IS_HEAD: Optional[bool] = None


def _declared_or_call_hash(wrapper, call_hash: str, args: tuple) -> str:
    """A `declares_identity` op's handle carries the identity its output
    ALREADY declared on disk, when there is one, so trace-time path
    prediction agrees with what the run will key on. Falls back to the call
    hash when the file is absent (the op has not run under this key yet) —
    conservative, and symmetric with `preflight._dep_identity`."""
    try:
        from file_io.generic import read_declared_content_hash
        path = Path(str(wrapper.filename_fn(*args)))
        if path.exists():
            return read_declared_content_hash(path) or call_hash
    except Exception:
        pass
    return call_hash


def _log_node_exec(
    op: str,
    call_hash: str,
    outcome: str,
    elapsed_s: Optional[float] = None,
    result: Any = None,
    size_mb: Optional[float] = None,
) -> None:
    """Emit one structured `### node_exec` record per real (non-dry-run) node
    call. Grepping/parsing `### node_exec` then surfaces a broad class of
    execution problems, not just today's re-run hunt:

        field      what it catches
        op         which operation ran.
        call_hash  the cache key. Same (op, call_hash) with outcome=miss more
                   than once => a cache-miss RE-RUN (memo not hit). Many
                   *distinct* call_hashes for one op => upstream content-hash
                   INSTABILITY (a determinism leak feeding the trace).
        outcome    hit | miss — the cache hit rate; a low rate is wasted compute.
        node,pid   which machine / worker ran it. Two misses of one call_hash on
                   different `node`s => per-machine diskcache divergence
                   (HEAD-PINNING); `pid` isolates a single bad worker.
        head       ran on the head (canonical-cache) node or not — off-head
                   misses that then re-run elsewhere are the head-pinning smell.
        elapsed_s  run time — outliers flag slow ops, hangs, perf regressions.
        result_mb  result size — outliers flag memory bloat / oversized cache.
        rtype,out  result type and output path — a miss whose `out` file is then
                   absent flags a producer that didn't write, or reclaim churn.

    Never raises — telemetry must never break the pipeline."""
    global _PROCESS_IS_HEAD
    try:
        node = str(get_runtime_context().get_node_id())[:12]
    except Exception:
        node = "?"
    if _PROCESS_IS_HEAD is None:
        try:
            _PROCESS_IS_HEAD = _is_head_node()
        except Exception:
            _PROCESS_IS_HEAD = False
    out = "-"
    try:
        r = result
        from file_io.types import WithSidecar
        if isinstance(r, WithSidecar):
            r = r.path
        if isinstance(r, Path):
            out = str(r)
        elif getattr(r, "filename", None) is not None:
            out = str(r.filename)
    except Exception:
        pass
    print(
        f"### node_exec op={op} call_hash={call_hash} outcome={outcome} "
        f"node={node} pid={os.getpid()} head={_PROCESS_IS_HEAD} "
        f"elapsed_s={f'{elapsed_s:.3f}' if elapsed_s is not None else '-'} "
        f"result_mb={f'{size_mb:.2f}' if size_mb is not None else '-'} "
        f"rtype={type(result).__name__ if result is not None else '-'} out={out}"
    )


def _bind_args(
    func: Callable, args: tuple, kwargs: dict, injected_context: Optional[dict]
) -> inspect.BoundArguments:
    sig = inspect.signature(func)
    bound = sig.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    for name, param in sig.parameters.items():
        if (
            get_origin(param.annotation) == Injected
            and name not in bound.arguments
        ):
            if injected_context is None or name not in injected_context:
                raise MissingInjectedValueError(
                    f"Missing injected argument: {name}"
                )
            bound.arguments[name] = Injected(value=injected_context[name])
    return bound


def _result_identity(result: Any, call_hash: str, declares_identity: bool) -> str:
    """The content hash a result carries: its producer's call hash, unless the
    op declares its output's identity and the output file carries one — then
    that, exactly as the trace (`trace_paths._declared_or_stem`) and preflight
    (`preflight._dep_identity`) key its consumers. Stamping the call hash here
    instead keyed every star-flat stack one way at run time and another in the
    trace: 324 promised products "out of date" forever (2026-10-17)."""
    if declares_identity:
        filename = getattr(result, "filename", None)
        if filename is not None:
            from file_io.generic import read_declared_content_hash
            try:
                declared = read_declared_content_hash(Path(str(filename)))
            except (OSError, ValueError, KeyError):
                declared = None
            if declared:
                return str(declared)
    return call_hash


def _carries_identity(result: Any) -> bool:
    """Whether `result` is a dataclass value with a `content_hash` FIELD —
    the shape the pure-Merkle stamp applies to. Files (`WithSidecar`, the
    typed paths) compute theirs from the header and are stamped there."""
    import dataclasses
    return (dataclasses.is_dataclass(result) and not isinstance(result, type)
            and any(f.name == "content_hash" for f in dataclasses.fields(result)))


def make_cached_decorator(
    cache_provider: Callable[[], CacheProtocol],
    memory_estimator: Optional[Callable[[Callable, tuple, dict], int]] = None,
    debug: bool = False,
):
    """Build a `cached` object. Use `cached.remote(func, canonical_call_hash=...)`
    to decorate a function. The caller (`@node`) computes
    `canonical_call_hash` and passes it in; this module never builds one
    of its own, eliminating the possibility of two competing call_hash
    definitions for the same op."""
    def _resolve_cache():
        return _cache_for(cache_provider)   # per process; never a closure cell

    def debug_print(*args, **kwargs):
        if debug:
            print(*args, **kwargs)

    def decorate(
        func: Callable,
        *,
        canonical_call_hash: Callable,
        ray_opts: dict,
        identity_root: bool = False,
        declares_identity: bool = False,
        sidecar_witness: bool = False,
        adopt: Optional[Callable] = None,
    ) -> Callable:
        """Wrap `func` with caching keyed by `canonical_call_hash(args)`.

        `adopt(*args, **kwargs)`: the call's result if the output folder
        already holds its finished product, whoever made it, else None
        (`products.done_record`). Asked whenever this cluster's own cache
        has nothing usable, so work found in a shared folder is not redone.

        `sidecar_witness`: the op's result is not a file of its own, so each
        run stamps its call hash into its image's sidecar and a hit is valid
        only while that stamp is there (see `_witness_missing`).

        `identity_root`: the op's result IS an identity — its content hash
        names the data it identifies (a run's frame membership) and must not
        move with code or the library. Every other entity result is DERIVED
        and carries its producer's call hash (see the stamp below)."""
        func = _beartype(func)
        returns = inspect.signature(func).return_annotation
        hands_on_its_image = sidecar_witness and getattr(returns, "__name__", returns) == "ImageMetadata"

        def _adopted(key, bound, carrier=None):
            """This call's result, taken from a finished product in the
            output folder and entered into this cluster's cache; `_MISSING`
            when there is none. Never raises: no adoption only means the
            step runs."""
            try:
                if adopt is not None:
                    found = adopt(*bound.args, **bound.kwargs)
                elif hands_on_its_image:
                    from products.done_record import adopt_annotation
                    found = adopt_annotation(func.__name__, key[1], carrier or _witness_carrier(None, bound))
                else:
                    return _MISSING
            except Exception as e:
                print(f"### adopt: {key} could not be looked for: {e!r}")
                return _MISSING
            if found is None:
                return _MISSING
            print(f"### adopted: {key[0]} {key[1]}")
            _resolve_cache()[key] = strip_refs(found)
            return found

        def _key_and_lookup(bound, scratch: bool = False, carrier=None):
            call_hash = canonical_call_hash(*bound.args, **bound.kwargs)
            key = (func.__name__, call_hash)
            start_time = time.time()
            # One cache op (one RPC when the cache is the ContextActor
            # proxy off-head): `.get` with a process-local sentinel, so a
            # miss is distinguished without a separate `__contains__` hit.
            cached_raw = _resolve_cache().get(key, _MISSING)
            elapsed_time = time.time() - start_time
            if cached_raw is _MISSING:
                cached_raw = _adopted(key, bound, carrier)
            if cached_raw is _MISSING:
                debug_print(f"cache miss: {key}")
                return key, call_hash, False, None
            cached = strip_refs(cached_raw)
            if elapsed_time > 0.5:
                debug_print(
                    f"### cache key {key} was slow to load, took {elapsed_time=} s"
                )
            size_mb = objsize.get_deep_size(cached) / 1024.0 / 1024.0
            if size_mb > 5:
                debug_print(
                    f"### cache key {key} contained large object, {size_mb:0.3f} MB"
                )
            missing = _cached_path_missing(cached)
            if missing is not None:
                # The file may be where this call's product belongs now (a
                # folder that was moved, or chosen anew): then it is adopted.
                cached = _adopted(key, bound, carrier)
                if cached is _MISSING:
                    debug_print(
                        f"cache hit on stale entry: {key} -> {missing} no "
                        f"longer on disk, treating as miss"
                    )
                    return key, call_hash, False, None
            working = _scratch_file(cached)
            if working is not None and not scratch:
                # A working copy, made while this call was interior to a
                # subgraph. This caller's result has to outlive scratch.
                cached = _adopted(key, bound, carrier)
                if cached is _MISSING:
                    debug_print(f"cache hit on a scratch copy: {key}, treating as miss")
                    return key, call_hash, False, None
                working = None
            if working is not None:
                from file_io.scratch import used
                used(working)
            if sidecar_witness:
                gone = _witness_missing(func.__name__, cached, bound, call_hash)
                if gone is not None:
                    debug_print(
                        f"cache hit on stale entry: {key} -> {gone} does not "
                        f"witness this call, treating as miss"
                    )
                    return key, call_hash, False, None
            # The pure-Merkle stamp on a HIT too: the key IS the call hash, so
            # whatever sits under it is that call's result and carries that
            # identity by definition. Entries stored before the stamp covered
            # their type (subframe_channel's ImageMetadata, 2026-09-17) would
            # otherwise keep an empty or foreign hash for as long as they hit.
            if not identity_root and _carries_identity(cached):
                object.__setattr__(cached, "content_hash",
                                   _result_identity(cached, call_hash, declares_identity))
            from dependency_graph.classes import Graph
            if isinstance(cached, Graph):
                # A Graph is a PLAN, not a result — the store side has refused
                # them since 2026-08-19, but entries written BEFORE that rule
                # survive in the diskcache, and replaying one re-expands a
                # stale plan forever: a fossil `process_stacks_for_ui` Graph
                # made every ~45 s UI poll fan out 1,031 nodes on every boot
                # for a week (found 2026-08-26). Treat it as a miss; the
                # re-run's real result (delta builders return a plain dict on
                # all-hits) overwrites the fossil under the same key, so this
                # heals each poisoned entry exactly once.
                print(f"### cache: refusing stale pre-2026-08-19 Graph entry "
                      f"{key}; treating as miss (will self-heal)")
                return key, call_hash, False, None
            debug_print(f"cache hit: {key}")
            return key, call_hash, True, cached

        def inner(
            *args,
            injected_context: Optional[dict] = None,
            dry_run: bool = False,
            scratch: bool = False,
            **kwargs,
        ):
            """`scratch`: the executor runs this call as an interior node of
            a subgraph, so its image is written to scratch (`file_io.scratch`)."""
            if debug:
                assert _is_head_node()
            bound = _bind_args(func, args, kwargs, injected_context)
            key, call_hash, valid, cached_result = _key_and_lookup(bound, scratch)
            if valid:
                if not dry_run:  # dry-run tracing isn't real work — don't log it
                    _log_node_exec(func.__name__, call_hash, "hit",
                                   result=cached_result)
                if isinstance(cached_result, ContextRef):
                    assert cached_result.ref is None
                return cached_result
            if dry_run:
                return NeverRun
            if TRACE_TASKS:
                print(f">>> {func.__name__} (cache miss, running)")
            start_time = time.time()
            from file_io.scratch import writing
            with writing(scratch):
                result = func(*bound.args, **bound.kwargs)
            elapsed_time = time.time() - start_time
            size_mb = objsize.get_deep_size(result) / 1024.0 / 1024.0
            _log_node_exec(func.__name__, call_hash, "miss",
                           elapsed_s=elapsed_time, result=result, size_mb=size_mb)
            if TRACE_TASKS:
                print(f"<<< {func.__name__} ({elapsed_time:.3f}s)")
            if elapsed_time > 0.5:
                debug_print(
                    f"### fn {func.__name__} was slow to run, took {elapsed_time=} s"
                )
            if size_mb > 5:
                debug_print(
                    f"### fn {func.__name__} returned large object, {size_mb:0.3f} MB"
                )
            if isinstance(result, Path) and not result.exists():
                raise FileNotFoundError(result)
            # Pure-Merkle stamp for PLAIN-OBJECT results: a derived value's
            # content hash IS its producer's call hash. The trace side stamps
            # every handle with `canonical_call_hash(...)` as "the content_hash
            # its runtime result will carry"; image producers honour that via
            # the CONTHASH header `compute_image_metadata` reads back, and this
            # is the same promise for every result that CARRIES an identity —
            # a ContentHashed value (Viewbox, Mask, a transformed Stack) or an
            # ImageMetadata handed back directly (`subframe_channel`).
            # Unconditional: an op that computed its own hash for a derived
            # result (downscale_stack, 2026-09-17) or left one empty on a type
            # this stamp skipped (subframe_channel: every Subframe tap path was
            # mispredicted) made the trace-time key and the runtime key
            # disagree. Only an identity ROOT keeps its own — a run's hash is
            # its frame membership, a frame's is its file — and must not move
            # with the op's source or the library it was built from; and a
            # `declares_identity` op's result carries the identity its file
            # declares (`_result_identity`).
            if not identity_root and _carries_identity(result):
                object.__setattr__(result, "content_hash",
                                   _result_identity(result, call_hash, declares_identity))
            from dependency_graph.classes import Graph
            if isinstance(result, Graph):
                # A Graph is a PLAN, not a result: a description of work still
                # to dispatch, valid only inside the runtime pass that receives
                # it. Caching one persists dead handles across processes and
                # class revisions — a `__slots__` change on Graph made every
                # such pickle unreadable (2026-08-19, process_stacks_for_ui),
                # and even a readable one would replay a stale plan instead of
                # recomputing it against current state. Delta-only builders
                # (return dict on all-hits, Graph on misses) still get their
                # fast path: the all-hits DICT is cached; a miss pass re-runs
                # the cheap probe next startup, by which time its members hit.
                return result
            debug_print(
                f"storing: {key} as {type(result)} into cache "
                f"{_resolve_cache().directory}"
            )
            if sidecar_witness:
                _write_witness(func.__name__, result, bound, call_hash)
            _resolve_cache()[key] = strip_refs(result)
            return result

        inner.__name__ = func.__name__
        inner.__qualname__ = func.__qualname__
        inner.__module__ = func.__module__

        auto_memory = ray_opts.pop("auto_memory", False)
        ray_opts.setdefault("scheduling_strategy", "SPREAD")
        # ONE retry, exceptions included: enough to survive a transient
        # (worker death, wedged-PI kill, rc-astro flake) without tripling
        # the cost of a deterministic failure — a failing stack_files
        # re-paid its full WBPP on every Ray retry (vdB15, 2026-08-21).
        # Across drains a failed node re-dispatches anyway, so persistent
        # failures still surface every run; they just stop multiplying
        # within one.
        ray_opts.setdefault("max_retries", 1)
        ray_opts.setdefault("retry_exceptions", True)
        ray_func = ray.remote(**ray_opts)(inner)

        @wraps(func)
        def wrapper(*args, **kwargs):
            # Trace-mode recording: inside a `@graph_builder` / `@pipeline`
            # trace, calling a @node op as plain Python emits a `Node`
            # handle into the active Graph instead of erroring.
            from dependency_graph.tracing import _TRACE, record
            if _TRACE.get() is not None:
                _after = kwargs.pop("_after", ())
                if kwargs:
                    raise NotImplementedError(
                        f"{func.__name__} called with kwargs inside a "
                        f"trace ({sorted(kwargs)}); only positional args "
                        "are supported in trace context."
                    )
                # A deferred image (PixInsight or Siril steps on a master,
                # `dependency_graph.deferred`) becomes its session node here,
                # where something needs its result.
                from dependency_graph.deferred import Deferred
                args = tuple(a.node() if isinstance(a, Deferred) else a for a in args)
                _after = tuple(a.node() if isinstance(a, Deferred) else a for a in _after)
                handle = record(wrapper, *args, _after=_after)
                # Stamp the handle with its call hash — the pure-Merkle
                # content_hash its runtime result will carry (the CONTHASH
                # stamp IS the producer's call_hash). Computable inductively:
                # child handles in `args` already carry theirs, and
                # `_maybe_use_content_hash` resolves them. This makes a
                # handle hashable ANYWHERE — including direct filename_fn
                # calls at trace time (process_in_panels derives its panel
                # manifest that way) — instead of leaking an address-based
                # Node repr into the hash, which made panel manifests
                # per-process nondeterministic and silently broke the
                # eager-trace/lazy-trace bit-identity claim.
                try:
                    handle.content_hash = _declared_or_call_hash(
                        wrapper, canonical_call_hash(*args), args
                    ) if declares_identity else canonical_call_hash(*args)
                except Exception as e:
                    # LOUD, deliberately: an unstamped handle silently
                    # degrades every downstream path prediction (the
                    # structural resolver and filename_fn arithmetic both
                    # read this stamp), and the divergence LOOKS
                    # deterministic while disagreeing with the keys the run
                    # lands. The un-hashable arg itself still surfaces at
                    # dispatch.
                    print(f"### handle-stamp failed for {func.__name__}: "
                          f"{type(e).__name__}: {e}")
                return handle
            raise RuntimeError(
                f"{func.__name__} is a remote task. Use `.remote(...)`."
            )

        if auto_memory:
            if memory_estimator is None:
                raise RuntimeError(
                    f"{func.__name__} uses auto_memory=True but this "
                    f"make_cached_decorator was built without a memory_estimator."
                )
            def _auto_memory_remote(*args, **kwargs):
                estimate = memory_estimator(func, args, kwargs)
                return ray_func.options(memory=estimate).remote(*args, **kwargs)
            wrapper.remote = _auto_memory_remote
            # Exposed so the graph executor can predict this node's peak-RSS
            # estimate BEFORE submitting — the memory-aware admission gate uses
            # it to hold a heavy task until the machine actually has room (see
            # dependency_graph._estimate_node_memory). Signature mirrors the
            # call above: estimator(func, args, kwargs) -> bytes.
            wrapper._auto_memory_estimator = memory_estimator
        else:
            wrapper.remote = ray_func.remote
            wrapper._auto_memory_estimator = None

        wrapper.options = ray_func.options
        wrapper._original = func
        wrapper._function = func
        wrapper._is_task = True
        # The op's declared *custom* resources (e.g. {"PixInsight": 1}), exposed
        # so the graph executor can do resource-aware admission control without
        # knowing any resource name. `@node` is built on top of `cached.remote`,
        # so this single assignment covers both `@node` and direct
        # `@cached.remote` ops.
        wrapper._ray_resources = dict(ray_opts.get("resources") or {})
        # Read by run_graph's placement gate: a task PINNED to a node must fit
        # that node's total CPUs, or Ray rejects it as unschedulable.
        wrapper._ray_num_cpus = float(ray_opts.get("num_cpus") or 0)

        def is_cached(*args, injected_context=None, **kwargs) -> bool:
            bound = _bind_args(func, args, kwargs, injected_context)
            _, _, valid, _ = _key_and_lookup(bound)
            return valid
        wrapper.is_cached = is_cached

        def call_key(*args, injected_context=None, **kwargs) -> tuple:
            """`(op name, call_hash)` for these args — the cache key's identity,
            without touching the cache. The dispatcher dedups IN-FLIGHT work
            across graph runtimes by it (two pipelines for one mosaic own the
            same `stack_files` node; only the second call's landing would
            otherwise be a cache hit)."""
            bound = _bind_args(func, args, kwargs, injected_context)
            return (func.__name__, canonical_call_hash(*bound.args, **bound.kwargs))
        wrapper.call_key = call_key

        def cached_value(*args, injected_context=None,
                         log_hit: bool = False, scratch: bool = False, carrier=None, **kwargs):
            """(hit, value): a read-only probe of this call's cache entry —
            never executes the body. `hit` follows the same validity rules as
            a real lookup (including the stale-on-disk check), so a builder
            can collect hit values and emit graph nodes ONLY for misses —
            the pattern that keeps unchanged work out of the graph entirely.

            `log_hit=True` emits the same `### node_exec ... outcome=hit`
            record a remote lookup would have emitted — for callers that
            SUBSTITUTE for a dispatch (the driver's short-circuit), so the
            telemetry stream stays complete and stays owned by this module.
            Plain probes (subgraph skip, delta builders) leave it off: they
            inform a decision rather than replace a dispatch.

            `scratch=True` asks as an interior node of a subgraph would: a
            copy in scratch is as good as one in the output folder.

            `carrier`: the path of the image this call annotates, for a
            caller whose arguments are traced handles, which carry no path."""
            bound = _bind_args(func, args, kwargs, injected_context)
            _, call_hash, valid, cached = _key_and_lookup(bound, scratch, carrier)
            if valid and log_hit:
                _log_node_exec(func.__name__, call_hash, "hit", result=cached)
            return (valid, cached if valid else None)
        wrapper.cached_value = cached_value

        def invalidate(*args, injected_context=None, **kwargs) -> bool:
            """Drop this call's cache entry. Returns True iff a key was deleted.

            Bypasses `_key_and_lookup` because that function's stale-miss
            check (`_cached_path_missing`) returns valid=False when the
            on-disk file is already gone. Ephemeral cleanup calls
            `invalidate` AFTER unlinking the file, so the lookup would
            always report "nothing to invalidate" and the cache entry
            would leak. Just compute the key and unconditionally `del`.
            """
            bound = _bind_args(func, args, kwargs, injected_context)
            call_hash = canonical_call_hash(*bound.args, **bound.kwargs)
            key = (func.__name__, call_hash)
            cache = _resolve_cache()
            try:
                del cache[key]
                return True
            except KeyError:
                return False
        wrapper.invalidate = invalidate
        wrapper._declares_identity = declares_identity

        return wrapper

    class CachedTask:
        """Use `cached.remote(func, canonical_call_hash=..., **ray_opts)`
        to wrap a function. The caller (`@node`) is responsible for
        constructing `canonical_call_hash`.

        For test code and other direct callers, `canonical_call_hash` may
        be omitted (or `None`); a default that hashes
        `(hash_source_code(func), *args, **kwargs)` with no narrowing is
        built automatically. Production code always goes through `@node`,
        which supplies an explicit `canonical_call_hash` that includes
        the op's narrow hook.
        """

        def remote(self, func=None, *, canonical_call_hash=None, cache_key_narrow=None,
                   identity_root=False, declares_identity=False, sidecar_witness=False,
                   adopt=None, **ray_opts):
            def go(f):
                cch = canonical_call_hash or _default_canonical_call_hash(f, cache_key_narrow)
                return decorate(f, canonical_call_hash=cch, ray_opts=ray_opts,
                                identity_root=identity_root,
                                declares_identity=declares_identity,
                                sidecar_witness=sidecar_witness, adopt=adopt)
            if func is None:
                return go
            return go(func)

    return CachedTask()


def _default_canonical_call_hash(func, cache_key_narrow):
    """Build a default `canonical_call_hash` for direct `cached.remote`
    callers that didn't supply one. Production code (`@node`) builds its
    own; this is a convenience for tests and stand-alone usage."""
    from hashing import hash_call, hash_source_code
    fn_hash = hash_source_code(func)
    def canonical_call_hash(*args, **kwargs):
        if cache_key_narrow is not None:
            args, kwargs = cache_key_narrow(args, kwargs)
        return hash_call(fn_hash, *args, **kwargs)
    return canonical_call_hash
