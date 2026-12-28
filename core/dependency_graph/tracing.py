"""Define-by-run graph tracing.

A graph builder written as straight-line Python: call `record(op, *args)`
wherever you'd otherwise hand-build a `Node` + manually wire
`graph[node] = {deps}`. Any argument that is itself a recorded handle
(a `Node`) becomes a dependency edge; everything else is a literal.
`trace(builder, ...)` runs the builder under a recording context and
returns the accumulated `Graph` — the exact same `Graph`/`Node` objects
`GraphRuntime` already consumes (no new execution engine).

Node identity is structural: `Node.__eq__/__hash__` already key on
`(fn, name, args)`. Literal args distinguish e.g. per-target placements
automatically; for nodes with no distinguishing literal args (e.g.
`compute_image_metadata(handle)`) a deterministic `name` is synthesised
recursively from the op + its dependency handles, so identical
sub-pipelines dedup and different ones stay distinct — no per-call
counters, no hand-assigned names.

Higher-level surface: `@graph_builder` wraps the boilerplate of "run the
builder under `trace(...)` and return the resulting Graph via a Ray
task" into a decorator. `set_workflow_key(...)` is the function-body
helper for attaching the standard workflow callbacks to the active
trace, replacing `graph_update_fn=...` / `node_status_fn=...` kwargs
that used to be passed at Graph construction time.
"""
import contextvars
import functools
from functools import partial
from typing import Any, Callable

import ray

from dependency_graph.classes import Graph, Node
from hashing import hash_list_int

_TRACE: contextvars.ContextVar[Graph | None] = contextvars.ContextVar(
    "graph_trace", default=None
)

# The boxes a step is being recorded inside, outermost first: one
# `(name, id)` per `@subgraph(unit=False)` on the call stack. `record()`
# tags every new node with it, and the Graph tab draws the boxes from the tags.
_GROUP_STACK: contextvars.ContextVar[tuple] = contextvars.ContextVar(
    "subgraph_stack", default=()
)


def tracing_active() -> bool:
    return _TRACE.get() is not None


def record(task: Callable, *args: Any, _after: tuple = ()) -> Node:
    """Record one op invocation as a graph node and return its handle.

    Handle (Node) args become dependency edges, in call order; the rest
    are literal `Node.args`. The runtime's `make_fn_args` appends
    dependency results after the literals, so ops must take their
    upstream inputs as their trailing parameters (place_image /
    merge_images / compute_image_metadata already do).

    `_after` is a tuple of Node handles to add as *ordering-only*
    dependencies — the recorded node won't run until each `_after` node
    finishes, but their results are not appended to the call args. Use
    this for ops like `post_process_stack(stack, mock)` whose signature
    is fully covered by literals but which depend on the side-effect of
    an upstream node (the master file on disk). Including `_after` in
    the node-name hash ensures that two calls with identical data deps
    but different ordering deps don't dedup.

    When the constructed Node equals one already in the graph, the
    canonical key is returned (so downstream dep lists hold canonical
    objects) and its `_group_path` is cleared to `()` — a shared
    computation has no single canonical lexical scope. The render-
    time `duplicate_shared_into_consumer_scopes` transform (in
    `graph_transforms.py`) decides where to render shared Nodes
    by looking at their consumers' scopes.
    """
    g = _TRACE.get()
    if g is None:
        raise RuntimeError("record() called outside trace()")

    literals = [a for a in args if not isinstance(a, Node)]
    data_deps = [a for a in args if isinstance(a, Node)]
    ordering_deps = [a for a in _after if isinstance(a, Node)]
    deps = data_deps + ordering_deps
    # Original positions of the data-dep args, so the runtime/preflight
    # can rebuild the call with each dep at its true slot (the entity
    # stays first even when it's a `@node` result).
    dep_positions = [i for i, a in enumerate(args) if isinstance(a, Node)]

    fn = getattr(task, "_function", task)
    # Include `_after` in the name hash so two otherwise-identical calls
    # with different ordering deps don't dedup to one canonical Node.
    # The docstring claims this — but the original implementation only
    # hashed data deps' names. Sort `_after` names so the encoding is
    # order-independent (semantically `_after` is a SET).
    name = str(hash_list_int([
        getattr(fn, "__module__", ""),
        getattr(fn, "__qualname__", getattr(fn, "__name__", "")),
        list(literals),
        [d.name for d in data_deps],
        dep_positions,
        sorted(d.name for d in ordering_deps),
    ]))

    node = Node(task, *literals, name=name)
    node._dep_positions = dep_positions
    if node in g:
        canonical = next(k for k in g if k == node)
        canonical._group_path = ()
        return canonical
    # `_group_path` tags the Node with the boxes it was recorded inside
    # (`subgraph(unit=False)`). Plain instance attribute — Node has no
    # __slots__ and __eq__/__hash__ ignore it.
    node._group_path = _GROUP_STACK.get()
    g[node] = list(deps)
    return node


def trace(
    builder: Callable[..., Any],
    *args: Any,
    graph_update_fn=None,
    node_status_fn=None,
    **kwargs: Any,
) -> Graph | None:
    """Run `builder` under a recording context; return the accumulated
    `Graph` (or None if the builder returns None — e.g. a MASTER-mode
    missing panel). The builder uses `record(...)`; every recorded node
    (including the sink) is already a key of the returned graph.
    """
    g, result = _traced(builder, args, kwargs, graph_update_fn, node_status_fn)
    if result is None:
        return None
    return g


def _traced(builder, args, kwargs, graph_update_fn=None, node_status_fn=None) -> tuple:
    """`(graph, what the builder returned)`."""
    from decisions.decisions import batched_decision_writes
    g = Graph(graph_update_fn=graph_update_fn, node_status_fn=node_status_fn)
    token = _TRACE.set(g)
    try:
        with batched_decision_writes():
            result = builder(*args, **kwargs)
    finally:
        _TRACE.reset(token)
    return g, result


def _terminal_of(index: int, terminals: tuple) -> Any:
    return terminals[index]


class _TerminalOf:
    """One terminal of a `subgraph` that ends in several, as a node of the
    graph that contains the subgraph. Nothing is computed, so nothing is
    dispatched: the executor asks every node for its cached value before it
    dispatches it, and this one always has it."""
    _function = staticmethod(_terminal_of)

    @staticmethod
    def cached_value(index, terminals, **_):
        return True, terminals[index]

    @staticmethod
    def remote(*args, **kwargs):
        raise AssertionError("a terminal of a subgraph is read, never dispatched")


terminal_of = _TerminalOf()


def carrier_of(graph, node: Node) -> Node:
    """The node that MADE the image `node`'s result carries: `node` itself
    when it writes an image, else the first input of an op that only
    annotates one (`sidecar_witness`: a plate solution laid on an existing
    image), followed back to the op that wrote it."""
    while not hasattr(node.task, "filename_fn"):
        assert getattr(node.task, "_annotates", False), (
            f"{node} neither makes an image nor annotates one: it cannot be a subgraph's terminal")
        node = next(k for k in graph if k == list(graph[node])[0])
    return node


def image_of(graph, node: Node):
    """The path of the image `node`'s result will carry, from its traced
    handles (see `carrier_of`)."""
    from dependency_graph.classes import reconstruct_call_args
    maker = carrier_of(graph, node)
    positions = getattr(maker, "_dep_positions", None)
    deps = list(graph[maker])
    if positions is not None:
        deps = deps[: len(positions)]
    return maker.task.filename_fn(*reconstruct_call_args(list(maker.args), deps, positions))


class IdentityRef:
    """A stand-in carrying only a `content_hash` — lets trace-time
    `filename_fn` arithmetic use a subgraph-interior node's identity without
    holding its handle (cache keys resolve any object with a `content_hash`
    via `_maybe_use_content_hash`). Same value the real handle would
    contribute; no node recorded."""
    __slots__ = ("content_hash",)

    def __init__(self, content_hash: str) -> None:
        self.content_hash = content_hash


def present_terminal(handle, terminal_op, *, path) -> Any:
    """Builder ≡ terminal: stamp a subgraph-builder handle with its
    terminal's identity and presentation, so every trace-time reader (tap
    extraction → UI snapshot + version-supersede map; output-path
    resolution → workflow UI, archive/sweep lookups) sees the deliverable
    exactly as if the terminal were inline in the outer graph.

    The runtime half of this identity already exists — a concluded child's
    terminal result IS the builder node's result — so this only closes the
    trace-time half. `path` is the terminal's expected output
    (`terminal_op.filename_fn(...)` arithmetic, with `IdentityRef` standing
    in for interior handles); `display`/`final` are lifted off the terminal
    op itself so they can't drift from its decorator.

    DISCIPLINE (one level only): `display=`/`final=True` ops may live in
    the parent graph, or be the terminal of a subgraph ONE level down —
    never deeper. A presented builder must not itself contain presented
    builders bearing display taps.
    """
    from pathlib import Path as _P
    handle.content_hash = _P(path).stem
    handle._presents_path = str(path)
    fn = getattr(terminal_op, "_function", terminal_op)
    handle._op_name = fn.__name__
    # The terminal op's SOURCE identity, for downstream keys that must vary
    # with the ALGORITHM that produced these pixels while deliberately
    # excluding the pixels' own content hash (the colour tail's per-panel
    # manifests — see `base_panel_mosaic`). Stamped HERE so no pipeline can
    # forget it: you cannot present a merge without identifying it. Source
    # hash, not name: editing the algorithm must re-key its consumers too.
    from hashing import hash_source_code
    try:
        handle._op_source = hash_source_code(fn)
    except Exception:
        handle._op_source = fn.__name__
    display = getattr(fn, "_display", None) or getattr(terminal_op, "_display", None)
    if display is not None:
        handle._display = display
    if getattr(fn, "_final", False) or getattr(terminal_op, "_final", False):
        handle._final = True
    return handle


def subgraph(fn: Callable | None = None, *, unit: bool = True) -> Callable:
    """Declare a subgraph: a named piece of a pipeline. The Graph tab draws
    each one as a box that opens onto its steps, whether or not they have
    run in this session.

        @subgraph
        def merge_scope(mosaic, filter, viewbox, config, targets, *layers):
            placed = [place_image(mosaic, t, filter, viewbox, config, layer)
                      for t, layer in zip(targets, layers)]
            return merge_images_oss(mosaic, filter, *placed)

    A subgraph is a UNIT OF WORK unless it says otherwise. It exists to make
    the images it returns, its TERMINALS: the body returns one terminal or a
    tuple of them, and calling it in a pipeline gives back the same shape,
    to pass on like the result of any other step. What makes an image a
    terminal is that it leaves the subgraph: one terminal may feed another
    (a stars layer is computed from its starless one). Being a unit means:

    * the terminals are what it leaves behind; every other image it makes
      is a working value, deleted when the subgraph finishes, except one
      the user is shown (`display=`, `final=True`);
    * while every terminal is on disk the subgraph is skipped whole: none of
      its steps is even looked at;
    * it is what one machine claims when several share an output folder.

    Arguments of a unit are positional. A step function passed as an
    argument goes as `(module, name)`: a function has no stable identity to
    key on.

    `@subgraph(unit=False)` is a box and nothing more: a helper whose steps
    stay part of the pipeline's own graph, each kept, looked up and claimed
    on its own. It may return anything and take keyword arguments."""
    if fn is None:
        return functools.partial(subgraph, unit=unit)
    return _unit(fn) if unit else _box(fn)


def _box(fn: Callable) -> Callable:
    """`subgraph(unit=False)`: every step recorded during one call of `fn`
    is tagged with the box, nested inside the boxes already open."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if _TRACE.get() is None:
            return fn(*args, **kwargs)
        parent = _GROUP_STACK.get()
        # Two calls of one helper are two boxes. The helpers take their
        # stack, target or mosaic first, whose `stable_hash` tells the calls
        # apart without hashing a whole ProcessingConfig.
        if args and hasattr(args[0], "stable_hash"):
            call = args[0].stable_hash
        else:
            call = hash_list_int([list(args), sorted(kwargs.items())])
        box = (fn.__name__, str(hash_list_int([fn.__name__, parent, call])))
        token = _GROUP_STACK.set(parent + (box,))
        try:
            return fn(*args, **kwargs)
        finally:
            _GROUP_STACK.reset(token)
    return wrapper


def _body(fn: Callable, args: tuple) -> tuple:
    """`(graph, what it returned)` for a unit's body traced on its own: the
    boxes inside it are counted from the unit, not from where it was called."""
    token = _GROUP_STACK.set(())
    try:
        g, result = _traced(fn, args, {})
    finally:
        _GROUP_STACK.reset(token)
    g.terminals = tuple(result) if isinstance(result, (tuple, list)) else result
    return g, result


def _unit(fn: Callable) -> Callable:
    def _entry(*args: Any, dry_run: bool = False):
        # Run where the arguments are real values: build the graph to execute.
        del dry_run
        print("### %s fold: %s" % (fn.__name__, " ".join(
            str(getattr(a, "content_hash", None) or getattr(a, "stable_hash", "") or "")[:16]
            for a in args if hasattr(a, "content_hash") or hasattr(a, "stable_hash"))))
        return _body(fn, args)[0]

    _entry.__name__ = fn.__name__
    _entry.__qualname__ = fn.__qualname__
    _entry.__module__ = fn.__module__
    ray_func = ray.remote(num_cpus=0.1)(_entry)

    @functools.wraps(fn)
    def wrapper(*args: Any):
        if _TRACE.get() is None:
            raise RuntimeError(f"@subgraph {fn.__name__} called outside a pipeline")
        handle = record(wrapper, *args)
        # The body is traced here once, for two things. What its terminals
        # will be: each handle handed back is stamped with the identity its
        # result will carry and the path of the image it will carry, so keys
        # and paths downstream are the ones they would be with the body
        # inline. And what the Graph tab draws inside the box while the unit
        # has not been launched, or was skipped whole (`visual_graph.inside`).
        g, result = _body(fn, args)
        handle._body = g
        if not isinstance(result, (tuple, list)):
            present_terminal(handle, carrier_of(g, result).task, path=image_of(g, result))
            handle.content_hash = result.content_hash
            return handle
        out = []
        for i, terminal in enumerate(result):
            one = record(terminal_of, i, handle)
            one.content_hash = terminal.content_hash
            one._presents_path = str(image_of(g, terminal))
            out.append(one)
        return tuple(out)

    wrapper.remote = ray_func.remote
    wrapper.options = ray_func.options
    wrapper._function = fn
    return wrapper


def set_workflow_key(*key_parts: Any) -> None:
    """Inside a `@graph_builder` (or `@pipeline`) body, attach the
    standard workflow-progress callbacks to the active trace's `Graph`,
    keyed on `key_parts`.

    `store_workflow_graph` fires on every node completion to update the
    viewer snapshot of the workflow DAG. The sweep CLI and cart→archive
    flow no longer rely on a per-cart-item path snapshot — they re-trace
    the pipeline on demand (see `dependency_graph/trace_paths.py`), which
    is bit-for-bit equivalent to the runtime under the pure-Merkle
    content_hash convention (every `@makes_image` output has
    `content_hash := producer.call_hash` stamped in its file header).

    Mutates the active `Graph` in place.
    """
    g = _TRACE.get()
    if g is None:
        raise RuntimeError("set_workflow_key() called outside a trace")
    # Local import: workflow_graph_adapter imports from this module
    # transitively, so import at call time to avoid a cycle.
    from dependency_graph.workflow_graph_adapter import (
        store_node_status, store_workflow_graph,
    )

    key = tuple(key_parts)
    g.graph_update_fn = partial(store_workflow_graph, key)
    g.node_status_fn = store_node_status


def graph_builder(*decorator_args: Any, **ray_opts: Any):
    """Decorator: turn a plain-Python builder into a Ray-dispatched
    subgraph builder with automatic trace setup.

    Two usage forms:

        @graph_builder
        def build_X(...): ...

        @graph_builder(num_cpus=0.1)
        def build_X(...): ...

    The decorated function:

    * called from inside another active trace — records a `Node` handle
      so the outer trace sees this builder as a deferred dependency;
      the runtime later dispatches it via `.remote(...)` and splices the
      returned `Graph` into the running computation.
    * called via `.remote(*args)` (the runtime's dispatch path) — runs
      as a Ray task that sets `_TRACE` to a fresh `Graph`, executes the
      wrapped function, and returns the recorded `Graph` (or `None`
      when the body returns `None`, signalling "no graph for this
      input"; `GraphRuntime` already handles the None case).

    Calling the wrapper directly *outside* any trace raises — graph
    builders are not data ops and have nothing useful to do in that
    context; use `.remote(...)` or wrap the call in a `@pipeline`.

    Only positional args are supported in trace context (kwargs would
    need to be threaded through `record()`/`Node` deterministically,
    which today's identity scheme doesn't do; add that in a follow-on
    when it's actually needed).
    """
    # Detect parameter-less @graph_builder vs @graph_builder(num_cpus=…).
    if (
        len(decorator_args) == 1
        and callable(decorator_args[0])
        and not ray_opts
    ):
        return _make_graph_builder(decorator_args[0], ray_opts={})
    if decorator_args:
        raise TypeError(
            "@graph_builder takes only keyword arguments "
            "(Ray remote options); positional args are not supported."
        )

    def decorate(fn):
        return _make_graph_builder(fn, ray_opts=ray_opts)
    return decorate


def _make_graph_builder(fn: Callable, ray_opts: dict):
    """Build the @graph_builder wrapper object with both `__call__`
    (records in trace) and `.remote(...)` (Ray-dispatched, sets up the
    inner trace and returns the recorded Graph)."""

    # The Ray-task entry: sets up trace, runs the user's body, returns
    # the recorded Graph (or None for a "no-graph" signal).
    #
    # IMPORTANT: this function must NOT reference `_TRACE` (a
    # ContextVar) directly. cloudpickle walks `__globals__` of any
    # function it serialises and tries to pickle every referenced
    # name; ContextVar instances are not picklable, which breaks Ray
    # dispatch (`.remote(...)`). Delegate to `trace()` instead -- it
    # references `_TRACE` from its OWN body, and cloudpickle pickles
    # `trace` itself by name/reference rather than by value.
    def _ray_entry(*args: Any, dry_run: bool = False, **kwargs: Any):
        # `dry_run` is meaningless for a graph builder — it doesn't
        # produce data, it produces a graph for the runtime to expand.
        del dry_run
        return trace(fn, *args, **kwargs)

    _ray_entry.__name__ = fn.__name__
    _ray_entry.__qualname__ = fn.__qualname__
    _ray_entry.__module__ = fn.__module__

    ray_func = (
        ray.remote(**ray_opts)(_ray_entry) if ray_opts
        else ray.remote(_ray_entry)
    )

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        if _TRACE.get() is None:
            raise RuntimeError(
                f"@graph_builder {fn.__name__} called outside a trace. "
                "Either call from inside another @graph_builder/@pipeline, "
                "or use .remote(...) for Ray-dispatched execution."
            )
        # `_after` is a magic kwarg for ordering-only dependencies; pop
        # it before checking for forbidden user-supplied kwargs.
        _after = kwargs.pop("_after", ())
        if kwargs:
            raise NotImplementedError(
                f"@graph_builder {fn.__name__} called with kwargs inside a "
                f"trace ({sorted(kwargs)}); only positional args are "
                "supported in trace context."
            )
        return record(wrapper, *args, _after=_after)

    wrapper.remote = ray_func.remote
    wrapper.options = ray_func.options
    wrapper._function = fn
    wrapper._is_graph_builder = True
    return wrapper
