"""Recursive graph runtime with eager subgraph expansion.

GraphRuntime replaces TopologicalSorterWithStatus + the flat subgraphs list
in run_graph(). It manages a tree of subgraphs internally:

- When a node completes with a Graph result, a child GraphRuntime is
  created immediately. Its ready nodes are visible on the next get_ready()
  and surface through the next drain_newly_ready().
- When a child completes, its final_result propagates to the parent
  and unblocks dependents automatically.
- get_ready() is idempotent and recursive — it returns ready nodes from
  all levels of the tree.
- Readiness is an EVENT: every node that becomes ready is recorded at that
  moment, and drain_newly_ready() hands run_graph exactly those nodes, so
  the dispatcher never rescans the graph to find work.
"""
from __future__ import annotations

import functools
import inspect
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from dependency_graph.classes import (
    Graph,
    Node,
    NodeStatusFn,
    GraphStatus,
    GraphUpdateFn,
    ResultDict,
    canonicalize_graph,
    canonicalize_node,
    traced_call_args,
)


def _landed_path(result) -> "str | None":
    """The primary on-disk path of a node result, from the RESULT itself.

    Producer results are ImageMetadata (`.filename`) after the metadata
    wrap; raw file-path results (WithSidecar/TiffFilePath) stringify to
    their path. Non-file results (dicts, graphs, None) return None."""
    import os
    fname = getattr(result, "filename", None)
    if fname:
        return str(fname)
    path = getattr(result, "path", None)
    if path is not None:
        return str(path)
    if isinstance(result, (str, os.PathLike)) and str(result):
        return os.fspath(result)
    return None
from cache.types import NeverRun
from dependency_graph.classes import Skipped


def _is_ephemeral(node: Node) -> bool:
    """Whether `node`'s op declared `@node(ephemeral=True)`.

    Read off the task's wrapper. Defaults False, so an op that never opted in
    keeps its output — the safe direction, and it means a node built directly in
    a test (no @node wrapper) is never reclaimed."""
    task = getattr(node, "task", None)
    return bool(getattr(task, "_ephemeral", False))


def _is_deliverable(node: Node) -> bool:
    """Whether `node` is something the user is shown: a `display=` or
    `final=True` op, or a builder presenting one (`present_terminal`)."""
    task = getattr(node, "task", None)
    return bool(getattr(task, "_final", False) or getattr(task, "_display", None)
                or getattr(node, "_final", False) or getattr(node, "_display", None))


def _last_nodes(graph) -> list:
    depended = {d for deps in graph.values() for d in deps}
    return [n for n in graph if n not in depended]


def _as_list(declared) -> list:
    """What a subgraph declares it ends in (`Graph.terminals`: one node, or
    a tuple of them), as a list."""
    return list(declared) if isinstance(declared, tuple) else [declared]


def _declared_terminals(graph) -> "tuple | None":
    """The terminals a declared subgraph (`tracing.subgraph`) ends in, as a
    tuple; None for a graph nobody declared."""
    declared = getattr(graph, "terminals", None)
    if declared is None:
        return None
    return tuple(canonicalize_node(t) for t in _as_list(declared))


def _kept_in_scope(graph, terminals: tuple) -> set:
    """The nodes of a subgraph whose images outlive it: each
    terminal, and when a terminal only annotates an image, the nodes back
    to the one that made it (`tracing.carrier_of`)."""
    from dependency_graph.tracing import carrier_of
    kept = set()
    for terminal in terminals:
        maker, node = carrier_of(graph, terminal), terminal
        while node != maker:
            kept.add(node)
            node = next(k for k in graph if k == list(graph[node])[0])
        kept.add(maker)
    return kept


#: A MEASUREMENT (2026-12-30), to come out again. {what a pipeline's plan
#: was made from: the plan's digest}, as this process last made each: the
#: pipeline, the object as it stands and its configuration. The code is the
#: same for as long as the process lives. A plan that differs under the same
#: key was made from something the key does not hold, and could not be kept
#: from one pass to the next.
_PLANS: dict[str, int] = {}


def _note_plan(rt: "GraphRuntime", node: Node, plan: Graph) -> None:
    if node.task._function.__name__ != "run_pipeline":
        return
    try:
        from hashing import hash_call, hash_list_int
        entity, cfg, pipeline, type_tag = node.args[:4]
        key = hash_call("plan", pipeline, type_tag, entity, cfg)    # as a step's key is made of its arguments
        digest = hash_list_int(sorted(hash(n) for n in plan))
    except Exception as e:
        print(f"### plans: {node} could not be compared: {e!r}")
        return
    before = _PLANS.get(key)
    _PLANS[key] = digest
    rt._root.plans["first" if before is None else "same" if before == digest else "different"] += 1
    if before not in (None, digest):
        print(f"### plans: {pipeline} of {type_tag} {entity.stable_hash} differs from the one made of the same before")


def _unit_of(graph: Graph, name: str) -> "str | None":
    """The name of a declared subgraph as a unit of work (`shared_output.turns`):
    the same on every cluster, because it is made of the calls its terminals
    are keyed by. None when a terminal has no key, or is kept in the private
    folder, where no other cluster sees it (`file_io.private`)."""
    try:
        import xxhash
        calls = []
        for raw in _as_list(graph.terminals):
            terminal = canonicalize_node(raw)
            if getattr(terminal.task, "_private", False):
                return None
            calls.append("/".join(terminal.task.call_key(
                *traced_call_args(terminal, graph.get(raw, []) or []))))
        return f"{name}-{xxhash.xxh64('|'.join(sorted(calls))).hexdigest()}"
    except Exception:
        return None


def _bring_in_terminals(graph: Graph, folders: list) -> None:
    """Before a declared subgraph is expanded: copy here whichever of its
    terminal images another cluster has finished in one of `folders`
    (`shared_output.mirror`). Never raises."""
    try:
        from context import local_context
        from dependency_graph.tracing import carrier_of, image_of
        from shared_output.mirror import bring_in
        for raw in _as_list(graph.terminals):
            # A terminal that only notes something on an image (its plate
            # solution) is in the folder as that image: the note is in the
            # sidecar, which comes with it.
            if getattr(carrier_of(graph, canonicalize_node(raw)).task, "_private", False):
                continue
            bring_in(folders, Path(local_context.output_dir), Path(os.fspath(image_of(graph, raw))))
    except Exception as e:
        print(f"### shared: could not look for a subgraph's products: {e!r}")


def _reclaim_skipped(graph: Graph, value: Any) -> int:
    """Delete the terminal images of a subgraph that was skipped whole
    because they were already on disk (`_terminals_cache_hit` gave `value`),
    now that the subgraph around it has concluded and nothing reads them
    again. Only an image a step of `graph` made, and none the user is shown.
    Returns how many. Never raises."""
    from cache.reclaim import delete_image
    from dependency_graph.tracing import carrier_of
    deleted = 0
    try:
        declared = getattr(graph, "terminals", None)
        terminals = _last_nodes(graph) if declared is None else _as_list(declared)
        for raw, image in zip(terminals, value if isinstance(declared, tuple) else (value,)):
            maker = canonicalize_node(carrier_of(graph, raw))
            if (getattr(maker.task, "_makes_image", False)
                    and not _is_deliverable(maker) and not _is_deliverable(canonicalize_node(raw))):
                deleted += delete_image(image, maker.name)
    except Exception as e:
        print(f"### could not delete a skipped subgraph's working images (non-fatal): {e!r}")
    return deleted


def plan_is_made(graph: Graph) -> bool:
    """Whether everything a traced plan ends in was made before: each node
    that nothing in the plan depends on is a cache hit. For a unit that is
    its terminals, by the body traced with the plan (`tracing._unit`); for a
    terminal of a unit that ends in several, the unit's. A step is made only
    after the steps it depends on, so a plan whose every end is made has
    nothing left to run, and nothing in it failed.

    A read-only probe on the plan's traced handles, the same one a unit's
    terminals are looked for with (`_terminals_cache_hit`). Never raises:
    False only means "walk the plan", which is always correct."""
    try:
        from dependency_graph.tracing import image_of, terminal_of
        ends = _last_nodes(graph)
        for raw in ends:
            node = raw
            if node.task is terminal_of:
                (node,) = graph[raw]        # one terminal of a unit: the unit, its one dependency
            body = getattr(node, "_body", None)
            if body is not None:
                if not _terminals_cache_hit(body)[0]:
                    return False
                continue
            probe = getattr(node.task, "cached_value", None)
            if probe is None:
                return False                # not a cached step: nothing says it ran
            carrier = image_of(graph, raw) if getattr(node.task, "_annotates", False) else None
            if not probe(*traced_call_args(canonicalize_node(raw), graph.get(raw, []) or []), carrier=carrier)[0]:
                return False
        return bool(ends)
    except Exception:
        return False


def _terminals_cache_hit(graph: Graph) -> "tuple[bool, Any]":
    """`(hit, value)` for a subgraph's terminals — a read-only cache probe
    that never executes anything. A hit needs every terminal; the value is
    what the concluded subgraph would have handed its consumers
    (`GraphRuntime.concluded_result`).

    Each terminal's positional args are reconstructed the way the runtime
    would bind them, except the dep slots hold the traced dep HANDLES
    instead of results (`traced_call_args`). That yields the
    same cache key: a key resolves any object carrying `content_hash` through
    `_maybe_use_content_hash`, and a handle is stamped at trace time with
    exactly the `content_hash` its result will have (the
    `content_hash := producer.call_hash` convention).

    Never raises: a failed probe just means "expand the subgraph", which is
    always correct and only slower.
    """
    try:
        from dependency_graph.tracing import image_of

        declared = getattr(graph, "terminals", None)
        terminals = _last_nodes(graph) if declared is None else _as_list(declared)
        if declared is None and len(terminals) != 1:
            return (False, None)
        values = []
        for raw in terminals:
            terminal = canonicalize_node(raw)
            cached_value = getattr(terminal.task, "cached_value", None)
            if cached_value is None:
                return (False, None)   # not a cached op (sentinel, raw remote)
            carrier = image_of(graph, raw) if getattr(terminal.task, "_annotates", False) else None
            hit, value = cached_value(*traced_call_args(terminal, graph.get(raw, []) or []),
                                      carrier=carrier)
            if not hit:
                return (False, None)
            values.append(value)
        return (True, tuple(values) if isinstance(declared, tuple) else values[0])
    except Exception:
        return (False, None)


class GraphRuntime:
    def __init__(
        self,
        graph: Graph,
        parent: GraphRuntime | None = None,
        parent_node: Node | None = None,
    ) -> None:
        canonical = canonicalize_graph(graph)

        # A subgraph ends in one node, or declares what it ends in.
        self._declared_terminals: tuple | None = _declared_terminals(graph)
        self._several_terminals = isinstance(getattr(graph, "terminals", None), tuple)
        if parent is not None and canonical:
            last = _last_nodes(canonical)
            if self._declared_terminals is None:
                assert len(last) == 1, (
                    f"Subgraph has {len(last)} terminal nodes, expected 1: "
                    f"{[str(n) for n in last]}"
                )
            else:
                assert all(n in self._declared_terminals for n in last), (
                    f"Subgraph ends in nodes it does not declare as terminals: "
                    f"{[str(n) for n in last if n not in self._declared_terminals]}"
                )

        self.parent = parent
        self.parent_node = parent_node
        # In a declared subgraph: the nodes whose images outlive it. None in
        # any other graph, where every image does.
        self._kept: set | None = (None if self._declared_terminals is None
                                  else _kept_in_scope(canonical, self._declared_terminals))

        # The dependency graph: node -> list of dependency nodes
        self._graph: dict[Node, list[Node]] = defaultdict(list)
        for node, deps in canonical.items():
            self._graph[node] = list(deps)
            for dep in deps:
                if dep not in self._graph:
                    self._graph[dep] = []

        self._started: set[Node] = set()
        self._done: set[Node] = set()
        # Sharing folders (`shared_output.session`), all kept on the root:
        # the folders each cart entry is carted into, who runs what in each
        # folder, the nodes waiting for a claim to settle and until when,
        # the unit each running node holds, and the finished products still
        # to be copied into a folder.
        self.sharing: dict[tuple, list] = {}
        self.turns: dict = {}
        self.not_before: dict[tuple, float] = {}
        self._units: dict[Node, tuple] = {}
        self.left_to: dict[Node, str] = {}      # a unit another cluster is making -> that cluster
        self.outbox: list[tuple] = []
        self.sent: list[tuple] = []         # what left the outbox, in the order its copies were started
        self._outboxed: set[str] = set()   # one image can be the result of several steps
        self._shared_into: list | None = None
        # (started_at, ray node id or None) per started node — what
        # `running_snapshot` publishes as "running where, since when".
        self._placement: dict[Node, tuple[float, str | None]] = {}

        # Reverse dependencies: node -> set of nodes that depend on it.
        self._dependents: dict[Node, set[Node]] = defaultdict(set)
        for node, deps in self._graph.items():
            for dep in deps:
                self._dependents[dep].add(node)

        # Incrementally-maintained ready set: nodes whose deps are all
        # done and that haven't been started yet.
        self._ready: set[Node] = {
            n for n in self._graph
            if not self._graph[n]  # no dependencies
        }
        # Readiness transitions not yet handed to the dispatcher, oldest
        # first — the initial frontier in graph (trace) order, then every
        # dependent as it becomes ready. See drain_newly_ready().
        self._newly_ready: list[Node] = [n for n in self._graph if n in self._ready]

        # Children: nodes that returned a Graph get a child runtime.
        # Active children participate in scheduling; completed ones are
        # retained in `_completed_children` purely so the workflow-graph
        # UI can still expand a subgraph after it finishes (otherwise a
        # completed parent would visually collapse to a "simple" node).
        self._children: dict[Node, GraphRuntime] = {}
        self._completed_children: dict[Node, GraphRuntime] = {}
        # Subgraphs skipped whole because their terminals were on disk, with
        # what they handed on: `_reclaim_working` deletes those terminals
        # when they were working images of a subgraph around them.
        self._skipped_whole: dict[Node, tuple[Graph, Any]] = {}
        # {(what the plan traced ahead said, what this run's plan said): units}
        self.planned_ahead: Counter = Counter()
        self.plans: Counter = Counter()         # `_note_plan`
        self._child_done_count: int = 0

        # Per-function-name counters used for "place_image 12/34" style
        # progress display. Total is fixed for this runtime; done is
        # bumped in _mark_done.
        self._total_per_fn: Counter = Counter(
            n.task._function.__name__ for n in self._graph
        )
        self._done_per_fn: Counter = Counter()

        # Results and metadata
        self.results = ResultDict()
        self.final_result: Any = None

        # Callbacks inherited from Graph
        self.graph_update_fn: GraphUpdateFn | None = graph.graph_update_fn
        self.node_status_fn: NodeStatusFn | None = (
            graph.node_status_fn
            or (parent.node_status_fn if parent else None)
        )
        self.concluded_fn = getattr(graph, "concluded_fn", None)

        # Deterministic N-1 supersession map ({node: version_log_key}),
        # attached by `run_pipeline` to its returned sub-graph. Root holds the
        # union across all sub-graphs; `_mark_done` consults it so a display
        # tap's previous version is deleted at the MOMENT its new output lands
        # (`version_log.supersede`, called with the node's RUNTIME result).
        incoming_versions = getattr(graph, "version_supersede", None) or {}
        if parent is None:
            self._version_supersede: dict = dict(incoming_versions)
        else:
            self._version_supersede = parent._root._version_supersede
            self._version_supersede.update(incoming_versions)
        # Dispatch priority (`Graph.priority`): a sub-graph's own, else its
        # parent's — a starred pipeline's nested scopes are starred too.
        self.priority: int = getattr(graph, "priority", 0) or (parent.priority if parent is not None else 0)

        # Bumped on every state change here or in any descendant (`_touch`):
        # the workflow-graph UI re-renders a runtime only when its version
        # moved since `rendered_version` (`_fire_graph_updates`).
        self.version: int = 0
        self.rendered_version: int = -1

    @property
    def graph(self) -> dict[Node, list[Node]]:
        """The dependency graph dict. Used by workflow_graph_adapter."""
        return self._graph

    @functools.cached_property
    def expected_paths(self) -> dict[Node, str]:
        """Every node's deterministic output path (`resolve_output_paths`),
        for the workflow-graph UI. The graph never changes, so once: each path
        costs a ContextActor round trip, and re-resolving them on every status
        tick kept the dispatch loop busy rendering instead of dispatching."""
        from dependency_graph.trace_paths import resolve_output_paths
        try:
            return resolve_output_paths(self._graph)
        except Exception:
            return {}

    def is_interior(self, node: Node) -> bool:
        """Whether `node`'s image is a working value: interior to a declared
        subgraph (`tracing.subgraph`) here or anywhere above. Nothing outside
        that subgraph reads it, so it is deleted when the subgraph concludes
        (`_reclaim_working`), is no unit of work in a sharing folder and is
        never copied into one.

        A subgraph's terminal is as exposed as the subgraph itself: in a
        pipeline's graph it is a product, inside another subgraph it is that
        one's interior. Nothing in a graph nobody declared is interior, nor
        is any deliverable."""
        if self.parent is None or _is_deliverable(node):
            return False
        if self._kept is not None and node not in self._kept:
            return True
        return self.parent.is_interior(self.parent_node)

    def _touch(self) -> None:
        rt = self
        while rt is not None:
            rt.version += 1
            rt = rt.parent

    @property
    def _root(self) -> "GraphRuntime":
        """Walk up the parent chain to the root runtime — the one that owns
        the run-wide state (supersession map, landed-path census)."""
        rt = self
        while rt.parent is not None:
            rt = rt.parent
        return rt

    @property
    def done_nodes(self) -> list[Node]:
        return list(self._done)

    def get_ready(self) -> list[Node]:
        """Return nodes that are ready to run (all deps done, not yet started).

        Idempotent — safe to call multiple times.
        """
        self._propagate_completed_children()
        return list(self._ready)

    def start(self, node: Node, placed_on: str | None = None) -> None:
        """Mark a node as started (submitted to Ray), pinned to Ray node
        `placed_on` or unpinned (None)."""
        self._started.add(node)
        self._ready.discard(node)
        self._placement[node] = (time.time(), placed_on)
        self._touch()

    def started(self, node: Node) -> bool:
        return node in self._started

    def drain_newly_ready(self) -> list[tuple[GraphRuntime, Node]]:
        """Nodes that became ready since the last drain, oldest first, each
        tagged with the runtime that owns it — across the whole tree, a
        child's initial frontier included.

        run_graph's only source of work. A readiness transition is
        something `_mark_done` already observes, so it is recorded there
        and handed over here instead of being rediscovered by rescanning
        the graph: O(dependents) per completion, independent of how many
        nodes are ready or retained. Nodes started or completed meanwhile
        (driver-side cache hits) are dropped.
        """
        self._propagate_completed_children()
        out = [(self, n) for n in self._newly_ready if n in self._ready]
        self._newly_ready.clear()
        for child in self._children.values():
            if child.is_active():
                out.extend(child.drain_newly_ready())
        return out

    def node_completed(self, node: Node, result: Any) -> None:
        """Report that a node has completed with the given result.

        If result is a Graph, creates a child runtime whose ready nodes
        will be visible on the next get_ready() call.
        """
        if isinstance(result, Graph):
            _note_plan(self, node, result)
            if result.made_before and not self._carted_into_a_sharing_folder(node):
                # Every end of the entry's plan is made and every image it
                # promises is on disk: nothing of it is looked at. An entry
                # in a sharing folder is walked all the same: the walk is
                # what sends its products to the folder and takes them from it.
                entity, _, pipeline, type_tag = node.args[:4]
                print(f"### made before: {pipeline} of {type_tag} {entity.stable_hash}; nothing of it is run")
                from context import context
                from dependency_graph.members import unfinished_key
                key = unfinished_key(type_tag, entity.stable_hash, pipeline)
                if context.get(key):
                    context[key] = {}   # all of it is made: no member holds the object's next identification off
                self._mark_done(node, None, succeeded=True)
                return
            # SKIP THE WHOLE SUBGRAPH when its terminal is already a cache hit.
            # Only decidable here, at runtime: the Graph exists, so its terminal
            # and that terminal's dep handles are in hand. This matters
            # specifically for graphs holding EPHEMERAL nodes — their outputs
            # were reclaimed after the last run, so expanding would re-derive
            # every one of them just to hand the terminal a cache hit and
            # reclaim them again. Skipping hands the consumer the terminal's
            # cached value and never dispatches anything.
            #
            # A declared subgraph is skipped the same way, ephemeral nodes or not: its
            # interior was deleted when it concluded, and nothing reads it
            # once the terminals exist.
            is_scope = getattr(result, "terminals", None) is not None
            if is_scope or any(_is_ephemeral(n) for n in result):
                if is_scope and self.shared_into() and not self.is_interior(node):
                    _bring_in_terminals(result, self.shared_into())
                hit, value = _terminals_cache_hit(result)
                # A MEASUREMENT (2026-12-30), to come out again: a unit's
                # body was already traced when its pipeline was
                # (`tracing._unit`), with handles where this run has values.
                # If that plan answers "are the terminals here?" as this
                # one does, a finished unit need not be launched to find
                # out. Counted per pass, changed nothing.
                planned = getattr(node, "_body", None)
                ahead = None if planned is None else _terminals_cache_hit(planned)[0]
                self._root.planned_ahead[(ahead, hit)] += 1
                if hit:
                    self._skipped_whole[node] = (result, value)
                    self._mark_done(node, value, succeeded=True)
                    return
            # Not made yet, anywhere. In a sharing folder a declared
            # subgraph is one cluster's to run: find out whether it is ours.
            if (is_scope and self.shared_into() and not self.is_interior(node)
                    and not self.turn_for(node, _unit_of(result, node.task._function.__name__))):
                if (self, node) in self._root.not_before:
                    # Claimed, not settled: the builder is offered again then.
                    self._started.discard(node)
                    self._placement.pop(node, None)
                    self._ready.add(node)
                    self._newly_ready.append(node)
                return
            # Preflight the dynamic subgraph before splicing it in, exactly as
            # run_graph does for the top-level graph. Without this, a subgraph
            # whose deliverables are ALREADY on disk still re-dispatches its
            # entire body bottom-up — and an ephemeral intermediate whose output
            # was reclaimed then cache-MISSES and needlessly recomputes (the
            # real "bxt_correct_only ran 134x/run" churn). Lazy import:
            # `_apply_preflight` lives in dependency_graph.dependency_graph,
            # which imports this module — importing at load time would cycle.
            from dependency_graph.dependency_graph import _apply_preflight
            # is_subgraph=True: restore the single-terminal invariant if the
            # reverse-walk dropped this subgraph's funnel sentinel (a pure
            # successor of an unsatisfied final master whose consumers are still
            # on disk), else the __init__ assertion below trips with multiple
            # bare terminals.
            pruned = _apply_preflight(result, is_subgraph=True)
            if pruned:
                child = GraphRuntime(pruned, parent=self, parent_node=node)
                self._children[node] = child
                self._touch()
            else:
                # Fully satisfied — every deliverable is already on disk, so
                # there is no work to spin up. An empty subgraph would trip the
                # single-terminal assertion in GraphRuntime.__init__, so don't
                # create a child: mark the builder node done directly. Builder
                # results are consumed only by no-output completion sentinels
                # (main_processing_graph_done / run_pipeline_done) that ignore
                # the value, so `None` is the correct result here.
                self._mark_done(node, None, succeeded=True)
        else:
            # Skipped/NeverRun sentinels propagate through node_completed
            # but don't represent a real, file-producing success — gate
            # cleanup decisions accordingly.
            succeeded = result is not Skipped and result is not NeverRun
            self._mark_done(node, result, succeeded=succeeded)

    def in_subgraph(self) -> bool:
        """Whether this runtime runs a declared subgraph, or part of one."""
        return self._kept is not None or (self.parent is not None and self.parent.in_subgraph())

    def _carted_into_a_sharing_folder(self, maker: Node) -> bool:
        """Whether `maker`, a cart entry's `run_pipeline`, is of an entry carted into a sharing folder."""
        entity, _, pipeline, type_tag = maker.args[:4]
        return bool(self._root.sharing.get((type_tag, entity.stable_hash, pipeline)))

    def shared_into(self) -> list:
        """The sharing folders the cart entry this runtime works for is
        carted into (`shared_output.session`); none for most."""
        if self._shared_into is None:
            found, rt, sharing = [], self, self._root.sharing
            while sharing and rt.parent is not None:
                maker = rt.parent_node
                if getattr(getattr(maker.task, "_function", None), "__name__", "") == "run_pipeline":
                    entity, _, pipeline, type_tag = maker.args[:4]
                    found = sharing.get((type_tag, entity.stable_hash, pipeline), [])
                    break
                rt = rt.parent
            self._shared_into = found
        return self._shared_into

    def _to_outbox(self, node: Node, result: Any) -> None:
        """Note the finished images in `result` that a sharing folder of this
        entry does not have yet. A working image of a subgraph never goes,
        nor one in the private folder, which is not under the output folder."""
        folders = self.shared_into()
        if not folders or self.is_interior(node):
            return
        # The image a subgraph's terminal only notes something on (its plate
        # solution) leaves when the terminal has finished, with the note in
        # its sidecar: sent when it was made, it would reach the folder
        # without, and no other cluster could take the subgraph as finished.
        if self._declared_terminals is not None and node not in self._declared_terminals:
            return
        try:
            from context import local_context
            from shared_output.mirror import wanted
            output_dir = Path(local_context.output_dir)
            for image in (result if isinstance(result, tuple) else (result,)):
                path = getattr(image, "filename", None)
                if not path or str(path) in self._root._outboxed:
                    continue
                lacking = wanted(folders, output_dir, Path(path))
                if lacking:
                    from products.done_record import sign
                    from state.network_settings import cluster_id
                    sign(Path(path), cluster_id())      # whoever takes it knows whose work it is
                    self._root._outboxed.add(str(path))
                    self._root.outbox.append((lacking, str(output_dir), str(path)))
        except Exception as e:
            print(f"### shared: could not note {node} for copying: {e!r}")

    def turn_for(self, node: Node, unit: "str | None") -> bool:
        """Whether this cluster goes ahead with `node`, a unit of work in a
        sharing folder (`shared_output.turns`). When it does not, the
        node is either waiting for its claim to settle (`not_before` says
        until when; the caller offers it again) or concluded here as skipped,
        because another cluster is making it."""
        root = self._root
        folders = self.shared_into()
        turns = root.turns.get(folders[0]) if folders else None
        if turns is None or unit is None:
            return True
        answer = turns.ask(unit)
        if answer is None:
            root._units[node] = (turns, unit)
            return True
        if isinstance(answer, float):
            root.not_before[(self, node)] = answer
            return False
        print(f"### shared: {unit} is being made by cluster {answer}; left for a later run")
        root.left_to[node] = answer
        self._mark_done(node, Skipped, succeeded=False)
        return False

    def node_failed(self, node: Node, error: Exception) -> None:
        """Report that a node raised an exception."""
        self._mark_done(node, error, succeeded=False)
        self.final_result = error

    def ancestor_results(self, node: Node) -> list[Any]:
        """Get results from this node's dependencies."""
        return [self.results[dep] for dep in self._graph.get(node, [])]

    def make_fn_args(self, node: Node) -> list[Any]:
        """Build the argument list for a node's remote function.

        Data-dep results are placed at their ORIGINAL arg positions
        (`node._dep_positions`), so a node result can sit anywhere in the
        call — first, middle, or last — not only as a trailing arg. Nodes
        built directly (no `_dep_positions`, e.g. in tests) fall back to
        the historical literals-then-deps layout."""
        from dependency_graph.classes import reconstruct_call_args
        positions = getattr(node, "_dep_positions", None)
        literals = list(node.args)
        if positions is None:
            sig = inspect.signature(node.task._function)
            if len(sig.parameters) > len(literals):
                return literals + self.ancestor_results(node)
            return literals
        # `_dep_positions` counts the data deps exactly (robust to
        # `*cal_masters`); they sit before any ordering-only `_after`
        # deps in `graph[node]`.
        deps = self._graph.get(node, [])[: len(positions)]
        dep_values = [self.results[d] for d in deps]
        return reconstruct_call_args(literals, dep_values, positions)

    def _mark_done(self, node: Node, result: Any, succeeded: bool = True) -> None:
        self.results[node] = result
        self._done.add(node)
        held = self._root._units.pop(node, None)
        if held is not None:
            held[0].done(held[1])
        if succeeded and self._root.sharing:
            self._to_outbox(node, result)
        self._touch()
        self._done_per_fn[node.task._function.__name__] += 1
        self._ready.discard(node)

        # Check if completing this node unblocks any dependents.
        for dependent in self._dependents.get(node, ()):
            if (
                dependent not in self._started
                and dependent not in self._ready
                and all(d in self._done for d in self._graph[dependent])
            ):
                self._ready.add(dependent)
                self._newly_ready.append(dependent)


        # Graceful N/N-1, rebased on RUNTIME truth: the landed path comes from
        # the node's ACTUAL result, never a prediction. `supersede` records the
        # landed entry as the product's current version and deletes every other
        # logged version's files — the only deletion moment where supersession
        # is a local fact. Best-effort: a versioning hiccup must never fail the
        # run.
        if succeeded:
            landed = _landed_path(result)
            if landed is not None:
                key = self._root._version_supersede.get(node)
                if key is not None:
                    try:
                        from products import version_log
                        version_log.supersede(key, landed)
                    except Exception as e:
                        print(f"### version supersede failed (non-fatal) for "
                              f"{node.name}: {type(e).__name__}: {e}")

        # Don't let Skipped overwrite a meaningful result or exception.
        if result is not Skipped:
            self.final_result = result

        if self.node_status_fn is not None:
            self.node_status_fn(node, result)

    def _propagate_completed_children(self) -> None:
        """Check children; if any are done, fold their results into this runtime."""
        for node, child in list(self._children.items()):
            child._propagate_completed_children()
            if not child.is_active():
                self._child_done_count += len(child._done) + child._child_done_count
                # Roll the child's per-fn counters up so they survive
                # the child's removal from _children. Without this, the
                # UI's "place_image 12/34" denominator would shrink as
                # subgraphs finish.
                self._done_per_fn += child._done_per_fn
                self._total_per_fn += child._total_per_fn
                # The parent node "succeeds" iff the child subgraph
                # reached a real result — failed children propagate an
                # Exception in final_result, which we treat as failure
                # for cleanup-gating purposes (don't decrement consumer
                # sets for a failed parent's spot in the parent graph).
                concluded = child.concluded_result()
                parent_succeeded = not isinstance(concluded, Exception)
                self._mark_done(node, concluded, succeeded=parent_succeeded)
                if child.concluded_fn is not None:
                    try:
                        child.concluded_fn(child._graph, child.results)
                    except Exception as e:
                        print(f"### concluded_fn failed (non-fatal): {type(e).__name__}: {e}")
                # The one moment a subgraph concludes, so the one place its
                # working images can be reclaimed (`_reclaim_working`).
                # Success only: a failed graph keeps its files so a retry
                # resumes from real data instead of re-deriving everything.
                if parent_succeeded:
                    child._reclaim_working()
                # Move out of _children so we stop scheduling against
                # it, but keep it in _completed_children so the
                # workflow-graph UI can still render the subgraph.
                self._completed_children[node] = self._children.pop(node)

    def concluded_result(self) -> Any:
        """What this concluded subgraph hands its consumers: its terminal's
        result, or the tuple of them when it declares several. A subgraph
        that did not reach every terminal hands on what stopped it."""
        if not self._several_terminals:
            return self.final_result
        values = [self.results.get(t, NeverRun) for t in self._declared_terminals]
        if any(v is Skipped or v is NeverRun or isinstance(v, Exception) for v in values):
            return (self.final_result if isinstance(self.final_result, Exception)
                    else next(v for v in values if v is Skipped or v is NeverRun or isinstance(v, Exception)))
        return tuple(values)

    def _reclaim_working(self, terminals_too: bool = False) -> None:
        """Delete this concluded graph's working images, sparing what leaves it.

        Two things make an image a working value:

        * its OP says so: `@node(ephemeral=True)` means "my output is not a
          deliverable", wherever the op is used;
        * its PLACE says so: in a declared subgraph, every image that is not
          a terminal (`is_interior`). Nothing outside the subgraph reads it,
          and once the terminals are on disk the subgraph is skipped whole,
          so nothing inside reads it again either.

        THE TERMINALS ARE SPARED, even an ephemeral one: their results are
        what consumers outside this graph are about to read. That is a
        deferral, not an exemption. One level up an ephemeral terminal is an
        interior node of the enclosing graph, which reclaims it then; and a
        subgraph inside a subgraph has its terminals deleted when the outer
        one concludes (`terminals_too`), whether it ran here or was skipped
        whole because an earlier run had left them (`_skipped_whole`).

        Runs only after the graph concluded SUCCESSFULLY: a failed or killed
        graph keeps its files, so the next run picks up where this one
        stopped and deletes them when it concludes.

        An interior image is deleted only by the node that MADE it
        (`_makes_image`): a step that annotates or hands on an image it was
        given carries a file that is not this graph's to delete. Each file
        comes from the node's own RUNTIME result, never a predicted path.

        The same call can be interior here and wanted by another cart entry.
        That is deliberately untracked: the other entry finds the image gone
        and makes it again, and this subgraph, its terminals on disk, does
        not run again to delete it. Never raises: reclaim is a side effect,
        never load-bearing.
        """
        from cache.reclaim import reclaim_artifact
        from dependency_graph.dependency_graph import _terminals

        keep = set() if terminals_too else {*_terminals(self._graph), *(self._kept or ())}
        deleted = 0
        for node in self._graph:
            if node in keep:
                continue
            interior = self.is_interior(node)
            child = self._completed_children.get(node) or self._children.get(node)
            if child is not None:
                if interior:
                    child._reclaim_working(terminals_too=True)
                continue
            if node in self._skipped_whole:
                if interior:
                    deleted += _reclaim_skipped(*self._skipped_whole[node])
                continue
            result = self.results.get(node)
            if result is None:
                continue
            if not (_is_ephemeral(node) or (interior and getattr(node.task, "_makes_image", False))):
                continue
            try:
                reclaim_artifact(node, result, self.make_fn_args(node))
                deleted += 1
            except Exception as e:
                print(f"### working-image reclaim failed (non-fatal) for "
                      f"{node.name}: {type(e).__name__}: {e}")
        if deleted:
            print(f"### reclaimed {deleted} working output(s) from a "
                  f"concluded graph")

    def is_active(self) -> bool:
        """True if there is still work to do at this level or any child."""
        self._propagate_completed_children()
        if self._ready or (len(self._done) + len(self._children) < len(self._graph)):
            return True
        return any(c.is_active() for c in self._children.values())

    def get_all_ready(self) -> list[tuple[GraphRuntime, Node]]:
        """Return (runtime, node) pairs for all ready nodes in the tree.

        This is the main interface for run_graph — it returns ready nodes
        from all levels, each tagged with the runtime that owns them.
        """
        self._propagate_completed_children()

        result = [(self, n) for n in self.get_ready()]
        for child in self._children.values():
            if child.is_active():
                result.extend(child.get_all_ready())
        return result

    # --- Status / introspection ---

    def waiting_count(self) -> int:
        return len(self._graph) - len(self._started) - len(self._ready)

    def get_status(self) -> GraphStatus:
        done_count = len(self._done) + self._child_done_count
        # Parent nodes whose function returned a child Graph aren't doing
        # work themselves; the actual in-flight work is in the child's
        # in_flight_nodes when its get_status() is folded in below.
        in_flight = self._started - self._done - self._children.keys()
        status = GraphStatus(
            done_count=done_count,
            ready_nodes=self.get_ready(),
            in_flight_nodes=list(in_flight),
            waiting_count=self.waiting_count(),
            done_per_fn=Counter(self._done_per_fn),
            total_per_fn=Counter(self._total_per_fn),
            in_flight_placement={n: self._placement[n] for n in in_flight
                                 if n in self._placement},
        )
        for child in self._children.values():
            status = status + child.get_status()
        return status

    @property
    def subgraphs_by_parent(self) -> dict[Node, "GraphRuntime"]:
        """Recursively collect all child runtimes indexed by parent node.
        Includes completed subgraphs so the workflow-graph UI can still
        expand a subgraph after it finishes.
        """
        result = {**self._children, **self._completed_children}
        for child in self._children.values():
            result.update(child.subgraphs_by_parent)
        for child in self._completed_children.values():
            result.update(child.subgraphs_by_parent)
        return result
