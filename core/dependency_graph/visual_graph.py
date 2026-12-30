"""Visual layer between the executed `Graph` and the rendered
workflow-graph dict the frontend consumes.

A `VisualGraph` is shaped like a `Graph` (`dict[node, list[deps]]`,
upstream-keyed) but its nodes are `VisualNode` instances — each
wraps a canonical `Node` plus enough disambiguation to allow MORE
than one VisualNode per canonical Node. That's how render-time
transforms (see `graph_transforms.py`) can express things like
"duplicate this shared cal-master Node into each consumer's
box" without touching execution semantics.

Build a VisualGraph from a `Graph` via `to_visual_graph`. Serialize
a VisualGraph to the `{skeleton, state}` dict the frontend reads
via `build_skeleton_from_visual` and `gather_state_from_visual`.
"""
from __future__ import annotations

import functools
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Callable

from cache.types import NeverRun
from context import context
from dependency_graph.classes import Graph, Node, Skipped
from file_io.types import WithSidecar
from pathlib import Path


@dataclass(frozen=True)
class VisualNode:
    """One visual rendering of a canonical Node.

    Multiple VisualNodes may share the same `canonical` (visual
    duplication of a deduped computation). Equality / hash use
    (`canonical`, `scope`, `copy_tag`) so that two VisualNodes
    rendering the same Node in the same scope are deduped.

    - `canonical`: the underlying execution-time Node. Used for
      `/api/node_status/<id>` lookup (one Node = one status entry).
    - `scope`: the boxes this rendering lives in
      (`tracing.subgraph(unit=False)`), expressed as a tuple of
      `(group_name, group_id)` segments. Empty tuple = top-level.
    - `copy_tag`: extra disambiguator for two visual copies in the
      same scope (rare; reserved for future transforms).
    """
    canonical: Node
    scope: tuple = ()
    copy_tag: str = ""

    @property
    def visual_id(self) -> str:
        suffix = _scope_suffix(self.scope)
        tag = f":{self.copy_tag}" if self.copy_tag else ""
        return f"{_canonical_id(self.canonical)}@{suffix}{tag}"

    @property
    def op_name(self) -> str:
        """Friendly graph label: the op's decorator-declared
        `display_name=` when present, else the function name. The
        structural source hash strips decorator lists, so declaring or
        editing a display_name never re-keys the op."""
        task = self.canonical.task
        return (
            getattr(task, "_display_name", None)
            or getattr(getattr(task, "_function", None), "_display_name", None)
            or task._function.__name__
        )


VisualGraph = dict[VisualNode, list[VisualNode]]


def _canonical_id(node: Node) -> str:
    """Stable string id of a canonical Node — what
    `/api/node_status/<id>` keys on."""
    return f"{node.task._function.__name__}_{hash(node)}"


def _scope_suffix(scope: tuple) -> str:
    """String form of a scope tuple, used in `visual_id`. `()` →
    `"root"`; nested scopes concat the per-segment `group_id`."""
    if not scope:
        return "root"
    return "_".join(gid for (_name, gid) in scope)


def _synthetic_group_id(segment: tuple) -> str:
    """Skeleton entry id for a synthetic lexical-group container.
    `segment` is a `(name, group_id)` pair."""
    name, gid = segment
    return f"group_{name}_{gid}"


def _group_path_of(node: Node) -> tuple:
    """The lexical scope a canonical Node was traced into.
    `tracing.record()` sets `_group_path` to the boxes open at
    that moment; Nodes that bypass `record()` (e.g.
    the `run_pipeline_done` sentinel) default to `()`."""
    return getattr(node, "_group_path", ())


def to_visual_graph(graph: Graph) -> VisualGraph:
    """Identity-mapped: one VisualNode per canonical Node, with
    scope taken from the Node's `_group_path`. The transforms
    in `graph_transforms.py` then rewrite this into the sanitized
    shape the viewer displays."""
    nodes: dict[Node, VisualNode] = {}
    for k, deps in graph.items():
        if not isinstance(k, Node):
            continue
        nodes.setdefault(k, VisualNode(canonical=k, scope=_group_path_of(k)))
        for d in deps:
            if isinstance(d, Node):
                nodes.setdefault(d, VisualNode(canonical=d, scope=_group_path_of(d)))

    out: VisualGraph = {}
    for k, deps in graph.items():
        if not isinstance(k, Node):
            continue
        out[nodes[k]] = [nodes[d] for d in deps if isinstance(d, Node)]
    # Include dep-only nodes (referenced from a key's deps but not
    # themselves a key in `graph`).
    for vn in nodes.values():
        out.setdefault(vn, [])
    return out


class Planned:
    """A unit subgraph drawn from its traced body (`tracing.subgraph`): what
    its box opens onto while the unit has no runtime of its own, because it
    has not been launched yet or was skipped whole. It stands in for the
    runtime the serializers read. Nothing in it has a result: whether a step
    is done is read from the disk when the graph is served
    (`compute_graphs._overlay_durable_state`)."""
    subgraphs_by_parent: dict = {}
    results: dict = {}
    filenames: dict = {}

    def __init__(self, body: Graph) -> None:
        # A dependency outside the body is a step of the graph around it,
        # drawn there.
        self.graph = {node: [d for d in deps if d in body] for node, deps in body.items()}
        self.expected_paths = _planned_paths(body)

    @functools.cached_property
    def drawn(self) -> tuple[list, dict]:
        """`(skeleton, state)`. Nothing in it changes while the unit has no
        runtime, so it is drawn once: a graph is drawn again at every change
        of state around it, and each path costs a round trip to the context."""
        vg = to_visual_graph(self.graph)
        return build_skeleton_from_visual(vg, self), gather_state_from_visual(vg, self)


def _planned_paths(body: Graph) -> dict[Node, str]:
    """Where each step of a traced body will put its image, from its handles
    (`tracing.image_of`); a terminal that is itself a unit carries its own."""
    from dependency_graph.classes import reconstruct_call_args
    paths: dict[Node, str] = {}
    for node, deps in body.items():
        filename_fn = getattr(node.task, "filename_fn", None)
        if filename_fn is None:
            if getattr(node, "_presents_path", None):
                paths[node] = node._presents_path
            continue
        positions = getattr(node, "_dep_positions", None)
        deps = list(deps) if positions is None else list(deps)[: len(positions)]
        try:
            paths[node] = str(filename_fn(*reconstruct_call_args(list(node.args), deps, positions)))
        except Exception:
            pass    # drawn without a path: its state then follows the unit's
    return paths


def inside(node: Node, subgraphs_by_parent: dict) -> Any:
    """What the box of `node` opens onto: the runtime of a launched subgraph,
    else a unit's traced body (`Planned`). None for a step that is no
    subgraph. Every unit has one or the other, so every unit is a box."""
    rt = subgraphs_by_parent.get(node)
    if rt is None and getattr(node, "_body", None) is not None:
        rt = node.__dict__.get("_planned")      # kept on the node, see `Planned.drawn`
        if rt is None:
            rt = node._planned = Planned(node._body)
    return rt


# ---------------------------------------------------------------------------
# Serialization: VisualGraph → `{skeleton, state}` for the frontend.
# ---------------------------------------------------------------------------


def _state_string(rt, node: Node) -> str:
    result = rt.results.get(node, NeverRun)
    return (
        "NO_STATE_RUNTIME"
        if result == NeverRun
        else "SKIPPED"
        if result == Skipped
        else "FAILED"
        if isinstance(result, Exception)
        else "SUCCEEDED"
    )


# Internal-only state: the node ran & succeeded but its output file is
# gone (ephemeral cleanup). The serve layer (compute_graphs._overlay_
# durable_state) translates it to the frontend-accepted SUCCEEDED + a
# `deleted` modifier before serialization — it must never reach the
# client (`<google-workflow-graph>` throws on unknown state strings).
_RECLAIMED = "RECLAIMED"


def derive_display_state(has_output, present, outcome, live_state) -> str:
    """Per-node display state from durable signals, computed at serve time.

    `present`    — the node's expected output file exists on disk. A file
                   can't exist unless the node ran, so this alone is a
                   fully-durable "done" (independent of `outcome`).
    `outcome`    — the lean `("node_outcome", id)` record `{result_type,
                   failed}`, or None when the node never ran (or the entry
                   was evicted).
    `has_output` — the node is a file producer (has a baked expectedPath).
                   A file-less op that ran fine is SUCCEEDED, never RECLAIMED.
    `live_state` — the snapshot's baked in-session state; used only when no
                   durable record exists, so a live RUNNING/SKIPPED survives.
    """
    if present:
        return "SUCCEEDED"
    if outcome is None:
        return live_state
    if outcome.get("failed"):
        return "FAILED"
    rtype = outcome.get("result_type")
    if rtype == "SkippedType":
        return "SKIPPED"
    if rtype == "NeverRunType":
        return "NO_STATE_RUNTIME"
    return _RECLAIMED if has_output else "SUCCEEDED"


def aggregate_states(states) -> str:
    """Roll a group's state up from its children's states. `RECLAIMED`
    counts as success-like (the node ran); a group never emits it — only
    SUCCEEDED/RUNNING/FAILED/NO_STATE_RUNTIME (all frontend-valid) leave here."""
    if not states:
        return "NO_STATE_RUNTIME"
    if "FAILED" in states:
        return "FAILED"
    done = ("SUCCEEDED", "SKIPPED", _RECLAIMED)
    known = ("SUCCEEDED", "SKIPPED", "NO_STATE_RUNTIME", _RECLAIMED)
    if any(s not in known for s in states):
        # A non-terminal child (RUNNING/PENDING/…): group is in-progress.
        return "RUNNING"
    succeeded = any(s in done for s in states)
    not_run = any(s == "NO_STATE_RUNTIME" for s in states)
    if succeeded and not_run:
        # Partial: some members done, some not started yet — treat
        # as in-progress so the group doesn't flash back to "never
        # run" while the rest catches up.
        return "RUNNING"
    if succeeded:
        return "SUCCEEDED"
    return "NO_STATE_RUNTIME"


def _aggregate_state(states) -> str:
    return aggregate_states(states)


def _filter_of(node: Node) -> str | None:
    """Filter this node carries, from its literal args. Thin wrapper over
    the canonical accessor; pipeline ops carry `filter` as a literal arg
    on sinks like `merge_target_channel`, `place_image`, `merge_images`,
    and stack ops carry a `.filter`-bearing stack."""
    from dependency_graph.node_introspection import filter_of
    return filter_of(node, node.args)


def _target_of(node: Node) -> str | None:
    """The target a node's literal args carry, by id: the per-panel ops
    (channel merge, placement, a target's colour tail) are handed their
    Target. By type: a Mosaic and a Sky list stacks too, and are not one."""
    from targets.types import Target
    for a in getattr(node, "args", ()) or ():
        if isinstance(a, Target):
            return str(a.id)
    return None


def _stack_of(node: Node) -> str | None:
    """The stack a node's literal args carry, by stable hash: stack ops
    (`stack_files`, `integrate_with_siril`, the calibration steps) are handed
    their stack, the object with runs inside it, which a Run is not."""
    for a in getattr(node, "args", ()) or ():
        if hasattr(a, "contents") and getattr(a, "stable_hash", None):
            return str(a.stable_hash)
    return None


# The tags every snapshot node carries: for each kind, the ids of the objects
# whose ancestor closure reaches the node. The read-time slices in
# `web_server/backend/compute_graphs.py` prune on them, and the serve layer
# strips them before the frontend sees a node.
SLICE_TAGS: dict[str, Callable[[Node], str | None]] = {
    "filters": _filter_of,
    "targets": _target_of,
    "stacks": _stack_of,
}


# Which kinds of carrier decide whether a node is one key's own work: a
# target's work is its own ops and its stacks'; a stack's is its own ops
# under the targets it belongs to; a filter's is anything of that filter.
_OWN_KINDS = {"filters": ("filters",), "targets": ("targets", "stacks"), "stacks": ("stacks", "targets")}


def _carriers(node: Node) -> frozenset[tuple[str, str]]:
    """The `(kind, key)` pairs a node carries in its own literal args."""
    return frozenset((kind, k) for kind, key_of in SLICE_TAGS.items()
                     if (k := key_of(node)) is not None)


def _owners(vg: VisualGraph, carriers: dict, kinds: tuple, own_sets: dict) -> tuple[dict, set]:
    """Per node, who reads it: its own carriers of `kinds`, or else the
    owners of its children, skipping the hubs. A hub is a node with no
    carrier of its own that no single object's own work accounts for: a
    night-sky flat read by every stack's gain fit, a mosaic's viewbox read
    by every panel's placement. Skipping hubs is what keeps a stack's
    solved master the stack's, although the viewbox reads it too. Returns
    the owners and the set of hubs."""
    children: dict[VisualNode, list[VisualNode]] = {vn: [] for vn in vg}
    for vn, deps in vg.items():
        for dep in deps:
            children.setdefault(dep, []).append(vn)
    owners: dict[VisualNode, frozenset] = {}
    hubs: set[VisualNode] = set()
    for start in vg:
        stack = [(start, False)]
        while stack:
            vn, children_done = stack.pop()
            if vn in owners:
                continue
            mine = frozenset(c for c in carriers[vn] if c[0] in kinds)
            if mine:
                owners[vn] = mine
            elif children_done:
                readers = frozenset().union(*(owners[c] for c in children[vn] if c not in hubs))
                owners[vn] = readers
                if readers and not any(readers <= own for own in own_sets.values()):
                    hubs.add(vn)
            else:
                stack.append((vn, True))
                stack.extend((c, False) for c in children[vn] if c not in owners)
    return owners, hubs


def _own_work(kind: str, carriers: dict) -> dict[str, frozenset]:
    """Per key of `kind`, the carriers that count as its own work: itself,
    and for a target its stacks, for a stack the targets it belongs to."""
    stacks_of: dict[str, set[str]] = {}
    for vn in carriers:
        for a in getattr(vn.canonical, "args", ()) or ():
            if hasattr(a, "stack_ids") and not callable(getattr(a, "panel_numbers", None)):
                stacks_of.setdefault(str(a.id), set()).update(str(s) for s in a.stack_ids)
    own: dict[str, set] = {}
    for cs in carriers.values():
        for k, key in cs:
            if k == kind:
                own.setdefault(key, {(kind, key)})
    if kind == "targets":
        for key, o in own.items():
            o.update(("stacks", s) for s in stacks_of.get(key, ()))
    if kind == "stacks":
        for key, o in own.items():
            o.update(("targets", t) for t, ss in stacks_of.items() if key in ss)
    return {key: frozenset(o) for key, o in own.items()}


def _membership(vg: VisualGraph, kind: str) -> dict[VisualNode, set[str]]:
    """Per VisualNode, the keys of `kind` whose work the node is part of. A
    walk upstream from each key's carriers (the nodes naming it in their
    literal args) follows every node that only the key's own ops read, so a
    stack's slice is its chain back to its inputs and a panel's its stacks'
    chains and its own channel work. A hub, a node many objects' ops read
    (a mosaic's viewbox, fed by every panel; a night-sky flat, built from
    many stacks), is tagged as the input it is but not followed, so nothing
    of the other objects' work comes along; and reading by a hub does not
    make a node shared, or every solved master would be the viewbox's. An
    empty set means no carrier lies downstream of the node."""
    carriers = {vn: _carriers(vn.canonical) for vn in vg}
    kinds = _OWN_KINDS[kind]
    own_work = _own_work(kind, carriers)
    owners, hubs = _owners(vg, carriers, kinds, own_work)
    membership: dict[VisualNode, set[str]] = {vn: set() for vn in vg}
    for key, own in own_work.items():
        seen: set = set()
        stack = [vn for vn in vg if (kind, key) in carriers[vn]]
        while stack:
            vn = stack.pop()
            if vn in seen:
                continue
            seen.add(vn)
            membership[vn].add(key)
            for dep in vg.get(vn, []):
                if dep in seen:
                    continue
                if (kind, key) in carriers[dep] or (dep not in hubs and owners[dep] <= own):
                    stack.append(dep)
                else:                      # an input others read too: shown, not followed
                    seen.add(dep)
                    membership[dep].add(key)
    return membership


def _resolved_filename(rt, node: Node, output_dir) -> str | None:
    """Resolve the on-disk output filename for a Node, if known by
    the runtime. Used by the frontend's `imageUrl` field."""
    try:
        fragment = rt.filenames.get(node)
        if fragment is None:
            return None
        resolved = fragment.resolve_at(output_dir)
        if os.path.exists(resolved):
            return os.fspath(resolved)
    except (AttributeError, KeyError, TypeError):
        pass
    return None


def _said(value) -> str | None:
    """A filter worth showing: calibration frames carry the word "none"."""
    return str(value) if value and str(value).lower() != "none" else None


def _node_description(node) -> str | None:
    """A graph node's subtitle: what tells it apart from the other nodes of
    its op. For a per-panel op the **panel number**, the identifier the user
    recognizes (it labels the mosaic-viewer polygons and is the "Panel N"
    prefix of the Telescopius/text export, via `Mosaic.panel_numbers`). Then
    the frames a stack's op works on ("light H 300 s", "dark 300 s"), or else
    the filter the node is handed. Blank beats the opaque node id.
    Best-effort, never raises; duck-typed so it stays a local read of
    `node.args`, not a type dependency."""
    try:
        args = getattr(node, "args", ()) or ()
        parts = []
        mosaic = next(
            (a for a in args if callable(getattr(a, "panel_numbers", None))), None
        )
        if mosaic is not None:
            panels = mosaic.panel_numbers()
            # Not the mosaic itself: it is named after its oldest panel, so
            # its id is that panel's, and a mosaic-wide step is no panel's.
            target = next((a for a in args if a is not mosaic and getattr(a, "id", None) in panels), None)
            if target is not None:
                parts.append(f"Panel {panels[target.id]}")
        stack = next((a for a in args if hasattr(a, "contents") and getattr(a, "image_type", None)), None)
        if stack is not None:
            exposure = getattr(stack, "exposure", None)
            parts.append(" ".join(x for x in (
                str(stack.image_type), _said(getattr(stack, "filter", None)),
                # Three figures, never an exponent: "0.217 s", "1800 s". A bias has none to speak of.
                f"{float(f'{exposure:.3g}'):g} s" if exposure and exposure >= 0.01 else None,
            ) if x))
        elif not getattr(getattr(node.task, "_function", node.task), "_tap_filter", None) \
                and not getattr(node.task, "_tap_filter", None):
            # A filter the op was handed, not one it declares to route its tap
            # by (`@node(filter="RGB")` on a colour image made of S, H and O).
            filter = _said(_filter_of(node))
            if filter:
                parts.append(filter)
        return " · ".join(parts) or None
    except Exception:
        return None


def _panel_numbers(rt) -> dict:
    """`{target id: its panel number}` when `rt` works for a mosaic in the
    cart (the runtime under its `run_pipeline` node); empty otherwise."""
    while getattr(rt, "parent", None) is not None:
        maker = rt.parent_node
        if getattr(getattr(maker.task, "_function", None), "__name__", "") == "run_pipeline":
            numbers = getattr(maker.args[0], "panel_numbers", None)
            return numbers() if callable(numbers) else {}
        rt = rt.parent
    return {}


def gather_state_from_visual(
    vg: VisualGraph,
    rt,
    subgraphs_by_parent: dict[Node, Any] | None = None,
) -> dict[str, dict]:
    """One meta entry per VisualNode (keyed by `visual_id`) plus
    one synthetic-group entry per distinct scope prefix. The
    state field comes from the canonical Node's runtime result."""
    if subgraphs_by_parent is None:
        subgraphs_by_parent = {}
    tags = {tag: _membership(vg, tag) for tag in SLICE_TAGS}
    # Bake each node's UNCONDITIONAL expected output path (deterministic,
    # NOT existence-gated like `imageUrl`) so the serve layer can `os.path.
    # exists` it per node — this is what lets completed prior-run nodes
    # render as done regardless of the current session. Resolved once per
    # runtime (`GraphRuntime.expected_paths`), as is the output dir per render:
    # each read is a ContextActor round trip.
    path_map = rt.expected_paths
    output_dir = context.output_dir
    panels = _panel_numbers(rt)
    meta: dict[str, dict] = {}

    for vn in vg:
        node = vn.canonical
        entry: dict[str, Any] = {
            "displayName": vn.op_name,
            "state": _state_string(rt, node),
            **{tag: sorted(by_vn.get(vn, ())) for tag, by_vn in tags.items()},
            "options": {
                "imageUrl": f"/api/open_image/{_resolved_filename(rt, node, output_dir)}",
            },
        }
        expected = path_map.get(node)
        if expected is not None:
            entry["options"]["expectedPath"] = expected
        desc = _node_description(node)
        # A step of one panel says which, also when it is not handed the
        # mosaic to say it with (`_node_description`): two panels' steps of
        # one op and one filter are otherwise the same words twice.
        (panel,) = [panels.get(t) for t in entry["targets"]] if len(entry["targets"]) == 1 else (None,)
        if panel and "Panel " not in (desc or ""):
            desc = " · ".join(x for x in (f"Panel {panel}", desc) if x)
        if desc:
            entry["description"] = desc
        call_hash = getattr(node, "_call_hash", None)
        if call_hash:   # where the record of its run is kept (`logging.run_key`)
            entry["options"]["run"] = f"{node.task._function.__name__}/{call_hash}"
        left_to = getattr(getattr(rt, "_root", None), "left_to", {}).get(node)
        if left_to:     # another cluster is making it (`shared_output.turns`); the serve layer says who
            entry["options"]["elsewhere"] = left_to
        sub_rt = inside(node, subgraphs_by_parent)
        if sub_rt is not None:
            entry["hasControlNode"] = True
            # `subgraph` is for the serve layer only: it shows a subgraph's
            # inside whole, and works a planned one's states out from the disk.
            if isinstance(sub_rt, Planned):
                entry["subgraph"] = "planned"
                entry["groupMeta"] = sub_rt.drawn[1]
            else:
                entry["subgraph"] = "launched"
                entry["groupMeta"] = gather_state_from_visual(
                    to_visual_graph(sub_rt.graph), sub_rt, sub_rt.subgraphs_by_parent,
                )
                if _subgraph_has_exception(sub_rt, subgraphs_by_parent):
                    entry["state"] = "FAILED"
        meta[vn.visual_id] = entry

    # Synthetic group entries: for every distinct prefix of every
    # VisualNode's scope, one collapsible group entry. State and the
    # slice tags aggregate across all members reachable through this
    # prefix.
    by_prefix: dict[tuple, list[VisualNode]] = defaultdict(list)
    for vn in vg:
        for k in range(1, len(vn.scope) + 1):
            by_prefix[vn.scope[:k]].append(vn)

    # Map each prefix to the set of one-deeper child prefixes that
    # exist — these are nested synthetic groups that should appear
    # in this group's `groupMeta` (so the frontend can look up the
    # nested group's displayName when rendering it as a child).
    children_of: dict[tuple, set[tuple]] = defaultdict(set)
    for prefix in by_prefix:
        if len(prefix) >= 2:
            children_of[prefix[:-1]].add(prefix)

    # Process deepest prefixes first so a parent's `groupMeta` can
    # reference its already-built nested-group entries.
    for prefix in sorted(by_prefix, key=lambda p: -len(p)):
        members = by_prefix[prefix]
        gid = _synthetic_group_id(prefix[-1])
        if gid in meta:
            continue
        states = [_state_string(rt, m.canonical) for m in members]
        group_tags: dict[str, set] = {tag: set() for tag in tags}
        for m in members:
            for tag, by_vn in tags.items():
                group_tags[tag] |= by_vn.get(m, set())
        # groupMeta contains DIRECT children: VisualNode entries at
        # exactly this prefix, plus nested synthetic-group entries
        # one segment deeper.
        direct_members = [m for m in members if m.scope == prefix]
        group_meta = {
            m.visual_id: meta[m.visual_id]
            for m in direct_members if m.visual_id in meta
        }
        for child_prefix in children_of.get(prefix, ()):
            child_gid = _synthetic_group_id(child_prefix[-1])
            if child_gid in meta:
                group_meta[child_gid] = meta[child_gid]
        meta[gid] = {
            "displayName": prefix[-1][0],
            "state": _aggregate_state(states),
            **{tag: sorted(v) for tag, v in group_tags.items()},
            "hasControlNode": True,
            "groupMeta": group_meta,
        }
        # A box whose steps all say the same thing says it too: one stack's
        # master among six is then told apart without opening it.
        said = {m["description"] for m in group_meta.values() if m.get("description")}
        if len(said) == 1:
            meta[gid]["description"] = said.pop()
    return meta


def _subgraph_has_exception(rt, subgraphs_by_parent) -> bool:
    if any(isinstance(rt.results.get(n, NeverRun), Exception) for n in rt.graph):
        return True
    for n in rt.graph:
        if n in subgraphs_by_parent:
            if _subgraph_has_exception(subgraphs_by_parent[n], subgraphs_by_parent):
                return True
    return False


def build_skeleton_from_visual(
    vg: VisualGraph,
    rt,
    subgraphs_by_parent: dict[Node, Any] | None = None,
) -> list[dict]:
    """Build the recursive skeleton tree the frontend renders.

    Each lexical scope prefix becomes a synthetic `type: "group"`
    entry; VisualNodes at the exact scope appear as `type:
    "execution"`, or `type: "group"` if their canonical Node is a
    subgraph (`inside`)."""
    if subgraphs_by_parent is None:
        subgraphs_by_parent = {}
    return _build_subskeleton_visual(vg, rt, subgraphs_by_parent, group_prefix=())


def _build_subskeleton_visual(
    vg: VisualGraph,
    rt,
    subgraphs_by_parent: dict[Node, Any],
    group_prefix: tuple,
) -> list[dict]:
    L = len(group_prefix)

    direct: list[VisualNode] = []
    subgroup_members: dict[tuple, list[VisualNode]] = {}
    for vn in vg:
        if vn.scope[:L] != group_prefix:
            continue
        if len(vn.scope) == L:
            direct.append(vn)
        else:
            seg = vn.scope[L]
            subgroup_members.setdefault(seg, []).append(vn)
    direct.sort(key=lambda vn: vn.visual_id)

    entry_kind: dict[str, tuple] = {}
    ordered_ids: list[str] = []
    for vn in direct:
        entry_kind[vn.visual_id] = ("node", vn)
        ordered_ids.append(vn.visual_id)
    for seg in sorted(subgroup_members):
        gid = _synthetic_group_id(seg)
        entry_kind[gid] = ("group_segment", seg)
        ordered_ids.append(gid)

    def project(vn: VisualNode) -> str:
        if len(vn.scope) == L:
            return vn.visual_id
        return _synthetic_group_id(vn.scope[L])

    # Forward adjacency at this level (dep_id → downstream_ids).
    # The VisualGraph is already de-transparented and duplicated by
    # the transforms, so no scope-matching heuristics here — just a
    # straight projection.
    forward: dict[str, set[str]] = defaultdict(set)
    for downstream, deps in vg.items():
        if downstream.scope[:L] != group_prefix:
            continue
        d_id = project(downstream)
        for upstream in deps:
            if upstream.scope[:L] != group_prefix:
                continue
            u_id = project(upstream)
            if u_id == d_id:
                continue
            if u_id not in entry_kind or d_id not in entry_kind:
                continue
            forward[u_id].add(d_id)

    has_incoming = {x for s in forward.values() for x in s}
    roots = [eid for eid in ordered_ids if eid not in has_incoming]

    existing: dict[str, dict] = {}

    def build_entry(entry_id: str) -> dict:
        if entry_id in existing:
            return {"id": entry_id, "type": existing[entry_id]["type"]}
        kind, payload = entry_kind[entry_id]
        if kind == "node":
            vn: VisualNode = payload
            sub_rt = inside(vn.canonical, subgraphs_by_parent)
            if sub_rt is not None:
                result = {
                    "id": entry_id,
                    "type": "group",
                    "definition": sub_rt.drawn[0] if isinstance(sub_rt, Planned) else build_skeleton_from_visual(
                        to_visual_graph(sub_rt.graph), sub_rt, sub_rt.subgraphs_by_parent,
                    ),
                }
            else:
                result = {"id": entry_id, "type": "execution"}
        else:
            seg = payload
            result = {
                "id": entry_id,
                "type": "group",
                "definition": _build_subskeleton_visual(
                    vg, rt, subgraphs_by_parent,
                    group_prefix=group_prefix + (seg,),
                ),
            }
        children = [build_entry(c) for c in sorted(forward.get(entry_id, set()))]
        if children:
            result["next"] = children
        existing[entry_id] = result
        return result

    return [build_entry(r) for r in roots]
