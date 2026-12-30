from flask import Blueprint, Response, request
import json
import os
import subprocess

from context import local_context as context
from third_party_tools import pixinsight

compute_graphs_bp = Blueprint("compute_graphs", __name__)

_EMPTY_WORKFLOW_GRAPH = {"skeleton": [], "state": {}}


@compute_graphs_bp.route("/api/compute_graph/status")
def compute_graph_status():
    return context.compute_graph_status or {}


# Workflow-graph routes. A snapshot exists per CART ITEM and pipeline: the
# mosaics and targets the cart names, keyed `(object_type, object_id,
# pipeline)` when their pipeline is traced. Every node of a snapshot carries
# the ids of the targets and stacks it feeds (`visual_graph.SLICE_TAGS`), so
# a target or stack page shows the part of its cart item's graph that
# pertains to it, cut from the whole on read.
_OBJECT_TAG = {"target": "targets", "stack": "stacks", "calibration_stack": "stacks"}
_HIERARCHY_TYPES = ("mosaic", "target", "stack", "calibration_stack", "sky")


def _workflow_graph(hierarchy: list[tuple[str, str]], pipeline_name, filter=None,
                    raw: bool = False) -> dict:
    """The graph behind a page. `hierarchy` is the page's own nesting,
    `[(type, id), ...]`: its head is the cart item whose snapshot holds the
    graph, its last entry the object the page is about. A deeper object gets
    the slice tagged with it; a filter, when the view is a single channel,
    cuts that again. Durable state is overlaid before any cut, server-only
    fields stripped after, the same way at every level."""
    if not pipeline_name or not hierarchy:
        return _EMPTY_WORKFLOW_GRAPH
    root_type, root_id = hierarchy[0]
    if raw and root_type == "mosaic":
        snapshot = _build_raw_workflow_graph(root_id, pipeline_name)
    else:
        wf = context["workflow_graphs"] or {}
        snapshot = _resolve_ref(wf.get((root_type, root_id, pipeline_name)))
    if snapshot is None:
        return _EMPTY_WORKFLOW_GRAPH
    snapshot = _overlay_durable_state(snapshot, _others_at_work(root_type, root_id, pipeline_name))
    leaf_type, leaf_id = hierarchy[-1]
    if len(hierarchy) > 1 and leaf_type in _OBJECT_TAG:
        snapshot = _slice_workflow_graph_by_object(snapshot, _OBJECT_TAG[leaf_type], leaf_id)
    if filter:
        snapshot = _slice_workflow_graph_by_filter(snapshot, filter)
    return _strip_server_internal_fields(snapshot)


def _others_at_work(object_type: str, object_id: str, pipeline_name: str) -> tuple | None:
    """`(this cluster, {cluster: its person's email address})` for a cart
    entry carted into a sharing folder, where part of the work may be other
    people's; None for every other entry."""
    if not context.sharing_folders:
        return None
    from shared_output import session
    from state.network_settings import cluster_id
    try:
        if (object_type, object_id, pipeline_name) not in session.membership():
            return None
        return cluster_id(), session.people()
    except Exception:
        return None     # a folder that cannot be read: the graph is drawn without it


def _parse_graph_path(rest: str):
    """`<type>/<id>` pairs as the page URL nests them, then the pipeline and
    an optional filter: `mosaic/<m>/target/<t>/stack/<s>/<pipeline>[/<filter>]`.
    None when the path has no such shape."""
    parts = rest.split("/")
    hierarchy: list[tuple[str, str]] = []
    while len(parts) >= 2 and parts[0] in _HIERARCHY_TYPES:
        hierarchy.append((parts[0], parts[1]))
        parts = parts[2:]
    if not hierarchy or not parts or len(parts) > 2:
        return None
    return hierarchy, parts[0], (parts[1] if len(parts) == 2 else None)


@compute_graphs_bp.route("/api/workflow_graph/<path:rest>")
def workflow_graph(rest: str):
    """The workflow graph behind a page, asked for the way the page URL is
    written: the hierarchy, the pipeline, then the filter of a single-channel
    view (`mosaic/<m>/target/<t>/stack/<s>/<pipeline>/<filter>`). The graph
    is the cart item's at the head of the hierarchy, cut to the object at its
    tail, so a panel or a stack shows its own part of the mosaic's graph.

    Query param `?raw=1` on a mosaic skips the `sanitize_for_display`
    transform pipeline and serializes the trace's raw graph (transparent ops
    visible, shared Nodes not duplicated). Re-traces the pipeline on the
    spot, so it's slower but only used for debugging when the sanitized view
    looks wrong."""
    parsed = _parse_graph_path(rest)
    if parsed is None:
        return _EMPTY_WORKFLOW_GRAPH
    hierarchy, pipeline_name, filter = parsed
    return _workflow_graph(hierarchy, pipeline_name, filter, raw=request.args.get("raw") == "1")


def _build_raw_workflow_graph(mosaic_id: str, pipeline_name: str) -> dict | None:
    """Re-trace `pipeline_name` for the mosaic and serialize WITHOUT
    the sanitize-for-display transforms. Returns `None` if the
    mosaic or pipeline isn't found.

    Local imports keep the heavy module deps off the import-time
    fast path."""
    from dependency_graph.graph_runtime import GraphRuntime
    from dependency_graph.workflow_graph_adapter import to_workflow_graph
    from decisions.settings import ProcessingConfig
    from mosaics.types import Mosaic
    from pipelines.registry import get_pipeline

    mosaic_ref = (context["mosaics"] or {}).get(mosaic_id)
    if mosaic_ref is None:
        return None
    mosaic = mosaic_ref.get()
    settings = context["settings"]
    config = ProcessingConfig(
        calibration_stacks=context["calibration_stacks"] or {},
        development_settings=settings.development_settings,
        min_frames_in_stack=settings.clustering_settings.min_frames_in_stack,
    )
    try:
        runner = get_pipeline(pipeline_name, processes=Mosaic)
    except Exception:
        return None
    graph = runner(mosaic, config)
    if graph is None:
        return None
    rt = GraphRuntime(graph)
    return to_workflow_graph(rt, raw=True)


#: The colour of the icon of a step another cluster made, or is making: one
#: no state of a step is drawn in.
_OTHERS_COLOUR = "#e040fb"


def _overlay_durable_state(snapshot: dict, others: tuple | None = None) -> dict:
    """Rewrite each node's `state` from DURABLE signals so the graph shows
    the most progress EVER made, not just this session. Mutates & returns
    `snapshot` (a fresh, deserialized dict).

    Per leaf: its baked `options.expectedPath` on disk ⇒ SUCCEEDED (a file
    implies the node ran — fully durable, survives restart/eviction); else
    consult the `("node_status", id)` record of how it ended to split
    ran-then-reclaimed / failed / skipped / never-ran. A run's logs are kept
    apart and never read; `node_status` is read ONLY for file-missing nodes
    and memoized per request. Groups re-aggregate from their children, except a
    unit subgraph no pass of this session launched: it is a step like any
    other, and the steps drawn inside it follow from it (`planned`). The
    internal RECLAIMED state is translated here to the frontend-accepted
    SUCCEEDED + `deleted` modifier (the DAG component throws on unknown
    state strings), so no internal state leaks to the client.

    `others` (`_others_at_work`), for an entry in a sharing folder: a step
    whose product another cluster made has its icon in another colour and
    that person's address on its second line, and a unit another cluster is
    making now is drawn running with the same marks, so the work of this
    cluster is what looks as it always did."""
    from dependency_graph.visual_graph import (
        _RECLAIMED, aggregate_states, derive_display_state,
    )
    state = snapshot.get("state", {})
    status_cache: dict = {}

    def status(nid):
        cid = nid.partition("@")[0]
        if cid not in status_cache:
            status_cache[cid] = context.get(("node_status", cid))
        return status_cache[cid]

    def show(meta, internal, deleted_because):
        if internal == _RECLAIMED:
            meta["state"] = "SUCCEEDED"
            meta["modifiers"] = ["deleted"]
            meta["callout"] = "reclaimed"
            meta["stateTooltip"] = deleted_because
        else:
            meta["state"] = internal
            # Clear any stale reclaimed decoration — defensive against a
            # snapshot dict being reused across serves (e.g. the file
            # reappeared on a re-run since the last render). These keys are
            # only ever set here, so dropping them is safe.
            for k in ("modifiers", "callout", "stateTooltip"):
                meta.pop(k, None)
        return internal

    def tag_others(meta, path, internal):
        """`internal`, or RUNNING for a unit another cluster is making."""
        if others is None:
            return internal
        from products.done_record import made_by
        me, people = others
        by = made_by(path) if path is not None else None
        making = (meta.get("options") or {}).get("elsewhere") if internal == "SKIPPED" else None
        if by and by != me:
            who = people.get(by) or "someone else"
            meta["stateTooltip"] = f"made by {who}, taken from the sharing folder"
        elif making:
            who = people.get(making) or "someone else"
            meta["state"] = internal = "RUNNING"
            meta["stateTooltip"] = f"{who} is making this"
        else:
            return internal
        # The step's own icon (a unit's, or a single step's), recoloured.
        unit = meta.get("hasControlNode") or meta.get("groupMeta")
        meta["icon"] = {"name": "group-generic" if unit else "execution", "iconset": "cloud_ai",
                        "color": _OTHERS_COLOUR}
        if not (meta.get("description") or "").endswith(who):      # a snapshot served twice is marked once
            meta["description"] = " · ".join(x for x in (meta.get("description"), who) if x)
        meta["descriptionTooltip"] = meta["description"]            # the line is cut short when it is long
        return internal

    def planned(meta, done):
        """A step inside a unit that has no runtime of its own (drawn from
        its traced body, `visual_graph.Planned`): no pass of this session
        reached it, so its state is what the disk says, and what follows
        from the unit around it being done. A working image is deleted when
        its unit finishes; a unit inside the unit is done with it."""
        gm = meta.get("groupMeta")
        if gm and not meta.get("subgraph"):
            meta["state"] = aggregate_states([planned(m, done) for m in gm.values()])
            return meta["state"]
        path = (meta.get("options") or {}).get("expectedPath")
        present = path is not None and os.path.exists(path)
        done = done or present
        for m in (gm or {}).values():
            planned(m, done)
        return show(meta, "SUCCEEDED" if present or (done and path is None)
                    else _RECLAIMED if done else "NO_STATE_RUNTIME",
                    "a working image, deleted when its subgraph finished")

    def walk(nid, meta):
        gm = meta.get("groupMeta")
        if gm and meta.get("subgraph") != "planned":
            meta["state"] = aggregate_states([walk(c, m) for c, m in gm.items()])
            return meta["state"]
        path = (meta.get("options") or {}).get("expectedPath")
        has_output = path is not None
        present = has_output and os.path.exists(path)
        ended = None if present else status(nid)
        internal = show(meta, derive_display_state(
            has_output, present, ended, meta.get("state", "NO_STATE_RUNTIME"),
        ), "ran successfully — output reclaimed by ephemeral cleanup")
        internal = tag_others(meta, path if present else None, internal)
        for m in (gm or {}).values():
            planned(m, internal in ("SUCCEEDED", _RECLAIMED))
        return internal

    for nid, meta in state.items():
        walk(nid, meta)
    return snapshot


def _slice_workflow_graph_by_filter(snapshot: dict, filter: str) -> dict:
    """The snapshot cut to one filter: the nodes tagged with it plus the
    untagged ones, which no filter-bearing sink lies downstream of (the
    shared machinery, in every filter's slice). A step is tagged with its
    filter's name as the frames give it ("Ha", "H-Alpha 3nm") and the page
    asks for a band ("H"), so the two are compared as bands."""
    from pix.tasks.filters import normalize_filter
    band = normalize_filter(filter) or filter
    return _slice_workflow_graph(
        snapshot, "filters", keep_untagged=True,
        holds=lambda tagged: any((normalize_filter(name) or name) == band for name in tagged))


def _slice_workflow_graph_by_object(snapshot: dict, tag: str, object_id: str) -> dict:
    """The snapshot cut to one target or stack: only the nodes tagged with
    it, which its own ops are downstream of. An untagged node feeds no
    target (or stack) at all, the mosaic-wide merge and colour tail among
    them, so it is left out."""
    return _slice_workflow_graph(snapshot, tag, keep_untagged=False,
                                 holds=lambda tagged: object_id in tagged)


def _slice_workflow_graph(snapshot: dict, tag: str, keep_untagged: bool, holds) -> dict:
    """Prune the snapshot's `state` and `skeleton` to the entries whose `tag`
    list `holds(tagged)` says is wanted (or, with `keep_untagged`, is empty).

    Group entries' `state` is RE-AGGREGATED from their surviving
    children, so a group that contained a FAILED descendant only
    reachable through a hidden filter shows the state of what's
    still visible (instead of the pre-computed cross-filter
    aggregate the snapshot baked in).

    A subgraph (`subgraph` in its meta) is kept or dropped as a whole: what is
    inside it is its own work and nobody else's, and its steps are not
    entries of the snapshot's `state` to be looked up by their tags."""
    state = snapshot.get("state", {})

    def visible(meta):
        tagged = (meta or {}).get(tag) or []
        return holds(tagged) or (keep_untagged and not tagged)

    # Group re-aggregation after a filter slice — shared with the build side
    # and the durable overlay via `aggregate_states` (the overlay already ran,
    # so leaf states here are already frontend-valid; RECLAIMED never appears).
    from dependency_graph.visual_graph import aggregate_states as aggregate

    def slice_meta(m):
        """Return a copy of `m` with its `groupMeta` filtered to
        visible children, and its `state` recomputed from those
        surviving children's states. Returns None if `m` itself
        isn't visible."""
        if not visible(m):
            return None
        out = dict(m)
        gm = m.get("groupMeta")
        if gm and not m.get("subgraph"):
            new_gm = {}
            for k, child in gm.items():
                sliced = slice_meta(child)
                if sliced is not None:
                    new_gm[k] = sliced
            out["groupMeta"] = new_gm
            if new_gm:
                out["state"] = aggregate([c.get("state") for c in new_gm.values()])
        return out

    new_state: dict[str, dict] = {}
    for nid, m in state.items():
        sliced = slice_meta(m)
        if sliced is not None:
            new_state[nid] = sliced

    def visible_id(node_id):
        return visible(state.get(node_id, {}))

    # A shared group (fan-in from >1 parent — e.g. `color_post_process`,
    # consumed by every filter's merge) has its `definition` baked onto only the
    # FIRST skeleton reference; later references are bare `{id, type:"group"}`
    # stubs (build_skeleton_from_visual's dedup). If the slice prunes the one
    # definition-bearing copy — its parent lives under a hidden filter — the
    # surviving stub renders as an un-expandable group. Index every group's full
    # definition so `prune` can graft it onto whichever copy survives, then
    # slice that too (mirrors what `slice_meta` already does for `groupMeta`).
    skeleton = snapshot.get("skeleton", [])
    full_defs: dict[str, list] = {}

    def _collect_defs(entries):
        for e in entries:
            if not isinstance(e, dict):
                continue
            eid = e.get("id")
            if eid is not None and isinstance(e.get("definition"), list):
                full_defs.setdefault(eid, e["definition"])
            for key in ("next", "definition"):
                if isinstance(e.get(key), list):
                    _collect_defs(e[key])

    _collect_defs(skeleton)

    # A hidden entry's visible descendants take its place, so a slice whose
    # roots are hidden (an object's slice: the skeleton's roots are the
    # night-sky flats' integrations, nobody's) still has a skeleton. A
    # descendant the pruned structure keeps elsewhere is not hoisted again.
    def ids_in(entries, out):
        for e in entries:
            nid = e.get("id")
            if nid is None or not visible_id(nid):
                continue
            out.add(nid)
            for key in ("next",) if state.get(nid, {}).get("subgraph") else ("next", "definition"):
                if isinstance(e.get(key), list):
                    ids_in(e[key], out)
        return out

    kept = ids_in(skeleton, set())

    def prune(entries):
        out = []
        for e in entries:
            nid = e.get("id")
            if nid is not None and not visible_id(nid):
                for h in prune(e.get("next", [])):
                    if h.get("id") not in kept:
                        kept.add(h.get("id"))
                        out.append(h)
                continue
            new_e = dict(e)
            if "next" in new_e:
                new_e["next"] = prune(new_e["next"])
            # Reconstruct the definition for any surviving group: a bare stub
            # grafts the id's full definition; every copy is then sliced to its
            # visible children (so `/H` expands to H's ops + the shared
            # deliverables, not all six filters' worth).
            defn = new_e.get("definition")
            if defn is None and new_e.get("type") == "group" and nid in full_defs:
                defn = full_defs[nid]
            if isinstance(defn, list):
                new_e["definition"] = defn if state.get(nid, {}).get("subgraph") else prune(defn)
            out.append(new_e)
        return out

    return {
        "skeleton": prune(skeleton),
        "state": new_state,
    }


def _strip_server_internal_fields(snapshot: dict) -> dict:
    """Drop server-only fields from every meta entry before returning to
    the frontend — the DagNode constructor rejects unknown top-level keys.
    Removes the slice tags (`visual_graph.SLICE_TAGS`: filters, targets,
    stacks), a subgraph's `subgraph` mark and the baked `options.expectedPath` (used by
    `_overlay_durable_state`; an absolute on-disk path that must not leak).
    Recurses into `groupMeta`, which nests meta dicts for synthetic-group /
    subgraph entries."""
    from dependency_graph.visual_graph import SLICE_TAGS

    def strip(meta):
        out = {k: v for k, v in meta.items() if k not in SLICE_TAGS and k != "subgraph"}
        opts = out.get("options")
        if isinstance(opts, dict) and "expectedPath" in opts:
            out["options"] = {k: v for k, v in opts.items() if k != "expectedPath"}
        if "groupMeta" in out:
            out["groupMeta"] = {
                nid: strip(m) for nid, m in out["groupMeta"].items()
            }
        return out

    state = {nid: strip(m) for nid, m in snapshot.get("state", {}).items()}
    return {"skeleton": snapshot.get("skeleton", []), "state": state}


def _resolve_ref(ref):
    """Pull a workflow_graphs ContextRef's payload. Returns None
    if the ref itself is None or its underlying entry has been
    evicted from the cache — the index dict can outlive a wipe
    of the per-graph data."""
    if ref is None:
        return None
    try:
        return ref.get()
    except Exception:
        return None


def _json_default(obj):
    try:
        return str(obj)
    except Exception:
        return repr(obj)


@compute_graphs_bp.route("/api/node_status/<node_id>")
def node_status(node_id):
    from dependency_graph.logging import node_report
    return json.dumps(node_report(context, node_id, request.args.get("run")), default=_json_default)


@compute_graphs_bp.route("/api/open_node_result_path/<node_id>")
def open_node_result_path(node_id):
    node_id = node_id.partition("@")[0]
    status = context[("node_status", node_id)]
    if "path" in status:
        from file_io.planar import reconstruct_planar_tiff
        filename = str(reconstruct_planar_tiff(status["path"]))
        print(f"### opening filename {filename}")
        subprocess.Popen(
            [
                pixinsight("PixInsight.app", "Contents", "MacOS", "PixInsight"),
                filename,
            ]
        )

        return Response(status=200)
