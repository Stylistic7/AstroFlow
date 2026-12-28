"""Thin adapter between the runtime's `Graph` and the
`{skeleton, state}` dict the workflow-graph viewer consumes.

The heavy lifting lives elsewhere:

* `visual_graph.py` — VisualNode/VisualGraph types and the
  serializer that turns a VisualGraph into the frontend's dict
  shape.
* `graph_transforms.py` — pure `VisualGraph → VisualGraph`
  rewrites (remove transparent nodes, duplicate shared into
  consumer scopes). `sanitize_for_display` composes them.

This module just wires those together and exposes the two
runtime-callback entry points the rest of the codebase already
imports: `store_workflow_graph` (fires from the runtime's
`graph_update_fn`) and `store_node_status` (fires from
`node_status_fn`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import ray

from cache.types import NeverRun
from context import context
from dependency_graph import GraphRuntime, Node
from dependency_graph.graph_transforms import sanitize_for_display
from dependency_graph.logging import stringify, truncate
from dependency_graph.visual_graph import (
    VisualGraph,
    build_skeleton_from_visual,
    gather_state_from_visual,
    to_visual_graph,
)
from file_io.types import WithSidecar


def node_to_id(node: Node) -> str:
    """Canonical id of a Node, used as the unmangled key for
    `/api/node_status/<id>`. Matches `VisualNode.visual_id`'s
    pre-`@` prefix, so `node_id.partition("@")[0]` unmangles a
    skeleton id back to this."""
    return f"{node.task._function.__name__}_{hash(node)}"


def to_workflow_graph(rt: GraphRuntime, *, raw: bool = False) -> dict:
    """Serialize a runtime's graph to the viewer's
    `{skeleton, state}` shape.

    `raw=False` (default) runs the `sanitize_for_display`
    transform pipeline first: drop transparent ops, duplicate
    shared Nodes into each consumer scope. `raw=True` skips the
    pipeline — useful for `?raw=1` debugging when the sanitized
    view looks wrong."""
    vg = to_visual_graph(rt.graph)
    if not raw:
        vg = sanitize_for_display(vg)
    by_parent = rt.subgraphs_by_parent
    return {
        "skeleton": build_skeleton_from_visual(vg, rt, by_parent),
        "state": gather_state_from_visual(vg, rt, by_parent),
    }


def store_workflow_graph(key: Any, rt: GraphRuntime):
    """`graph_update_fn` callback: store the sanitized workflow-
    graph snapshot at `key` in the workflow_graphs ContextActor
    dict. Called periodically by the runtime as nodes complete,
    and once at end of run."""
    from cache.context_ref import ContextRef

    wf_graph = to_workflow_graph(rt)
    cache_key = ("workflow_graphs", str(key))
    new_ref = ContextRef.store(cache_key, wf_graph)
    context.or_equals("workflow_graphs", {key: new_ref})


# ---------------------------------------------------------------------------
# node_status — keyed by canonical node_to_id (one Node = one status).
# ---------------------------------------------------------------------------
# How a step ended in the pass that last reached it. The record of the run
# that MADE its result, with its logs, is kept apart under the step's call
# hash (`logging.run_key`), where a later pass that finds the result in the
# cache leaves it alone; `logging.node_report` puts the two together for the
# UI's NodeStatusDialog.


def store_node_status(node: Node, result: Any):
    """`node_status_fn` callback: record one entry per canonical
    Node into `context[("node_status", <id>)]`."""
    if isinstance(result, ray.ObjectRef):
        result = ray.get(result)

    status_dict = dict(result_type=str(type(result).__name__))

    if isinstance(result, Exception):
        # repr, not the raw exception: a pickled exception drags its
        # traceback frames/locals (more 100 MB blobs).
        status_dict["exception"] = truncate(stringify(result))
    elif isinstance(result, (Path, WithSidecar)):
        status_dict["path"] = str(result)

    nid = node_to_id(node)
    context[("node_status", nid)] = status_dict

    # What the workflow-graph serve overlay reads to derive a node's display
    # state. Same evictable cache: best-effort, like node_status.
    context[("node_outcome", nid)] = {
        "result_type": status_dict["result_type"],
        "failed": "exception" in status_dict,
    }
