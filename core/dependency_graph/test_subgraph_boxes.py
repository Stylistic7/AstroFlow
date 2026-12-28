"""Every subgraph is a box in the Graph tab, whether or not it ran in this
session (`tracing.subgraph`, `visual_graph.inside`).

A unit that is launched is drawn from the graph it is running. One that has
not been launched yet, or was skipped whole because its terminals were on
disk, is drawn from the body traced when the pipeline was traced: its steps'
states are then read from the disk when the graph is served, and each step
still leads to the record of the run that made its result."""
from pathlib import Path

import pytest

from context import context
from dependency_graph import run_graph
from dependency_graph.classes import Graph
from dependency_graph.graph_runtime import GraphRuntime
from dependency_graph.logging import node_report
from dependency_graph.tracing import _TRACE, record, subgraph, trace
from dependency_graph.workflow_graph_adapter import to_workflow_graph
from dependency_graph._subgraph_fixtures import (
    _sc_done, _sc_source, _sc_terminal, build_nested, build_scope,
)
from web_server.backend import compute_graphs

STEPS = ["_sc_middle", "_sc_source", "_sc_terminal"]


@pytest.fixture
def out(test_context):
    context.output_dir = Path(context.output_dir).resolve()   # macOS: /var -> /private/var
    return Path(context.output_dir)


def _pipeline(builder, seed, config, renders=None) -> Graph:
    """A pipeline's graph that calls a unit, as a pipeline calls one."""
    graph = Graph(trace(lambda: record(_sc_done, builder(seed, config))))
    if renders is not None:
        graph.graph_update_fn = renders.append
    return graph


def _box(snapshot: dict, name: str) -> dict:
    return next(m for m in snapshot["state"].values() if m["displayName"] == name)


def _entry(skeleton: list, id_prefix: str) -> dict:
    for e in skeleton:
        if e["id"].startswith(id_prefix):
            return e
        found = _entry(e.get("next", []), id_prefix)
        if found:
            return found
    return None


def _names(meta: dict) -> list:
    return sorted(m["displayName"] for m in meta["groupMeta"].values())


def test_a_unit_that_has_not_been_launched_is_a_box_onto_its_steps(out):
    snapshot = to_workflow_graph(GraphRuntime(_pipeline(build_scope, 11, "a")))
    box = _box(snapshot, "build_scope")
    assert box["subgraph"] == "planned"
    assert _names(box) == STEPS
    entry = _entry(snapshot["skeleton"], "build_scope_")
    assert entry["type"] == "group"
    source = entry["definition"][0]
    assert source["id"].startswith("_sc_source_"), "the chain, in order"
    assert source["next"][0]["id"].startswith("_sc_middle_")
    assert source["next"][0]["next"][0]["id"].startswith("_sc_terminal_")
    for step in box["groupMeta"].values():
        assert step["state"] == "NO_STATE_RUNTIME"
        assert step["options"]["run"].startswith(step["displayName"] + "/")
        assert step["options"]["expectedPath"].startswith(str(out))


def test_a_unit_inside_a_unit_is_a_box_inside_its_box(out):
    snapshot = to_workflow_graph(GraphRuntime(_pipeline(build_nested, 12, "a")))
    outer = _box(snapshot, "build_nested")
    assert _names(outer) == ["_sc_outer", "build_scope"]
    inner = next(m for m in outer["groupMeta"].values() if m["displayName"] == "build_scope")
    assert inner["subgraph"] == "planned" and _names(inner) == STEPS


def test_a_launched_unit_is_drawn_from_the_graph_it_runs(out):
    renders = []
    run_graph(_pipeline(build_scope, 13, "a", renders))
    box = _box(to_workflow_graph(renders[-1]), "build_scope")
    assert box["subgraph"] == "launched" and _names(box) == STEPS


def test_a_unit_skipped_whole_shows_what_it_left_and_the_runs_that_made_it(out):
    run_graph(_pipeline(build_scope, 14, "a"))
    renders = []
    run_graph(_pipeline(build_scope, 14, "a", renders))            # the terminal is on disk
    snapshot = compute_graphs._overlay_durable_state(to_workflow_graph(renders[-1]))
    box = _box(snapshot, "build_scope")
    assert box["subgraph"] == "planned" and box["state"] == "SUCCEEDED"
    steps = {m["displayName"]: m for m in box["groupMeta"].values()}
    assert steps["_sc_terminal"]["state"] == "SUCCEEDED" and "modifiers" not in steps["_sc_terminal"]
    for working in ("_sc_source", "_sc_middle"):
        assert steps[working]["state"] == "SUCCEEDED"
        assert steps[working]["modifiers"] == ["deleted"], "a working image, gone with the first pass"
    # No pass of the second run reached the steps; the record of the run
    # that made each result is still where the step points.
    for step_id, step in box["groupMeta"].items():
        report = node_report(context, step_id, step["options"]["run"])
        assert report["host"] and report["elapsed_s"] >= 0 and report["at"] > 0
        assert "result_type" not in report


def test_the_trace_names_the_run_the_step_will_have(out):
    """`options.run` is stamped when the pipeline is traced, from handles.
    The record is written by the worker, from the values. They agree."""
    graph = Graph(trace(lambda: record(_sc_done, _sc_terminal("a", _sc_source(15)))))
    renders = []
    graph.graph_update_fn = renders.append
    run_graph(graph)
    for step_id, step in to_workflow_graph(renders[-1])["state"].items():
        if "run" in step["options"]:
            assert "at" in node_report(context, step_id, step["options"]["run"]), step["displayName"]


@subgraph(unit=False)
def _a_box(seed, *, config="a"):
    return _in_a_box(_sc_terminal(config, _sc_source(seed)))


@subgraph(unit=False)
def _in_a_box(image):
    return record(_sc_done, image)


def test_a_box_tags_the_steps_recorded_inside_it_and_nothing_else():
    def body():
        outside = _sc_source(1)
        _a_box(2)
        return outside
    graph = trace(body)
    assert sorted((n.task._function.__name__, tuple(name for name, _ in n._group_path)) for n in graph) == [
        ("_sc_done", ("_a_box", "_in_a_box")),
        ("_sc_source", ()),
        ("_sc_source", ("_a_box",)),
        ("_sc_terminal", ("_a_box",)),
    ]


def test_a_box_is_a_plain_call_outside_a_pipeline():
    @subgraph(unit=False)
    def helper(x, *, y=1):
        return x + y
    assert _TRACE.get() is None and helper(1, y=2) == 3


def test_a_units_body_counts_its_boxes_from_itself():
    @subgraph(unit=False)
    def around(seed):
        return build_scope(seed, "a")
    graph = trace(lambda: record(_sc_done, around(3)))
    unit = next(n for n in graph if n.task._function.__name__ == "build_scope")
    assert [name for name, _ in unit._group_path] == ["around"]
    assert all(n._group_path == () for n in unit._body), "not inside `around` a second time"


def test_the_body_travels_with_the_pipelines_graph(out):
    """A pipeline is traced in a task and its graph handed to the driver."""
    import ray.cloudpickle as cloudpickle
    graph = cloudpickle.loads(cloudpickle.dumps(_pipeline(build_nested, 16, "a")))
    box = _box(to_workflow_graph(GraphRuntime(graph)), "build_nested")
    assert box["subgraph"] == "planned" and _names(box) == ["_sc_outer", "build_scope"]


def test_a_box_whose_steps_all_say_the_same_thing_says_it_too(out):
    from types import SimpleNamespace
    from dependency_graph.classes import Node

    def calibrate(stack): ...
    def declare(stack): ...
    def solve(image): ...
    boxes = {}
    for name in ("H", "O"):
        frames = SimpleNamespace(contents=(), image_type="light", filter=name, exposure=300.0,
                                 stable_hash=name, content_hash=name)
        steps = [Node(SimpleNamespace(_function=fn), frames) for fn in (calibrate, declare)]
        steps.append(Node(SimpleNamespace(_function=solve), name=name))     # says nothing
        for step in steps:
            step._group_path = (("post_processed_master", name),)
        boxes.update({steps[0]: [], steps[1]: [steps[0]], steps[2]: [steps[0]]})
    state = to_workflow_graph(GraphRuntime(Graph(boxes)))["state"]
    assert sorted(m["description"] for m in state.values() if m["displayName"] == "post_processed_master") == [
        "light H 300 s", "light O 300 s"]
