"""Pure — no Ray. A cart entry is traced once per pass and the pass is serial:
every trace, then the sweep, then the pipelines. `run_pipeline` takes its
`trace_cart_item`'s graph as its last arg instead of tracing again (the cache
never stores a Graph; 2026-11-06 75a1 was traced twice, 18-29 min each, before
its pipeline started) and waits for the sweep, which waits on every trace, so
the sweep walks a tree nothing writes."""
from compute_graph.compute_graph import run_pipeline, sweep_orphans, trace_cart_item
from dependency_graph.classes import Graph, Node
from dependency_graph.graph_runtime import GraphRuntime


def test_a_pipeline_takes_its_entrys_trace_and_starts_only_after_the_sweep():
    trace = (trace_cart_item, "entity", "cfg", "Pipeline", "mosaic")
    task = Node(run_pipeline, "entity", "cfg", "Pipeline", "mosaic", True)
    task._dep_positions = [5]
    sweep = Node(sweep_orphans)
    rt = GraphRuntime(Graph({trace: set(), task: [trace, sweep], sweep: {trace}}))
    traced = (Graph({}),)
    trace_node = next(n for n in rt._graph if n.task is trace_cart_item)
    sweep_node = next(n for n in rt._graph if n.task is sweep_orphans)
    task_node = next(n for n in rt._graph if n.task is run_pipeline)
    rt.start(trace_node)
    rt.node_completed(trace_node, traced)
    assert sweep_node in rt._ready and task_node not in rt._ready          # traced: the sweep may run, the pipeline waits
    assert rt.make_fn_args(sweep_node) == []
    rt.start(sweep_node)
    rt.node_completed(sweep_node, None)
    assert task_node in rt._ready                                           # swept: now the pipeline
    assert rt.make_fn_args(task_node) == ["entity", "cfg", "Pipeline", "mosaic", True, traced]
