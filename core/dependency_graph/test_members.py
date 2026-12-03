"""The members a pipeline run left unfinished: attribution by identity, the
record a concluding run writes, and the runtime firing it. Pure, no Ray:

    PYTHONPATH=. pytest --noconftest dependency_graph/test_members.py
"""
from types import SimpleNamespace

from cache.types import NeverRun
from dependency_graph.classes import Graph, Node, Skipped
from dependency_graph.graph_runtime import GraphRuntime
from dependency_graph import members


class _Task:
    def __init__(self, name):
        def fn():
            pass
        fn.__name__ = name
        fn.__module__ = "test_members"
        self._function = fn


def _node(op, *args, tag=""):
    """A node is known by its name, so arg-less ones take a tag to stay apart."""
    return Node(_Task(op), *args, name=f"{op}:{tag}{','.join(str(getattr(a, 'stable_hash', a)) for a in args)}")


def _entity(stable_hash):
    return SimpleNamespace(stable_hash=stable_hash)


def _sky_run():
    """Two stacks' master chains under one sky: `a`'s integration raises,
    `b`'s is fine; the sky's own nodes and the run's sentinel follow."""
    sky, a, b, cal = _entity("sky-H"), _entity("a"), _entity("b"), _entity("dark-1")
    cal_master = _node("integrate", cal)
    int_a, int_b = _node("integrate", a), _node("integrate", b)
    solve_a, solve_b = _node("solve", tag="a"), _node("solve", tag="b")
    post_a, post_b = _node("post", a), _node("post", b)
    analyze_a = _node("analyze", tag="a")
    pairs = _node("pairs", sky)
    publish = _node("publish", sky)
    done = _node("done")
    graph = Graph({
        cal_master: [], int_a: [cal_master], int_b: [cal_master],
        solve_a: [int_a], solve_b: [int_b], post_a: [solve_a], post_b: [solve_b],
        analyze_a: [solve_a], pairs: [post_b], publish: [pairs],
        done: [analyze_a, post_a, publish],
    })
    boom = RuntimeError("Siril stack.ssf exited 1.")
    results = {cal_master: "cal", int_a: boom, int_b: "mb", solve_a: Skipped, solve_b: "sb",
               post_a: NeverRun, post_b: "pb", analyze_a: NeverRun, pairs: "p", publish: "manifest",
               done: Skipped}
    return sky, graph, results, locals()


def test_a_failed_chain_is_attributed_to_its_stack_and_nothing_else():
    sky, graph, results, n = _sky_run()
    assert members.identities_of(graph, n["solve_a"]) == {"a"}, "a dependency's identity, one branch up"
    assert members.identities_of(graph, n["done"]) == {"a", "sky-H"}, "the sentinel is everyone's"
    assert members.identity_of(graph, n["solve_b"]).stable_hash == "b"
    unfinished = members.unfinished_members(graph, results, sky)
    assert set(unfinished) == {"a"}, "b landed; the sky's own nodes and the sentinel are not members"
    assert unfinished["a"] == {"op": "integrate", "failed": True, "error": "Siril stack.ssf exited 1."}


def test_a_member_skipped_for_a_failure_elsewhere_is_recorded_as_skipped():
    sky, graph, results, n = _sky_run()
    results[n["cal_master"]] = ValueError("no frames")
    results[n["int_a"]] = Skipped
    results[n["int_b"]] = Skipped
    unfinished = members.unfinished_members(graph, results, sky)
    assert set(unfinished) == {"a", "b", "dark-1"}, "the dark stack's failure is on record too"
    assert unfinished["b"] == {"op": "integrate", "failed": False, "error": ""}
    assert unfinished["dark-1"]["failed"]


def test_the_record_is_written_under_the_item_and_pipeline(monkeypatch):
    store = {}
    monkeypatch.setattr(members, "context", store)
    sky, graph, results, _ = _sky_run()
    members.store_unfinished_members(sky, "Siril + OSS Mosaic (no per-panel GraXpert)", "sky", graph, results)
    assert store == {("unfinished", "sky", "sky-H", "Siril + OSS Mosaic (no per-panel GraXpert)"):
                     {"a": {"op": "integrate", "failed": True, "error": "Siril stack.ssf exited 1."}}}
    results = {node: "ok" for node in graph}
    members.store_unfinished_members(sky, "Siril + OSS Mosaic (no per-panel GraXpert)", "sky", graph, results)
    assert store[("unfinished", "sky", "sky-H", "Siril + OSS Mosaic (no per-panel GraXpert)")] == {}, "a clean run clears the record"


def test_the_runtime_fires_concluded_fn_once_with_the_subgraphs_results(monkeypatch):
    monkeypatch.setattr("dependency_graph.dependency_graph._apply_preflight", lambda g, is_subgraph=False: g)
    fired = []
    first, last = _node("first"), _node("last")
    child_graph = Graph({last: [first]}, concluded_fn=lambda g, results: fired.append((set(g), dict(results))))
    parent_node = _node("parent")
    rt = GraphRuntime(Graph({parent_node: []}))
    rt.start(parent_node)
    rt.node_completed(parent_node, child_graph)
    child = rt._children[parent_node]
    child.node_completed(first, "one")
    assert fired == [], "not before the subgraph concludes"
    child.node_failed(last, RuntimeError("boom"))
    rt._propagate_completed_children()
    assert len(fired) == 1
    nodes, results = fired[0]
    assert nodes == {first, last} and results[first] == "one" and isinstance(results[last], RuntimeError)
    rt._propagate_completed_children()
    assert len(fired) == 1, "fired once"
