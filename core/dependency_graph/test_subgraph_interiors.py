"""The interior of a declared subgraph is deleted when the subgraph finishes
(`GraphRuntime.is_interior`, `GraphRuntime._reclaim_working`).

A subgraph ends in its terminals. They are what it leaves behind; every
other image it makes is a working value that nothing outside reads. While
the terminals are on disk the subgraph is skipped whole, so once it has
finished nothing reads its interior again and the interior is deleted. A
subgraph that did not finish keeps what it made: the next run picks up
there, and deletes it on finishing."""
from pathlib import Path

import pytest

from context import context
from dependency_graph import run_graph
from dependency_graph.classes import Graph, Node
from dependency_graph.graph_runtime import GraphRuntime
from dependency_graph._subgraph_fixtures import (
    FAIL_FLAG, FAIL_OUTER_FLAG, build_nested, build_plain, build_scope, carted, executions, exposed_source,
    on_a_product, pair_top, top,
)


def _files(root, op: str) -> list:
    return sorted((Path(root) / op).glob("*.fits*"))


def _counts(out) -> tuple:
    return tuple(executions(out, op) for op in ("_sc_source", "_sc_middle", "_sc_terminal"))


@pytest.fixture
def out(test_context):
    context.output_dir = Path(context.output_dir).resolve()   # macOS: /var -> /private/var
    return Path(context.output_dir)


def _run_failing(out, graph, flag=FAIL_FLAG):
    (out / flag).touch()
    try:
        run_graph(graph)
    except Exception:
        pass
    (out / flag).unlink()


def test_the_interior_is_deleted_when_the_subgraph_finishes_and_the_terminal_stays(out):
    run_graph(top(build_scope, 1, "a"))
    assert _counts(out) == (1, 1, 1)
    assert len(_files(out, "_sc_terminal")) == 2, "the image and its sidecar"
    assert _files(out, "_sc_source") == [] and _files(out, "_sc_middle") == [], "image, sidecar and all"


def test_a_finished_subgraph_never_runs_again(out):
    run_graph(top(build_scope, 2, "a"))
    run_graph(top(build_scope, 2, "a"))
    assert _counts(out) == (1, 1, 1)


def test_an_unfinished_subgraph_keeps_its_interior_and_the_next_run_picks_up_there(out):
    _run_failing(out, top(build_scope, 3, "a"))
    assert _counts(out)[:2] == (1, 1) and _files(out, "_sc_terminal") == []
    assert len(_files(out, "_sc_middle")) == 2, "a failed subgraph keeps its interior"
    run_graph(top(build_scope, 3, "a"))
    assert _counts(out)[:2] == (1, 1), "the interior was a hit"
    assert len(_files(out, "_sc_terminal")) == 2
    assert _files(out, "_sc_source") == [] and _files(out, "_sc_middle") == [], "and is deleted now that it finished"


def test_a_lost_terminal_is_made_again_with_the_interior_it_needs(out):
    run_graph(top(build_scope, 5, "a"))
    for f in (out / "_sc_terminal").iterdir():
        f.unlink()
    run_graph(top(build_scope, 5, "a"))
    assert _counts(out) == (2, 2, 2) and len(_files(out, "_sc_terminal")) == 2
    assert _files(out, "_sc_source") == [] and _files(out, "_sc_middle") == []


def test_a_working_image_that_is_a_product_elsewhere_is_made_again_there_and_then_left_alone(out):
    """The same call, interior to a subgraph and a product in its own right.
    The subgraph deletes it on finishing; the graph that wants it makes it
    again; the subgraph, finished, never runs again to delete it."""
    run_graph(top(build_scope, 6, "a"))
    run_graph(exposed_source(6))
    assert executions(out, "_sc_source") == 2 and len(_files(out, "_sc_source")) == 2
    run_graph(top(build_scope, 6, "a"))
    run_graph(exposed_source(6))
    assert executions(out, "_sc_source") == 2 and len(_files(out, "_sc_source")) == 2


def test_a_subgraph_inside_a_subgraph_is_interior_terminal_and_all(out):
    run_graph(top(build_nested, 7, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 1
    assert len(_files(out, "_sc_outer")) == 2
    assert all(_files(out, op) == [] for op in ("_sc_source", "_sc_middle", "_sc_terminal")), (
        "the inner terminal is the outer subgraph's working value")
    run_graph(top(build_nested, 7, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 1


def test_an_inner_subgraph_left_finished_by_a_failed_run_is_skipped_and_then_deleted(out):
    _run_failing(out, top(build_nested, 15, "a"), FAIL_OUTER_FLAG)
    assert _counts(out) == (1, 1, 1) and _files(out, "_sc_outer") == []
    assert len(_files(out, "_sc_terminal")) == 2, "the inner subgraph finished; the outer one still needs its terminal"
    assert _files(out, "_sc_middle") == []
    run_graph(top(build_nested, 15, "a"))
    assert _counts(out) == (1, 1, 1), "the inner subgraph was skipped whole"
    assert len(_files(out, "_sc_outer")) == 2 and _files(out, "_sc_terminal") == []


def test_nothing_is_deleted_from_a_graph_nobody_declared(out):
    run_graph(top(build_plain, 8, "a"))
    assert all(len(_files(out, op)) == 2 for op in ("_sc_source", "_sc_middle", "_sc_terminal"))


def test_an_image_a_subgraph_was_given_is_not_its_to_delete(out):
    """Its first step only annotates the image, so that step's result is a
    file the subgraph did not make."""
    run_graph(on_a_product(16, "a"))
    assert len(_files(out, "_sc_source")) == 2 and len(_files(out, "_sc_terminal")) == 2
    assert executions(out, "_sc_note") == 1


def test_a_subgraph_may_end_in_several_images(out):
    """What makes an image a terminal is that it leaves the subgraph: both
    are kept, one of them feeding the other, and only the source is interior."""
    run_graph(pair_top(11, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 2
    assert len(_files(out, "_sc_middle")) == 2 and len(_files(out, "_sc_terminal")) == 2
    assert _files(out, "_sc_source") == []
    run_graph(pair_top(11, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 2, "both terminals on disk: skipped whole"


def test_a_subgraph_that_lost_one_terminal_makes_that_one_again(out):
    run_graph(pair_top(12, "a"))
    for f in (out / "_sc_terminal").iterdir():
        f.unlink()
    run_graph(pair_top(12, "a"))
    assert _counts(out) == (2, 1, 2), "the terminal still on disk is not made again; the interior before it is"
    assert _files(out, "_sc_source") == []
    assert len(_files(out, "_sc_middle")) == 2 and len(_files(out, "_sc_terminal")) == 2


def test_a_subgraph_that_reached_one_terminal_resumes_from_it(out):
    _run_failing(out, pair_top(13, "a"))
    assert _counts(out)[:2] == (1, 1) and _files(out, "_sc_terminal") == []
    assert len(_files(out, "_sc_source")) == 2 and len(_files(out, "_sc_middle")) == 2
    run_graph(pair_top(13, "a"))
    assert _counts(out)[:2] == (1, 1) and len(_files(out, "_sc_terminal")) == 2
    assert executions(out, "_sc_outer") == 2
    assert _files(out, "_sc_source") == []


# ── the classification, without Ray ───────────────────────────────────────

class _Task:
    def __init__(self, name, image=True, cached=True, display=None):
        def fn():
            pass
        fn.__name__ = name
        fn.__module__ = "test_subgraph_interiors"
        self._function = fn
        if cached:
            self.cached_value = lambda *a, **k: (False, None)
        if image:
            self.filename_fn = lambda *a, **k: None
        if display:
            self._display = display


def _n(name, **kw):
    return Node(_Task(name, **kw), name=name)


def _child(graph):
    parent = _n("builder", image=False, cached=False)
    rt = GraphRuntime(Graph({parent: []}))
    rt.start(parent)
    rt.node_completed(parent, graph)
    return rt, rt._children[parent]


def test_the_images_a_subgraph_keeps_are_the_ones_its_terminals_carry():
    source, made, t2 = _n("source"), _n("made"), _n("t2")
    note = _n("note", image=False)
    note.task._annotates = True
    graph = Graph({t2: [note, source], note: [made, source], made: [source], source: []})
    graph.terminals = (note, t2)
    _, child = _child(graph)
    assert child.is_interior(source)
    assert not any(child.is_interior(n) for n in (made, note, t2))


def test_what_is_interior():
    a, shown, t = _n("a"), _n("shown", display="Mosaic"), _n("t")
    declared = Graph({t: [a, shown], a: [], shown: []})
    declared.terminals = t
    root, child = _child(declared)
    assert child.is_interior(a) and not child.is_interior(t)
    assert not child.is_interior(shown), "what the user is shown is a product wherever it sits"
    assert not root.is_interior(next(iter(root.graph)))
    # a graph nobody declared: everything is a product
    _, plain = _child(Graph({t: [a], a: []}))
    assert not plain.is_interior(a) and not plain.is_interior(t)


def test_the_plan_traced_with_the_pipeline_says_what_the_units_own_plan_says(out, capfd):
    """A unit's body is traced when its pipeline is (`tracing._unit`), with
    handles where the run has values. Whether its terminals are here already
    is the same question to either plan. Counted per pass while it is
    measured on real libraries (`GraphRuntime.planned_ahead`)."""
    def said() -> str:
        return next(line for line in capfd.readouterr().out.splitlines() if "### planned ahead:" in line)
    run_graph(pair_top(41, "a"))
    assert "agreed on 0 finished and 1 unfinished, said finished of 0 that were not, unfinished of 0 that were, and 0 had none" in said()
    run_graph(pair_top(41, "a"))
    assert "agreed on 1 finished and 0 unfinished, said finished of 0 that were not, unfinished of 0 that were, and 0 had none" in said()
    for part in _files(out, "_sc_middle"):              # the image the first terminal's note is on
        part.unlink()
    run_graph(pair_top(41, "a"))
    assert "agreed on 0 finished and 1 unfinished, said finished of 0 that were not, unfinished of 0 that were, and 0 had none" in said()


def test_a_pipelines_plan_made_twice_of_the_same_is_the_same_plan(out, capfd):
    """Counted per pass while it is measured on real libraries (`graph_runtime._note_plan`)."""
    def said() -> str:
        return next(line for line in capfd.readouterr().out.splitlines() if "### plans:" in line and "made;" in line)
    run_graph(carted(build_plain, 42, "a", object_id="planned"))
    assert "1 made; 0 of what an earlier pass made one of" in said()
    run_graph(carted(build_plain, 42, "a", object_id="planned"))
    assert "1 made; 1 of what an earlier pass made one of, 0 of them different" in said()


@pytest.mark.parametrize("seed, ends_in", [(50, "a step"), (52, "a unit"), (54, "a unit that ends in two images")])
def test_a_plan_is_made_once_every_end_of_it_is(out, seed, ends_in):
    """What lets a cart entry that is finished go unwalked
    (`compute_graph._made_before`): looked for on the plan's own handles,
    before anything of it is launched."""
    from dependency_graph._subgraph_fixtures import _chain, build_pair
    from dependency_graph.graph_runtime import plan_is_made
    from dependency_graph.tracing import trace
    body = {"a step": _chain, "a unit": build_scope, "a unit that ends in two images": build_pair}[ends_in]

    def plan(of=seed) -> Graph:
        return Graph(trace(lambda: body(of, "a")))
    assert not plan_is_made(plan())
    _run_failing(out, plan())
    assert not plan_is_made(plan()), "a step of it failed"
    run_graph(plan())
    assert plan_is_made(plan())
    assert not plan_is_made(plan(seed + 1)), "another object's plan has other ends"
    for part in _files(out, "_sc_terminal"):
        part.unlink()
    assert not plan_is_made(plan()), "an image it ends in is gone"


def test_a_plan_all_of_whose_steps_are_made_is_answered_without_running_it(out, capfd):
    """What a planner asks of its own plan (`dependency_graph.answered`):
    each step looked up as a run would look it up, and nothing launched."""
    from dependency_graph import answered, made_already
    from dependency_graph._subgraph_fixtures import _chain
    from dependency_graph.tracing import trace

    def plan(seed=60) -> Graph:
        return Graph(trace(lambda: _chain(seed, "a")))
    assert made_already(plan()) == (False, None) and isinstance(answered(plan()), Graph)
    ran, _ = run_graph(plan())
    made, result = made_already(plan())
    assert made and result.filename == ran.filename and _counts(out) == (1, 1, 1), "found, and nothing ran again"
    assert answered(plan()).filename == ran.filename
    assert made_already(plan(61)) == (False, None), "another object's plan"
    for part in _files(out, "_sc_source"):
        part.unlink()
    assert made_already(plan()) == (False, None), "a step whose image is gone from disk is not made"
    assert isinstance(answered(plan()), Graph)
