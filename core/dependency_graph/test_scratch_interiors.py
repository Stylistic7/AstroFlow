"""The interior of a scope is written to scratch, and scratch can be emptied
at the start of any run (`file_io.scratch`, `GraphRuntime.writes_to_scratch`).

A scope is a subgraph ending in one image. Its terminal lands in the output
folder; everything before it lands in scratch and is deleted when the scope
concludes. While the terminal is on disk the scope is skipped whole, so what
scratch holds never matters to a finished scope; a scope that is not
finished makes its interior again when scratch was emptied, and picks it up
when it was not."""
from pathlib import Path

import pytest

from context import context
from dependency_graph import run_graph
from dependency_graph.classes import Graph, Node
from dependency_graph.graph_runtime import GraphRuntime, scope_terminals
from dependency_graph._scratch_fixtures import (
    pair_top,
    FAIL_FLAG, build_nested, build_plain, build_scope, executions, exposed_source, top,
)
from file_io.scratch import NAME, in_scratch, scratch_root, wipe


def _files(root, op: str) -> list:
    return sorted((Path(root) / op).glob("*.fits"))


def _counts(out) -> tuple:
    return tuple(executions(out, op) for op in ("_sc_source", "_sc_middle", "_sc_terminal"))


@pytest.fixture
def out(test_context):
    context.output_dir = Path(context.output_dir).resolve()   # macOS: /var -> /private/var
    return Path(context.output_dir)


def _run_failing(out, graph):
    (out / FAIL_FLAG).touch()
    try:
        run_graph(graph)
    except Exception:
        pass
    (out / FAIL_FLAG).unlink()


def test_the_interior_goes_to_scratch_the_terminal_to_the_output_folder(out):
    run_graph(top(build_scope, 1, "a"))
    assert _counts(out) == (1, 1, 1)
    assert len(_files(out, "_sc_terminal")) == 1
    assert not (out / "_sc_source").exists() and not (out / "_sc_middle").exists()
    # ...and once the scope concluded, its working files are gone too.
    assert _files(scratch_root(), "_sc_source") == [] and _files(scratch_root(), "_sc_middle") == []


def test_a_finished_scope_never_runs_again_whatever_scratch_holds(out):
    run_graph(top(build_scope, 2, "a"))
    wipe()
    run_graph(top(build_scope, 2, "a"))
    assert _counts(out) == (1, 1, 1)
    assert not scratch_root().exists()          # nothing was even written


def test_an_unfinished_scope_resumes_from_scratch_when_it_was_kept(out):
    _run_failing(out, top(build_scope, 3, "a"))
    assert _counts(out)[:2] == (1, 1) and _files(out, "_sc_terminal") == []
    assert len(_files(scratch_root(), "_sc_middle")) == 1, "a failed scope keeps its interior"
    run_graph(top(build_scope, 3, "a"))
    assert _counts(out)[:2] == (1, 1), "the interior was a hit on its scratch copy"
    assert len(_files(out, "_sc_terminal")) == 1


def test_an_unfinished_scope_makes_its_interior_again_when_scratch_was_emptied(out):
    _run_failing(out, top(build_scope, 4, "a"))
    wipe()
    run_graph(top(build_scope, 4, "a"))
    assert _counts(out)[:2] == (2, 2)
    assert len(_files(out, "_sc_terminal")) == 1
    assert _files(scratch_root(), "_sc_middle") == []


def test_a_lost_terminal_rebuilds_the_scope_from_nothing(out):
    run_graph(top(build_scope, 5, "a"))
    for f in (out / "_sc_terminal").iterdir():
        f.unlink()
    run_graph(top(build_scope, 5, "a"))
    assert _counts(out) == (2, 2, 2) and len(_files(out, "_sc_terminal")) == 1


def test_a_product_is_never_served_from_a_scratch_copy(out):
    """The same call, interior to a scope and then a product in its own
    right: the copy the scope left in scratch does not stand in for it."""
    _run_failing(out, top(build_scope, 6, "a"))
    assert len(_files(scratch_root(), "_sc_source")) == 1
    run_graph(exposed_source(6))
    assert executions(out, "_sc_source") == 2
    assert len(_files(out, "_sc_source")) == 1
    # ...while the scope, asking again, is content with either.
    run_graph(top(build_scope, 6, "a"))
    assert executions(out, "_sc_source") == 2


def test_a_scope_inside_a_scope_is_interior_terminal_and_all(out):
    run_graph(top(build_nested, 7, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 1
    assert len(_files(out, "_sc_outer")) == 1
    assert not (out / "_sc_terminal").exists(), "the inner terminal is the outer scope's working value"
    assert not any(scratch_root().rglob("*.fits")), "all of it deleted with the outer scope"
    run_graph(top(build_nested, 7, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 1


def test_a_graph_that_ends_in_a_sentinel_is_not_a_scope(out):
    run_graph(top(build_plain, 8, "a"))
    assert all(len(_files(out, op)) == 1 for op in ("_sc_source", "_sc_middle", "_sc_terminal"))
    assert not scratch_root().exists()


def test_scratch_is_the_chosen_folder_apart_from_the_output_folder(out):
    _run_failing(out, top(build_scope, 9, "a"))
    kept = _files(scratch_root(), "_sc_middle")
    assert len(kept) == 1 and in_scratch(kept[0])
    assert scratch_root() == Path(context.scratch_dir) / NAME
    assert out not in kept[0].parents and not in_scratch(out / "_sc_middle" / kept[0].name)


def test_emptying_scratch_leaves_the_rest_of_the_chosen_folder_alone(out):
    theirs = Path(context.scratch_dir) / "something else.txt"
    theirs.write_text("not ours")
    _run_failing(out, top(build_scope, 10, "a"))
    wipe()
    assert not scratch_root().exists() and theirs.read_text() == "not ours"


# ── the classification, without Ray ───────────────────────────────────────

def test_a_scope_may_end_in_several_images(out):
    """What makes an image a terminal is that it leaves the scope: both are
    kept, one of them feeding the other, and only the source is interior."""
    run_graph(pair_top(11, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 2
    assert len(_files(out, "_sc_middle")) == 1 and len(_files(out, "_sc_terminal")) == 1
    assert not (out / "_sc_source").exists() and _files(scratch_root(), "_sc_source") == []
    wipe()
    run_graph(pair_top(11, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_outer") == 2, "both terminals on disk: skipped whole"
    assert not scratch_root().exists()


def test_a_scope_runs_again_when_any_of_its_terminals_is_lost(out):
    run_graph(pair_top(12, "a"))
    for f in (out / "_sc_terminal").iterdir():
        f.unlink()
    run_graph(pair_top(12, "a"))
    # the interior is made again; the terminal still on disk is not
    assert _counts(out) == (2, 1, 2) and len(_files(out, "_sc_terminal")) == 1


def test_a_scope_that_reached_one_terminal_resumes_from_it(out):
    _run_failing(out, pair_top(13, "a"))
    assert _counts(out)[:2] == (1, 1) and _files(out, "_sc_terminal") == []
    assert len(_files(scratch_root(), "_sc_source")) == 1 and len(_files(out, "_sc_middle")) == 1
    run_graph(pair_top(13, "a"))
    assert _counts(out)[:2] == (1, 1) and len(_files(out, "_sc_terminal")) == 1
    assert executions(out, "_sc_outer") == 2


class _Task:
    def __init__(self, name, image=True, cached=True, display=None):
        def fn():
            pass
        fn.__name__ = name
        fn.__module__ = "test_scratch_interiors"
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


def test_what_makes_a_scope():
    a, b, t = _n("a"), _n("b", image=False), _n("t")
    assert scope_terminals({t: [a, b], a: [], b: []}) == (t,)
    # a completion sentinel, a value, two terminals: no single image to end in
    assert scope_terminals({_n("done", image=False, cached=False): [a], a: []}) is None
    assert scope_terminals({_n("value", image=False): [a], a: []}) is None
    assert scope_terminals({t: [], a: []}) is None
    # a plain remote task inside may write anything; a deliverable is a product
    assert scope_terminals({t: [_n("remote", image=False, cached=False)]}) is None
    assert scope_terminals({t: [_n("tap", display="Mosaic")]}) is None


def test_the_images_a_scope_keeps_are_the_ones_its_terminals_carry():
    source, made, t2 = _n("source"), _n("made"), _n("t2")
    note = _n("note", image=False)
    note.task._annotates = True
    graph = Graph({t2: [note, source], note: [made, source], made: [source], source: []})
    graph.terminals = (note, t2)
    assert scope_terminals(graph, graph.terminals) == (note, t2)
    _, child = _child(graph)
    assert child.writes_to_scratch(source)
    assert not any(child.writes_to_scratch(n) for n in (made, note, t2))


def test_who_writes_to_scratch():
    a, t = _n("a"), _n("t")
    root, child = _child(Graph({t: [a]}))
    assert child.writes_to_scratch(a) and not child.writes_to_scratch(t)
    assert not root.writes_to_scratch(next(iter(root.graph)))
    # not a scope: everything is a product
    done = _n("done", image=False, cached=False)
    _, plain = _child(Graph({done: [t], t: [a]}))
    assert not plain.writes_to_scratch(a) and not plain.writes_to_scratch(t)
