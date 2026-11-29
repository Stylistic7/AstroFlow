"""PixInsight and Siril functions called on a master in a pipeline file
gather into one session node each, recorded when a result is needed."""
import pytest

import siril
from decisions.settings import DevelopmentSettings, ProcessingConfig
from dependency_graph.classes import Node
from dependency_graph.deferred import Deferred, current_config, resolve
from dependency_graph.tracing import trace
from metadata.solve_nodes import inherit_plate_solution, plate_solve_image
from pix.processes import CurvesTransformation, SCNR
from pix.tasks.blurxterminator import BlurXTerminator
from testing.shared_masters import solved_master_metadata

CONFIG = ProcessingConfig(development_settings=DevelopmentSettings(mock_pixinsight=True))
KNOWN = frozenset({"subsky", "rmgreen", "autostretch"})


@pytest.fixture(autouse=True)
def _siril_without_a_binary(monkeypatch):
    monkeypatch.setattr("siril_session.commands", lambda: KNOWN)


def _traced(recipe):
    """Trace `recipe(master)` with the config in scope; the graph and what the recipe returned."""
    out = {}

    def build(meta):
        token = current_config.set(CONFIG)
        try:
            out["result"] = resolve(recipe(plate_solve_image(meta)))    # the master: a node's handle
        finally:
            current_config.reset(token)
        return out["result"]                                             # a None result means no graph

    graph = trace(build, solved_master_metadata(__import__("pathlib").Path("/tmp/m.fits")))
    return graph, out["result"]


def _ops(graph):
    return [n.task._function.__name__ for n in graph]


def test_consecutive_pixinsight_calls_become_one_session_node():
    def recipe(master):
        master = SCNR(master, amount=0.8)
        master = CurvesTransformation(master)
        return BlurXTerminator(master, sharpen_stars=0.3)
    graph, result = _traced(recipe)
    assert isinstance(result, Node) and _ops(graph).count("pixinsight_session") == 1
    session = next(n for n in graph if n.task._function.__name__ == "pixinsight_session")
    steps = session.args[-1]
    assert [(s[0], s[1], s[3]) for s in steps] == [("pix.processes", "SCNR", "on"), ("pix.processes", "CurvesTransformation", "on"),
                                                   ("pix.tasks.blurxterminator", "BlurXTerminator", "on")]
    assert steps[0][2] == (("amount", 0.8),) and steps[2][2] == (("sharpen_stars", 0.3),)


def test_a_siril_call_after_pixinsight_starts_a_second_session_in_order():
    def recipe(master):
        master = SCNR(master, amount=0.8)
        master = siril.subsky(master, "-rbf", samples=20)
        return siril.rmgreen(master)
    graph, result = _traced(recipe)
    ops = _ops(graph)
    assert ops.count("pixinsight_session") == 1 and ops.count("siril_session") == 1
    siril_node = next(n for n in graph if n.task._function.__name__ == "siril_session")
    assert siril_node.args[-1] == ("subsky -rbf -samples=20", "rmgreen")
    assert any(d.task._function.__name__ == "pixinsight_session" for d in graph[siril_node])   # Siril waits for PixInsight


def test_handing_a_deferred_image_to_a_node_records_the_session_first():
    def recipe(master):
        processed = CurvesTransformation(SCNR(master, amount=0.5))
        return inherit_plate_solution(processed, master)
    graph, result = _traced(recipe)
    assert result.task._function.__name__ == "inherit_plate_solution"
    assert any(d.task._function.__name__ == "pixinsight_session" for d in graph[result])
    assert _ops(graph).count("pixinsight_session") == 1


def test_branching_makes_two_sessions_and_repeated_use_makes_one():
    def recipe(master):
        a = SCNR(master, amount=0.5)
        b = CurvesTransformation(a)
        c = CurvesTransformation(b)
        return (inherit_plate_solution(b, master), inherit_plate_solution(c, master), c.content_hash)
    graph, (x, y, h) = _traced(recipe)
    assert _ops(graph).count("pixinsight_session") == 2 and isinstance(h, str)


def test_outside_a_recipe_the_functions_say_where_they_belong():
    master = solved_master_metadata(__import__("pathlib").Path("/tmp/m.fits"))
    deferred = SCNR(master, amount=0.5)
    assert isinstance(deferred, Deferred)
    with pytest.raises(RuntimeError, match="inside a pipeline's recipe"):
        deferred.node()


def test_siril_functions_are_the_installed_commands_and_refuse_the_rest():
    assert "subsky" in dir(siril) and "load" not in dir(siril)
    with pytest.raises(AttributeError, match="no command 'rmgren'; close: rmgreen"):
        siril.rmgren
    with pytest.raises(AttributeError, match="the session loads, saves"):
        siril.load
    assert siril.line("subsky", ("-rbf",), {"samples": 20, "dither": True, "tolerance": None}) == "subsky -rbf -samples=20 -dither"
