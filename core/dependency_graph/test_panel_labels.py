"""A panel's step in a carted mosaic's graph says which panel it is."""
from types import SimpleNamespace

from dependency_graph.visual_graph import _panel_numbers


def run_pipeline():
    """Stands in for the node that runs a cart entry's pipeline."""


def test_a_runtime_under_a_carted_mosaic_knows_the_mosaics_panel_numbers():
    def entry_of(entity):
        maker = SimpleNamespace(task=SimpleNamespace(_function=run_pipeline), args=(entity, None, "P", "mosaic"))
        return SimpleNamespace(parent=SimpleNamespace(parent=None), parent_node=maker)

    mosaic = entry_of(SimpleNamespace(panel_numbers=lambda: {"t1": 1, "t2": 2}))
    inside = SimpleNamespace(parent=mosaic, parent_node=SimpleNamespace(task=SimpleNamespace(_function=len), args=()))
    assert _panel_numbers(mosaic) == _panel_numbers(inside) == {"t1": 1, "t2": 2}
    assert _panel_numbers(entry_of(SimpleNamespace())) == {}       # a target in the cart has no panels
    assert _panel_numbers(SimpleNamespace(parent=None)) == {}      # the pass's own runtime
    assert _panel_numbers(SimpleNamespace()) == {}                 # a unit drawn from its trace
