"""The graph page of a single-filter view shows that filter's steps
whatever the frames call the filter."""
from web_server.backend.compute_graphs import _slice_workflow_graph_by_filter


def test_a_filters_slice_is_found_by_band_whatever_the_frames_call_the_filter():
    snapshot = {
        "state": {
            "h": {"filters": ["Ha"], "state": "SUCCEEDED"},
            "o": {"filters": ["OIII"], "state": "SUCCEEDED"},
            "colour": {"filters": ["RGB"], "state": "SUCCEEDED"},
            "shared": {"state": "SUCCEEDED"},
        },
        "skeleton": [{"id": "h", "next": [{"id": "shared"}]}, {"id": "o", "next": [{"id": "shared"}]}, {"id": "colour"}],
    }
    for asked in ("H", "Ha", "H-Alpha 3nm"):
        sliced = _slice_workflow_graph_by_filter(snapshot, asked)
        assert set(sliced["state"]) == {"h", "shared"}
        assert sliced["skeleton"] == [{"id": "h", "next": [{"id": "shared"}]}]
    assert set(_slice_workflow_graph_by_filter(snapshot, "O")["state"]) == {"o", "shared"}
    assert set(_slice_workflow_graph_by_filter(snapshot, "RGB")["state"]) == {"colour", "shared"}
