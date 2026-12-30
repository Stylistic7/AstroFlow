"""The preview-before-main barrier (2026-08-31).

The run_entire_graph action must run the preview graph TO COMPLETION
before the main graph dispatches anything — and skip the main phase
entirely when phase 1 was drained (the enqueued restart redoes both).
The actor's _run_graph is monkeypatched; these are sequencing tests."""


def _cls():
    """The undecorated StateActor class (it is a @ray.remote actor)."""
    import state.actor as sa
    meta = getattr(sa.StateActor, "__ray_metadata__", None)
    return meta.modified_class if meta is not None else sa.StateActor


class _FakeEvent:
    def __init__(self, set_after_first=False):
        self._set = False
        self.set_after_first = set_after_first
    def is_set(self):
        return self._set
    def clear(self):
        self._set = False


def test_preview_phase_runs_first(monkeypatch):
    import compute_graph as cg
    order = []
    monkeypatch.setattr(cg, "build_preview_compute_graph",
                        lambda: "PREVIEW-GRAPH")
    monkeypatch.setattr(cg, "build_compute_graph", lambda identified=False: "MAIN-GRAPH")

    actor = object.__new__(_cls())
    actor._drain_event = _FakeEvent()

    def fake_run(graph, completeness=True):
        order.append((graph, completeness))
        return []
    actor._run_graph = fake_run

    _dispatch(actor)
    assert order == [("PREVIEW-GRAPH", False), ("MAIN-GRAPH", True)]


def test_what_the_preview_phase_found_is_announced_before_the_main_graph_starts(monkeypatch):
    import compute_graph as cg
    order = []
    monkeypatch.setattr(cg, "build_preview_compute_graph", lambda: "PREVIEW-GRAPH")
    monkeypatch.setattr(cg, "build_compute_graph", lambda identified=False: "MAIN-GRAPH")
    monkeypatch.setattr("web_server.backend.announcer.announce", lambda message: order.append(message))

    actor = object.__new__(_cls())
    actor._drain_event = _FakeEvent()

    def fake_run(graph, completeness=True):
        order.append(graph)
        return [{"type": "announce", "message": "reload_data"}]
    actor._run_graph = fake_run

    _dispatch(actor)
    assert order == ["PREVIEW-GRAPH", "reload_data", "MAIN-GRAPH", "reload_data"]


def _dispatch(actor):
    _cls()._handle(actor, {"type": "run_entire_graph"})


def test_drained_preview_skips_main(monkeypatch):
    import compute_graph as cg
    order = []
    monkeypatch.setattr(cg, "build_preview_compute_graph",
                        lambda: "PREVIEW-GRAPH")
    monkeypatch.setattr(cg, "build_compute_graph", lambda identified=False: "MAIN-GRAPH")

    actor = object.__new__(_cls())
    actor._drain_event = _FakeEvent()

    def fake_run(graph, completeness=True):
        order.append(graph)
        actor._drain_event._set = True   # drain arrived mid-phase-1
        return []
    actor._run_graph = fake_run

    _dispatch(actor)
    assert order == ["PREVIEW-GRAPH"]  # main never ran


def test_no_preview_graph_runs_main_directly(monkeypatch):
    import compute_graph as cg
    order = []
    monkeypatch.setattr(cg, "build_preview_compute_graph", lambda: None)
    monkeypatch.setattr(cg, "build_compute_graph", lambda identified=False: "MAIN-GRAPH")

    actor = object.__new__(_cls())
    actor._drain_event = _FakeEvent()

    def fake_run(graph, completeness=True):
        order.append((graph, completeness))
        return []
    actor._run_graph = fake_run

    _dispatch(actor)
    assert order == [("MAIN-GRAPH", True)]


def test_the_main_graph_starts_from_what_the_preview_phase_identified(monkeypatch):
    """Phase 1 notes that it identified everything (`compute_graph.regrouped`),
    and phase 2 is then built without the reading and regrouping. A phase 1
    that did not get that far leaves phase 2 the whole pass, as before."""
    import compute_graph as cg
    from context import context
    built = []
    monkeypatch.setattr(cg, "build_preview_compute_graph", lambda: "PREVIEW-GRAPH")
    monkeypatch.setattr(cg, "build_compute_graph", lambda identified=False: built.append(identified) or "MAIN-GRAPH")

    actor = object.__new__(_cls())
    actor._drain_event = _FakeEvent()
    got_as_far = [True, False]

    def fake_run(graph, completeness=True):
        if graph == "PREVIEW-GRAPH":
            context.regrouped = got_as_far.pop(0)
        return []
    actor._run_graph = fake_run

    _dispatch(actor)
    _dispatch(actor)
    assert built == [True, False]
