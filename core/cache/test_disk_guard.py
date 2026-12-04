"""`cache.disk_guard`: the output volume's free-space floor."""
from cache import disk_guard


def test_the_guard_pauses_below_the_floor_and_resumes_above_it(monkeypatch, capsys):
    free = [50.0]
    monkeypatch.setattr(disk_guard, "free_gb", lambda path: free[0])
    monkeypatch.setattr(disk_guard, "POLL_S", 0.0)             # measure on every ask
    g = disk_guard.Guard("/out", floor_gb=100.0)
    assert g.paused() is True
    free[0] = 150.0
    assert g.paused() is False
    out = capsys.readouterr().out
    assert "dispatch paused, 50.0 GB free on /out (floor 100 GB)" in out and "dispatch resumed" in out


def test_a_floor_of_zero_never_pauses(monkeypatch):
    monkeypatch.setattr(disk_guard, "free_gb", lambda path: 0.001)
    monkeypatch.setattr(disk_guard, "POLL_S", 0.0)
    assert disk_guard.Guard("/out", floor_gb=0.0).paused() is False


def test_an_unreadable_volume_does_not_pause(monkeypatch):
    monkeypatch.setattr(disk_guard, "free_gb", lambda path: None)
    monkeypatch.setattr(disk_guard, "POLL_S", 0.0)
    assert disk_guard.Guard("/gone", floor_gb=100.0).paused() is False


def test_the_measurement_is_cached_between_polls(monkeypatch):
    calls = []
    monkeypatch.setattr(disk_guard, "free_gb", lambda path: calls.append(1) or 500.0)
    monkeypatch.setattr(disk_guard, "POLL_S", 3600.0)
    g = disk_guard.Guard("/out", floor_gb=100.0)
    g.paused(); g.paused(); g.paused()
    assert len(calls) == 1


def test_readiness_sentences():
    assert disk_guard.readiness(43.0, floor_gb=100.0) == (
        "blocker", "43 GB free, below the 100 GB floor: processing is paused until space is freed")
    assert disk_guard.readiness(150.0, floor_gb=100.0) == ("warning", "150 GB free: processing pauses below 100 GB")
    assert disk_guard.readiness(500.0, floor_gb=100.0) is None
    assert disk_guard.readiness(None, floor_gb=100.0) is None
    assert disk_guard.readiness(1.0, floor_gb=0.0) is None
