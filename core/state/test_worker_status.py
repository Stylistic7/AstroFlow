"""A worker's status file (`state.worker_status`): written atomically where
the launcher looks, and read back as one line for the Dock menu."""
import json

import pytest

import state.worker_status as ws


@pytest.fixture
def support(monkeypatch, tmp_path):
    monkeypatch.setattr(ws, "app_support_dir", lambda: tmp_path / "AstroFlow")
    return tmp_path / "AstroFlow"


def test_publish_writes_the_file_the_launcher_reads(support):
    ws.publish("refused", head={"host": "MacStudio", "ip": "10.0.0.53"}, problems=["/Volumes/Raw: Not found"])
    data = json.loads((support / "worker_status.json").read_text())
    assert data["state"] == "refused" and data["head"]["host"] == "MacStudio"
    assert data["problems"] == ["/Volumes/Raw: Not found"] and data["at"] > 0
    assert ws.read() == data
    assert [p.name for p in support.iterdir()] == ["worker_status.json"]    # no temp file left behind


def test_an_unknown_state_is_a_programming_error(support):
    with pytest.raises(AssertionError):
        ws.publish("confused")


def test_nothing_published_yet_reads_as_none(support):
    assert ws.read() is None


@pytest.mark.parametrize("status, line", [
    (None, "Looking for a head on your network…"),
    ({"state": "searching"}, "Looking for a head on your network…"),
    ({"state": "found", "head": {"host": "MacStudio", "ip": "10.0.0.53"}}, "Found MacStudio, joining…"),
    ({"state": "joined", "head": {"ip": "10.0.0.53"}}, "Joined 10.0.0.53"),
    ({"state": "refused", "head": {"host": "MacStudio"}, "problems": ["/Volumes/Raw: Not found at this path on this machine"]},
     "Not joined: /Volumes/Raw: Not found at this path on this machine"),
    ({"state": "refused"}, "Not joined: could not join"),
    ({"state": "left", "head": {"host": "MacStudio"}}, "Left MacStudio; looking again…"),
])
def test_describe_is_one_line_per_state(status, line):
    assert ws.describe(status) == line
