"""Worker join fencing in the state machine: `_join_head` and the
`_update_astroflow_services` version-change teardown. Ray/HTTP/the folder
probe are all stubbed, so this exercises the decision logic only.

The contract under test (2026-08-25, replacing pull-deploy sync): code moves
via git; a worker JOINS only when its own checkout computes the same version
the head advertises AND sees the head's folders at the same paths, REFUSES
loudly otherwise, telling the head why, and LEAVES when the head's
advertised version moves. There is no "join anyway" path and no code pull.
"""
from dataclasses import dataclass

import pytest


@pytest.fixture(autouse=True)
def _no_reference_data_fetch(monkeypatch):
    """A joining worker brings the reference data first; these tests join
    without a network."""
    import refdata.fetch
    monkeypatch.setattr(refdata.fetch, "ensure", lambda log=print: None)

import node_settings
import state.state_machine as sm
import state.worker_sync as ws


@dataclass
class _NS:
    ray_head_node_enabled: bool = False  # default: a worker
    uncommitted: bool = False


SHA = "a" * 40
SHA2 = "b" * 40
WT = "wt:" + "c" * 40


@pytest.fixture(autouse=True)
def worker_settings(monkeypatch):
    monkeypatch.setattr(sm, "get_network_settings", lambda: _NS())


@pytest.fixture(autouse=True)
def published(monkeypatch):
    """What the worker tells its own Dock menu (`state.worker_status`)."""
    calls = []
    monkeypatch.setattr(sm, "publish_worker_status",
                        lambda status, head=None, problems=(): calls.append((status, head, list(problems))))
    return calls


@pytest.fixture(autouse=True)
def stub_node_settings(monkeypatch):
    """The head's settings as a joining worker reads them, and the copy it
    keeps — never this Mac's real settings file."""
    written = []
    monkeypatch.setattr(ws, "head_node_settings", lambda ip: {"astrometry_index_dir": "/Volumes/X/index"})
    monkeypatch.setattr(node_settings, "write", written.append)
    return written


FOLDERS = {"input_dirs": ["/Volumes/Raw"], "scratch_dir": "/Volumes/Scratch", "output_dir": "/Volumes/Out", "shared_dirs": []}
_FINE = {"input_dirs": [{"path": "/Volumes/Raw", "ok": True, "problem": "", "free_gb": 1.0}],
         "scratch_dir": {"path": "/Volumes/Scratch", "ok": True, "problem": "", "free_gb": 1.0},
         "output_dir": {"path": "/Volumes/Out", "ok": True, "problem": "", "free_gb": 1.0}, "shared_dirs": []}


@pytest.fixture(autouse=True)
def stub_folders(monkeypatch):
    """The head's folders as the worker reads them, seen fine on this machine
    unless a test says otherwise (`seen[...]`); and the reports the worker
    sends the head."""
    seen = {"result": _FINE}
    reports = []
    monkeypatch.setattr(ws, "head_folders", lambda ip: FOLDERS)
    monkeypatch.setattr(sm, "folders_here", lambda folders: seen["result"])
    monkeypatch.setattr(ws, "refusal_report", lambda reason, problems, folders=None: {
        "host": "mbp", "reason": reason, "problems": problems, "folders": folders})
    monkeypatch.setattr(ws, "report_to_head", lambda ip, report: reports.append((ip, report)))
    seen["reports"] = reports
    return seen


def _join():
    # The join_head action carries only head_ip; the version is read from the
    # head's HTTP endpoint inside _join_head, never from a zeroconf TXT that a
    # killed prior head can leave behind as a ghost.
    return {"head_ip": "10.0.0.53"}


def _stub_versions(monkeypatch, head, local):
    monkeypatch.setattr(ws, "head_current_version", lambda ip: head)
    monkeypatch.setattr(sm, "local_code_version", lambda repo, hv: local)


def test_join_head_waits_on_non_deployable_version(monkeypatch, stub_folders):
    _stub_versions(monkeypatch, head="", local=SHA)
    state, actions = sm._join_head({}, _join())
    assert actions == []                               # waits, doesn't join
    assert stub_folders["reports"] == []               # and has nothing to report


def test_join_head_refuses_on_version_mismatch(monkeypatch, stub_folders, capsys, published):
    """THE fence: a worker whose checkout computes a different version does
    not join — no sync, no fallback — and says why, loudly, with the remedy,
    to its log and to the head."""
    _stub_versions(monkeypatch, head=SHA, local=SHA2)
    state, actions = sm._join_head({}, _join())
    assert actions == []
    out = capsys.readouterr().out
    assert "REFUSING" in out and "git pull" in out
    assert SHA in out and SHA2 in out                  # both versions named
    assert "joined_version" not in state
    [(ip, report)] = stub_folders["reports"]
    assert ip == "10.0.0.53" and report["reason"] == "version"
    assert SHA2[:12] in report["problems"][0] and SHA[:12] in report["problems"][0]
    assert published == [("refused", {"host": None, "ip": "10.0.0.53"}, report["problems"])]


def test_join_head_refuses_a_dirty_worker(monkeypatch, capsys):
    """`local_code_version` reports `<sha>-dirty` for an edited tree; equality
    with the head's clean SHA then fails, so edited code can never run under
    a committed banner."""
    _stub_versions(monkeypatch, head=SHA, local=f"{SHA}-dirty")
    state, actions = sm._join_head({}, _join())
    assert actions == []
    assert "REFUSING" in capsys.readouterr().out


def test_join_head_joins_on_version_match(monkeypatch, stub_folders):
    _stub_versions(monkeypatch, head=SHA, local=SHA)
    state, actions = sm._join_head({}, _join())
    assert [a["type"] for a in actions] == ["start_ray_subordinate_node"]
    assert state["joined_version"] == SHA
    assert stub_folders["reports"] == []


def test_join_head_refuses_when_a_folder_is_not_seen_here(monkeypatch, stub_folders, capsys, published):
    """The second fence: the head's folders must read (and the output folder
    write) at the same paths on this machine, or every task handed to this
    worker would fail. The refusal names the folder and goes to the head."""
    _stub_versions(monkeypatch, head=SHA, local=SHA)
    stub_folders["result"] = {**_FINE, "input_dirs": [
        {"path": "/Volumes/Raw", "ok": False, "free_gb": None,
         "problem": "Empty: if a disk or share should be here, it is not mounted"}]}
    state, actions = sm._join_head({}, _join())
    assert actions == []
    assert "joined_version" not in state
    out = capsys.readouterr().out
    assert "REFUSING" in out and "/Volumes/Raw" in out and "not mounted" in out
    [(ip, report)] = stub_folders["reports"]
    assert report["reason"] == "folders"
    assert report["problems"] == ["/Volumes/Raw: Empty: if a disk or share should be here, it is not mounted"]
    assert report["folders"] == stub_folders["result"]
    assert published == [("refused", {"host": None, "ip": "10.0.0.53"}, report["problems"])]


def test_join_head_retries_when_the_heads_folders_cannot_be_read(monkeypatch, stub_folders, capsys):
    _stub_versions(monkeypatch, head=SHA, local=SHA)
    def boom(ip):
        raise OSError("timed out")
    monkeypatch.setattr(ws, "head_folders", boom)
    state, actions = sm._join_head({}, _join())
    assert actions == []
    assert "retry" in capsys.readouterr().out.lower()
    assert stub_folders["reports"] == []


def test_a_joining_worker_keeps_the_heads_settings(monkeypatch, stub_node_settings):
    _stub_versions(monkeypatch, head=SHA, local=SHA)
    sm._join_head({}, _join())
    assert stub_node_settings == [{"astrometry_index_dir": "/Volumes/X/index"}]


def test_join_head_matches_working_tree_versions(monkeypatch):
    """Uncommitted head (`wt:`): a byte-identical worker tree matches."""
    _stub_versions(monkeypatch, head=WT, local=WT)
    state, actions = sm._join_head({}, _join())
    assert [a["type"] for a in actions] == ["start_ray_subordinate_node"]


def test_join_head_retries_when_head_http_unreachable(monkeypatch, capsys):
    """No "join anyway": the old sync joined on a stale SHA whenever the
    head's HTTP was slow — exactly when the head had just restarted, i.e.
    exactly when a deploy had just happened. Unreachable now means retry."""
    def boom(ip):
        raise OSError("timed out")
    monkeypatch.setattr(ws, "head_current_version", boom)
    monkeypatch.setattr(sm, "local_code_version",
                        lambda repo, hv: pytest.fail("must not compute local version without the head's"))
    state, actions = sm._join_head({}, _join())
    assert actions == []
    assert "retry" in capsys.readouterr().out.lower()


def test_joined_worker_leaves_when_head_version_moves(monkeypatch, capsys, published):
    """The zeroconf-advertised version moving while joined tears the worker
    down (a wrong-code worker poisons every subtree scheduled onto it); the
    join path's fence then decides whether it may come back."""
    monkeypatch.setattr(sm, "stop_ray_node", lambda: None)
    state = {"ray_process": object(), "connected_head_ip": "10.0.0.53",
             "joined_version": SHA}
    head = {"ip": "10.0.0.53", "host": "MacStudio", "cluster_version": SHA2}
    new_state, actions = sm._route_head_update(state, head)
    assert "ray_process" not in new_state
    assert "joined_version" not in new_state
    assert "leaving" in capsys.readouterr().out.lower()
    # Torn down, then straight into the join path: left, found.
    assert published == [("left", {"host": "MacStudio", "ip": "10.0.0.53"}, []),
                         ("found", {"host": "MacStudio", "ip": "10.0.0.53"}, [])]
    assert [a["type"] for a in actions] == ["join_head"] and actions[0]["head_host"] == "MacStudio"


def test_a_worker_tells_its_menu_once_per_change_not_per_tick(published):
    head = {"ip": "10.0.0.53", "host": "MacStudio", "cluster_version": SHA}
    state = {}
    for _ in range(3):
        state, actions = sm._route_head_update(state, head)
        assert [a["type"] for a in actions] == ["join_head"]
    assert published == [("found", {"host": "MacStudio", "ip": "10.0.0.53"}, [])]


def test_joined_worker_stays_when_version_unchanged(monkeypatch):
    monkeypatch.setattr(sm, "stop_ray_node",
                        lambda: pytest.fail("must not tear down a current worker"))
    state = {"ray_process": object(), "connected_head_ip": "10.0.0.53",
             "joined_version": SHA}
    head = {"ip": "10.0.0.53", "cluster_version": SHA}
    new_state, actions = sm._route_head_update(state, head)
    assert "ray_process" in new_state
    assert actions == []


# ---- the head's start gate --------------------------------------------------

@pytest.fixture
def head_publish(monkeypatch, tmp_path):
    monkeypatch.setattr(sm, "get_base_path", lambda: str(tmp_path))
    monkeypatch.setattr(sm, "set_ray_working_dir", lambda p: None)
    monkeypatch.setattr(sm, "head_cluster_version", lambda repo, unc: SHA)
    monkeypatch.setattr(sm, "_cluster_version", "")
    monkeypatch.delenv("ASTROFLOW_UNCOMMITTED", raising=False)


def test_head_refuses_to_start_unclean(monkeypatch, head_publish, capsys):
    monkeypatch.setattr(sm, "require_clean_and_pushed",
                        lambda repo: (False, "the working tree has uncommitted changes"))
    with pytest.raises(SystemExit):
        sm._publish_cluster_version()
    out = capsys.readouterr().out
    assert "REFUSING to start the head" in out and "git push" in out


def test_head_starts_and_advertises_when_clean_and_pushed(monkeypatch, head_publish):
    monkeypatch.setattr(sm, "require_clean_and_pushed", lambda repo: (True, ""))
    assert sm._publish_cluster_version() == SHA


def test_uncommitted_env_skips_the_gate(monkeypatch, head_publish):
    """The explicit, per-launch solo-dev override — never persisted, so it
    can't silently stick the way the old settings flag did."""
    monkeypatch.setenv("ASTROFLOW_UNCOMMITTED", "1")
    monkeypatch.setattr(sm, "require_clean_and_pushed",
                        lambda repo: pytest.fail("gate must be skipped"))
    assert sm._publish_cluster_version() == SHA
