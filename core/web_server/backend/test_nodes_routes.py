"""The nodes blueprint through a bare Flask app: refusal reports in and out,
and the drawer's badges summarised from the pieces. Ray and the folder probe
are stubbed."""
import time

import pytest
from flask import Flask

import web_server.backend.nodes as nodes


class _Context(dict):
    def get(self, key, default=None):
        return super().get(key, default)


@pytest.fixture
def client(monkeypatch):
    ctx = _Context()
    monkeypatch.setattr(nodes, "context", ctx)
    monkeypatch.setattr(nodes, "_settings", lambda: {"input_dirs": ["/Volumes/Raw"], "output_dir": "/Volumes/Out",
                                                     "shared_dirs": []})
    app = Flask(__name__)
    app.register_blueprint(nodes.nodes_bp)
    return app.test_client(), ctx


def test_a_report_is_kept_by_host_and_shown_until_that_host_is_a_live_node(client):
    c, ctx = client
    assert c.post("/api/nodes/report", json={"reason": "folders"}).status_code == 400   # nameless
    r = c.post("/api/nodes/report", json={"host": "mbp", "reason": "folders", "problems": ["/Volumes/Raw: Not found"]})
    assert r.status_code == 200 and r.get_json() == {"kept": "mbp"}
    assert [r["host"] for r in nodes.fresh_reports(set())] == ["mbp"]
    assert nodes.fresh_reports({"mbp"}) == []                                  # joined: dropped
    ctx["node_reports"]["mbp"]["received"] -= nodes.REPORT_MAX_AGE_S + 1
    assert nodes.fresh_reports(set()) == []                                    # stale: dropped


def test_the_cluster_folders_route_merges_probes_and_reports(client, monkeypatch):
    c, ctx = client
    probe = [{"ip": "10.0.0.53", "head": True, "node": {"host": "studio", "summary": "Mac Studio"},
              "input_dirs": [{"path": "/Volumes/Raw", "ok": True, "problem": "", "free_gb": 100.0}],
              "output_dir": {"path": "/Volumes/Out", "ok": True, "problem": "", "free_gb": 100.0}, "shared_dirs": []}]
    monkeypatch.setattr(nodes, "_probe_folders", lambda settings: probe)
    c.post("/api/nodes/report", json={"host": "mbp", "reason": "folders", "problems": ["/Volumes/Raw: Not found"]})
    d = c.get("/api/folders/cluster").get_json()
    assert d["folders"]["output_dir"] == "/Volumes/Out"
    assert d["nodes"] == probe
    assert [r["host"] for r in d["reports"]] == ["mbp"]


SETTINGS = {"input_dirs": ["/Volumes/Raw"], "output_dir": "/Volumes/Out", "shared_dirs": []}
NAMES = {"siril": "Siril", "pixinsight": "PixInsight", "solve-field": "astrometry.net"}


def _node(host, **folders):
    base = {"ip": "1.2.3.4", "head": False, "node": {"host": host, "summary": ""},
            "input_dirs": [{"path": "/Volumes/Raw", "ok": True, "problem": "", "free_gb": 1.0}],
            "output_dir": {"path": "/Volumes/Out", "ok": True, "problem": "", "free_gb": 1.0}, "shared_dirs": []}
    return {**base, **folders}


def test_nothing_chosen_yet_is_the_one_blocker_a_fresh_install_has():
    s = nodes.summarize({"input_dirs": [], "output_dir": None, "shared_dirs": []}, [], [], [], None, NAMES)
    assert s["folders"]["level"] == "blocker"
    assert s["folders"]["items"] == ["Choose a raw data folder and an output folder: nothing is scanned until both are set"]
    assert s["tools"] == {"level": "ok", "items": []}


def test_a_folder_a_node_cannot_see_blocks_and_names_the_node():
    bad = _node("mbp", input_dirs=[{"path": "/Volumes/Raw", "ok": False, "free_gb": None,
                                    "problem": "Not found at this path on this machine"}])
    s = nodes.summarize(SETTINGS, [_node("studio"), bad], [], [], None, NAMES)
    assert s["folders"] == {"level": "blocker", "items": ["/Volumes/Raw on mbp: Not found at this path on this machine"]}


def test_a_refused_worker_shows_under_folders_with_its_reason():
    report = {"host": "mbp", "reason": "folders", "problems": ["/Volumes/Raw: Not found at this path on this machine"],
              "tools": {"siril": {"ok": False, "detail": "FileNotFoundError: no siril", "path": None}}}
    s = nodes.summarize(SETTINGS, [_node("studio")], [report], [], None, NAMES)
    assert s["folders"]["items"] == ["mbp has not joined the cluster. /Volumes/Raw: Not found at this path on this machine"]
    assert s["tools"] == {"level": "blocker", "items": ["Siril on mbp: FileNotFoundError: no siril"]}


def test_required_tools_block_and_optional_tools_only_warn():
    tools = [{"ip": "1.2.3.4", "head": True, "node": {"host": "studio", "summary": ""},
              "tools": {"siril": {"ok": True, "detail": "1.4", "path": "/x"},
                        "pixinsight": {"ok": False, "detail": "RuntimeError: no PixInsight.app in /Applications/PixInsight\nmore", "path": None}}}]
    s = nodes.summarize(SETTINGS, [_node("studio")], [], tools, {"complete": True, "folders": {}}, NAMES)
    assert s["tools"]["level"] == "warning"
    # One Mac: the sentence names the tool, not the machine.
    assert s["tools"]["items"] == ["PixInsight is not working (only its pipelines need it): "
                                   "RuntimeError: no PixInsight.app in /Applications/PixInsight"]
    tools[0]["tools"]["siril"] = {"ok": False, "detail": "exited 1", "path": "/x"}
    s = nodes.summarize(SETTINGS, [_node("studio")], [], tools, None, NAMES)
    assert s["tools"]["level"] == "blocker" and s["tools"]["items"][0] == "Siril: exited 1"


def test_a_single_mac_is_not_told_which_machine_a_folder_is_missing_on():
    bad = _node("studio", input_dirs=[{"path": "/Volumes/Raw", "ok": False, "free_gb": None,
                                       "problem": "Not found at this path on this machine"}])
    s = nodes.summarize(SETTINGS, [bad], [], [], None, NAMES)
    assert s["folders"]["items"] == ["/Volumes/Raw: Not found at this path on this machine"]


def test_tools_not_yet_checked_are_unknown_not_wrong_and_arriving_reference_data_warns():
    s = nodes.summarize(SETTINGS, [_node("studio")], [], None, None, NAMES)
    assert s["tools"]["level"] == "unknown"
    refdata = {"complete": False, "folders": {"gaia_xp": {"missing_bytes": 2.1e9}, "astrometry-index": {"missing_bytes": 0}}}
    s = nodes.summarize(SETTINGS, [_node("studio")], [], [], refdata, NAMES)
    assert s["tools"] == {"level": "warning", "items": ["Reference data still arriving: 2.1 GB to come before frames can be solved"]}


def test_a_node_that_did_not_answer_warns_rather_than_blocks():
    quiet = {"ip": "1.2.3.5", "head": False, "node": {"host": "mbp", "summary": ""}, "error": "GetTimeoutError: ..."}
    s = nodes.summarize(SETTINGS, [_node("studio"), quiet], [], [quiet], None, NAMES)
    assert s["folders"]["level"] == "warning" and "mbp did not answer the folder check" in s["folders"]["items"][0]
    assert s["tools"]["level"] == "warning" and "mbp did not answer the tools check" in s["tools"]["items"][0]


def test_readiness_route_uses_the_last_tools_check_and_refreshes_a_stale_one(client, monkeypatch):
    c, ctx = client
    monkeypatch.setattr(nodes, "_probe_folders", lambda settings: [_node("studio")])
    refreshed = []
    monkeypatch.setattr(nodes, "_refresh_tools_in_background", lambda: refreshed.append(1))
    import refdata.fetch
    monkeypatch.setattr(refdata.fetch, "status", lambda: {"complete": True, "folders": {}})
    d = c.get("/api/readiness").get_json()
    assert d["tools"]["level"] == "unknown" and refreshed == [1]       # nothing cached yet: a check starts
    nodes.store_tools_check([{"ip": "1.2.3.4", "head": True, "node": {"host": "studio"}, "tools": {}}])
    d = c.get("/api/readiness").get_json()
    assert d == {"folders": {"level": "ok", "items": []}, "tools": {"level": "ok", "items": []}}
    assert refreshed == [1]                                              # fresh: no new check
    ctx["tools_check"]["at"] = time.time() - nodes.TOOLS_MAX_AGE_S - 1
    c.get("/api/readiness")
    assert refreshed == [1, 1]                                           # stale: one more


def test_readiness_answers_503_while_the_cache_lock_is_held(client, monkeypatch):
    import diskcache
    c, _ = client
    monkeypatch.setattr(nodes, "_probe_folders", lambda settings: [_node("studio")])
    def busy():
        raise diskcache.Timeout
    monkeypatch.setattr(nodes, "last_tools_check", busy)
    r = c.get("/api/readiness")
    assert r.status_code == 503 and "busy" in r.get_json()["error"]


def test_the_output_volume_s_floor_speaks_through_the_folders_entry():
    """The run loop pauses below the floor (`cache.disk_guard`); the drawer says so, from the head's view."""
    head = _node("studio", head=True, output_dir={"path": "/Volumes/Out", "ok": True, "problem": "", "free_gb": 43.0})
    s = nodes.summarize(SETTINGS, [head], [], [], {"complete": True, "folders": {}}, NAMES)
    assert s["folders"]["level"] == "blocker"
    assert s["folders"]["items"] == ["/Volumes/Out: 43 GB free, below the 100 GB floor: processing is paused until space is freed"]
    roomy = _node("studio", head=True, output_dir={"path": "/Volumes/Out", "ok": True, "problem": "", "free_gb": 900.0})
    assert nodes.summarize(SETTINGS, [roomy], [], [], {"complete": True, "folders": {}}, NAMES)["folders"] == {"level": "ok", "items": []}
