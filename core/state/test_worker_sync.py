"""What a worker reads from the head and tells it (`state.worker_sync`): the
folders over HTTP, a refusal report that names the machine, posted best
effort. No network: urllib is stubbed."""
import json

import state.worker_sync as ws


class _Response:
    def __init__(self, body: bytes):
        self.body = body

    def read(self):
        return self.body

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_head_folders_reads_the_storage_endpoint(monkeypatch):
    seen = []
    folders = {"input_dirs": ["/Volumes/Raw"], "scratch_dir": "/Volumes/Scratch", "output_dir": "/Volumes/Out", "shared_dirs": []}
    monkeypatch.setattr(ws.urllib.request, "urlopen",
                        lambda url, timeout: (seen.append(url), _Response(json.dumps(folders).encode()))[1])
    assert ws.head_folders("10.0.0.53") == folders
    assert seen == ["http://10.0.0.53:8000/api/storage"]


def test_refusal_report_names_the_machine_and_what_it_saw(monkeypatch):
    monkeypatch.setattr(ws, "_tools_for_report", lambda: {"siril": {"ok": False, "detail": "not found", "path": None}})
    import cluster_probe
    monkeypatch.setattr(cluster_probe, "describe_this_node",
                        lambda: {"host": "mbp", "model": "MacBook Pro", "summary": "MacBook Pro · 10 cores"})
    import state.ray_control as rc
    monkeypatch.setattr(rc, "get_ip", lambda: "192.168.50.3")
    seen = {"input_dirs": [{"path": "/Volumes/Raw", "ok": False, "problem": "Not found", "free_gb": None}],
            "scratch_dir": None, "output_dir": None, "shared_dirs": []}
    report = ws.refusal_report("folders", ["/Volumes/Raw: Not found"], folders=seen)
    assert report["host"] == "mbp" and report["ip"] == "192.168.50.3"
    assert report["reason"] == "folders" and report["problems"] == ["/Volumes/Raw: Not found"]
    assert report["folders"] == seen
    assert report["tools"]["siril"]["ok"] is False


def test_report_is_posted_as_json_and_a_deaf_head_is_not_fatal(monkeypatch, capsys):
    posted = []

    def fake_urlopen(request, timeout):
        posted.append((request.full_url, request.get_method(), json.loads(request.data)))
        return _Response(b"{}")
    monkeypatch.setattr(ws.urllib.request, "urlopen", fake_urlopen)
    ws.report_to_head("10.0.0.53", {"host": "mbp", "reason": "folders"})
    assert posted == [("http://10.0.0.53:8000/api/nodes/report", "POST", {"host": "mbp", "reason": "folders"})]

    def deaf(request, timeout):
        raise OSError("connection refused")
    monkeypatch.setattr(ws.urllib.request, "urlopen", deaf)
    ws.report_to_head("10.0.0.53", {"host": "mbp"})       # raises nothing
    assert "Could not report" in capsys.readouterr().out


def test_tools_in_a_report_are_tried_once_per_ten_minutes(monkeypatch):
    import third_party_tools
    calls = []
    monkeypatch.setattr(third_party_tools, "check_this_mac",
                        lambda: (calls.append(1), {"tools": {"siril": {"ok": True}}})[1])
    monkeypatch.setattr(ws, "_tools_report", None)
    assert ws._tools_for_report() == {"siril": {"ok": True}}
    assert ws._tools_for_report() == {"siril": {"ok": True}}
    assert len(calls) == 1
