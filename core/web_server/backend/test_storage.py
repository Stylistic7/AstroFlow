"""The Folders page's API (`web_server/backend/storage.py`): the user's input
and output folders, kept in the durable store."""
from types import SimpleNamespace

import flask
import pytest

import web_server.backend.storage as storage


@pytest.fixture
def client(monkeypatch, tmp_path_factory):
    ctx = SimpleNamespace(input_dirs=None, scratch_dir=None, output_dir=None, private_dir=None, shared_dirs=None)
    restarts = []
    monkeypatch.setattr(storage, "context", ctx)
    import file_io.private
    ctx.default_private = tmp_path_factory.mktemp("home") / "private"
    monkeypatch.setattr(file_io.private, "default", lambda: ctx.default_private)
    import state.actor
    monkeypatch.setattr(state.actor, "state", SimpleNamespace(drain_and_restart=lambda: restarts.append(1)))
    app = flask.Flask(__name__)
    app.register_blueprint(storage.storage_bp)
    c = app.test_client()
    c.ctx, c.restarts = ctx, restarts
    return c


def test_a_fresh_install_has_no_folders(client):
    seen = client.get("/api/storage").get_json()
    mark = seen.pop("private_mark")
    assert seen == {"input_dirs": [], "scratch_dir": None, "output_dir": None,
                    "private_dir": str(client.ctx.default_private), "shared_dirs": []}
    assert mark and (client.ctx.default_private / ".astroflow-private").read_text() == mark


def test_the_private_folder_has_a_place_until_another_is_chosen(client, tmp_path):
    raw, scratch, out, mine = tmp_path / "raw", tmp_path / "scratch", tmp_path / "out", tmp_path / "mine"
    raw.mkdir(), scratch.mkdir(), out.mkdir(), mine.mkdir()
    body = {"input_dirs": [str(raw)], "scratch_dir": str(scratch), "output_dir": str(out)}
    assert client.put("/api/storage", json=body).get_json()["private_dir"] == str(client.ctx.default_private)
    assert client.ctx.private_dir == client.ctx.default_private and client.restarts == [1]
    assert client.put("/api/storage", json={**body, "private_dir": str(mine)}).status_code == 200
    assert client.ctx.private_dir == mine and client.restarts == [1, 1]
    r = client.put("/api/storage", json={**body, "private_dir": str(out)})
    assert r.status_code == 400 and b"given twice" in r.data


def test_saving_folders_stores_them_and_reruns_the_graph(client, tmp_path):
    raw, scratch, out = tmp_path / "raw", tmp_path / "scratch", tmp_path / "out"
    raw.mkdir(), scratch.mkdir(), out.mkdir()
    body = {"input_dirs": [str(raw)], "scratch_dir": str(scratch), "output_dir": str(out)}
    r = client.put("/api/storage", json=body)
    assert r.status_code == 200
    assert client.ctx.input_dirs == [raw] and client.ctx.scratch_dir == scratch and client.ctx.output_dir == out
    assert client.restarts == [1]
    client.put("/api/storage", json=body)
    assert client.restarts == [1], "saving the same folders again changes nothing"


def test_shared_master_folders_are_kept_apart_from_the_others(client, tmp_path):
    raw, scratch, out, share = tmp_path / "raw", tmp_path / "scratch", tmp_path / "out", tmp_path / "share"
    raw.mkdir(), scratch.mkdir(), out.mkdir(), share.mkdir()
    body = {"input_dirs": [str(raw)], "scratch_dir": str(scratch), "output_dir": str(out)}
    r = client.put("/api/storage", json={**body, "shared_dirs": [str(share)]})
    assert r.status_code == 200 and r.get_json()["shared_dirs"] == [str(share)]
    assert client.ctx.shared_dirs == [share]
    for bad in (raw / "inside", out, scratch):
        bad.mkdir(exist_ok=True)
        assert client.put("/api/storage", json={**body, "shared_dirs": [str(bad)]}).status_code == 400
    assert client.put("/api/storage", json={**body, "shared_dirs": [str(share), str(share)]}).status_code == 400


@pytest.mark.parametrize("body, message", [
    ({"input_dirs": [], "scratch_dir": "SCRATCH", "output_dir": "OUT"}, b"at least one raw data folder"),
    ({"input_dirs": ["relative/raw"], "scratch_dir": "SCRATCH", "output_dir": "OUT"}, b"full path"),
    ({"input_dirs": ["MISSING"], "scratch_dir": "SCRATCH", "output_dir": "OUT"}, b"not a folder"),
    ({"input_dirs": ["RAW"], "output_dir": "OUT"}, b"Scratch folder"),
    ({"input_dirs": ["RAW"], "scratch_dir": "SCRATCH"}, b"Output folder"),
    ({"input_dirs": ["RAW", "RAW"], "scratch_dir": "SCRATCH", "output_dir": "OUT"}, b"given twice"),
    ({"input_dirs": ["RAW"], "scratch_dir": "OUT", "output_dir": "OUT"}, b"given twice"),
    ({"input_dirs": ["RAW", "RAW/in"], "scratch_dir": "SCRATCH", "output_dir": "OUT"}, b"No folder may be inside another"),
    ({"input_dirs": ["RAW"], "scratch_dir": "SCRATCH", "output_dir": "RAW/in"}, b"No folder may be inside another"),
    ({"input_dirs": ["OUT/in"], "scratch_dir": "SCRATCH", "output_dir": "OUT"}, b"No folder may be inside another"),
    ({"input_dirs": ["RAW"], "scratch_dir": "OUT/in", "output_dir": "OUT"}, b"No folder may be inside another"),
    ({"input_dirs": ["RAW"], "scratch_dir": "SCRATCH", "output_dir": "SCRATCH/in"}, b"No folder may be inside another"),
    ({"input_dirs": ["RAW"], "scratch_dir": "RAW/in", "output_dir": "OUT"}, b"No folder may be inside another"),
    ({"input_dirs": ["RAW"], "scratch_dir": "SCRATCH", "output_dir": "OUT", "shared_dirs": ["SCRATCH/in"]},
     b"No folder may be inside another"),
])
def test_bad_folders_are_refused_and_nothing_changes(client, tmp_path, body, message):
    for d in ("raw", "scratch", "out"):
        (tmp_path / d / "in").mkdir(parents=True)
    subst = {"RAW": str(tmp_path / "raw"), "SCRATCH": str(tmp_path / "scratch"), "OUT": str(tmp_path / "out"),
             "MISSING": str(tmp_path / "missing")}

    def fill(v):
        if isinstance(v, list):
            return [fill(x) for x in v]
        for k, path in subst.items():
            v = v.replace(k, path)
        return v
    r = client.put("/api/storage", json={k: fill(v) for k, v in body.items()})
    assert r.status_code == 400 and message in r.data
    assert client.ctx.input_dirs is None and client.restarts == []
