"""Sharing the output folder from the Folders page (`web_server/backend/sharing.py`)."""
from types import SimpleNamespace

import flask
import pytest

import web_server.backend.sharing as sharing
from shared_output import session
from shared_output.folder import Install


@pytest.fixture
def client(monkeypatch, tmp_path):
    import context as context_module
    ctx = SimpleNamespace(output_dir=tmp_path, sharing_email=None)
    monkeypatch.setattr(context_module, "local_context", ctx)
    monkeypatch.setattr(session, "install", lambda: Install(ctx.sharing_email or "", "0.5"))
    monkeypatch.setattr("state.network_settings.cluster_id", lambda: "a")
    restarts = []
    import state.actor
    monkeypatch.setattr(state.actor, "state", SimpleNamespace(drain_and_restart=lambda: restarts.append(1)))
    app = flask.Flask(__name__)
    app.register_blueprint(sharing.sharing_bp)
    c = app.test_client()
    c.ctx, c.restarts = ctx, restarts
    return c


def test_an_output_folder_starts_unshared(client):
    assert client.get("/api/sharing").get_json() == {
        "email": "", "shared": False, "owner": None, "refusal": [], "clusters": []}


def test_the_first_to_share_owns_the_folder(client, tmp_path):
    assert client.post("/api/sharing", json={"email": "nonsense"}).status_code == 400
    got = client.post("/api/sharing", json={"email": "ana@example.org"}).get_json()
    assert got["shared"] and got["owner"] == "ana@example.org" and got["refusal"] == []
    assert (tmp_path / session.ROOT / "manifest.json").exists() and client.restarts == [1]


def test_someone_else_joins_and_changes_nothing(client, tmp_path):
    client.post("/api/sharing", json={"email": "ana@example.org"})
    before = (tmp_path / session.ROOT / "manifest.json").read_text()
    client.ctx.sharing_email = None
    assert client.get("/api/sharing").get_json()["refusal"] == [
        "this output folder is shared: give your email address to join it"]
    got = client.post("/api/sharing", json={"email": "ben@example.org"}).get_json()
    assert got["owner"] == "ana@example.org" and got["email"] == "ben@example.org" and got["refusal"] == []
    assert (tmp_path / session.ROOT / "manifest.json").read_text() == before
