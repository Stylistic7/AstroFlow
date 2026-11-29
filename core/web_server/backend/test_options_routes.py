"""The Options page's switches: read, set, refused when malformed; the
code-trust switch is extension_safety's global allowance."""
import pytest
from flask import Flask

import extension_safety as es
from web_server.backend import options


@pytest.fixture
def client(monkeypatch):
    class _Store(dict):
        def set(self, k, v): self[k] = v
        def delete(self, k): self.pop(k, None)
    store = _Store()
    monkeypatch.setattr(es, "_store", lambda: store)
    monkeypatch.setattr(options, "context", store)
    monkeypatch.setattr("web_server.backend.announcer.announce", lambda name: None)
    app = Flask(__name__)
    app.register_blueprint(options.options_bp)
    return app.test_client()


def test_defaults_set_and_read_back(client):
    assert client.get("/api/options").get_json() == {"show_function_names": False, "allow_unsafe_code": False}
    r = client.patch("/api/options", json={"show_function_names": True}).get_json()
    assert r == {"show_function_names": True, "allow_unsafe_code": False}
    r = client.patch("/api/options", json={"allow_unsafe_code": True}).get_json()
    assert r["allow_unsafe_code"] is True and es.allow_all() is True
    assert client.get("/api/options").get_json() == r


def test_unknown_names_and_non_booleans_are_refused(client):
    assert client.patch("/api/options", json={"colour": True}).status_code == 400
    assert client.patch("/api/options", json={"show_function_names": "yes"}).status_code == 400
