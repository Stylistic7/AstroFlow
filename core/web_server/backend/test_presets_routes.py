"""The presets blueprint through a bare Flask app, its store a plain object."""
from types import SimpleNamespace

import pytest
from flask import Flask

import web_server.backend.presets as routes
from pipelines import presets

BASE = "Siril + GraXpert + OSS Mosaic"


@pytest.fixture
def client(monkeypatch):
    held = SimpleNamespace(pipeline_presets={}, shopping_cart=[])
    monkeypatch.setattr(routes, "context", held)
    monkeypatch.setattr(presets, "stored", lambda: held.pipeline_presets)
    app = Flask(__name__)
    app.register_blueprint(routes.presets_bp)
    return app.test_client(), held


def test_a_preset_is_made_listed_and_deleted(client):
    c, held = client
    listing = c.get("/api/presets").get_json()
    assert listing["presets"] == [] and listing["parameters"]["nxt.iterations"] == 2

    made = c.post("/api/presets", json={"pipeline": BASE, "label": "one pass", "parameters": {"nxt.iterations": 1}})
    assert made.status_code == 200
    name = made.get_json()["name"]
    assert name.startswith(f"{BASE} [one pass ") and held.pipeline_presets[name]["parameters"] == {"nxt.iterations": 1}
    assert [p["name"] for p in c.get("/api/presets").get_json()["presets"]] == [name]

    assert c.delete(f"/api/presets/{name}").status_code == 204
    assert held.pipeline_presets == {}
    assert c.delete(f"/api/presets/{name}").status_code == 404


def test_a_preset_that_cannot_be_made_is_a_400_saying_why(client):
    c, held = client
    r = c.post("/api/presets", json={"pipeline": BASE, "label": "x", "parameters": {"nxt.strength": 1}})
    assert r.status_code == 400 and b"not a processing parameter" in r.data
    assert c.post("/api/presets", json={"pipeline": BASE, "label": "x", "parameters": {}}).status_code == 400
    assert held.pipeline_presets == {}


def test_a_preset_in_the_cart_is_not_deleted(client):
    c, held = client
    name = c.post("/api/presets", json={"pipeline": BASE, "label": "one pass",
                                        "parameters": {"nxt.iterations": 1}}).get_json()["name"]
    held.shopping_cart = [("mosaic", "9310ad5221899679", name)]
    r = c.delete(f"/api/presets/{name}")
    assert r.status_code == 409 and name in held.pipeline_presets
