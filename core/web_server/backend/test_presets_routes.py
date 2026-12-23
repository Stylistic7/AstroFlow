"""The parameters blueprint through a bare Flask app: the variants the cart
names, and the parameters a pipeline offers for an object."""
from types import SimpleNamespace

import pytest
from flask import Flask

import dependency_graph.trace_paths as trace_paths
import web_server.backend.presets as routes
from pipelines import parameters, presets

BASE = "Siril + GraXpert + OSS Mosaic"


@pytest.fixture
def client(monkeypatch):
    held = SimpleNamespace(pipeline_presets={}, skies={})
    monkeypatch.setattr(routes, "context", held)
    monkeypatch.setattr(routes, "_OFFERED", {})
    monkeypatch.setattr(presets, "stored", lambda: held.pipeline_presets)
    app = Flask(__name__)
    app.register_blueprint(routes.presets_bp)
    return app.test_client(), held


def test_the_variants_in_the_cart_are_listed_by_name(client):
    c, held = client
    name, record = presets.variant(BASE, {"nxt.iterations": 1})
    held.pipeline_presets = {name: record}
    assert c.get("/api/presets").get_json() == {"variants": {name: {"pipeline": BASE, "parameters": {"nxt.iterations": 1}}}}


def test_a_pipeline_offers_the_parameters_of_what_it_reaches_traced_once(client, monkeypatch):
    c, _ = client
    traces = []

    def recipe(entity, config):
        traces.append(entity)
        parameters.note(("nxt", "pedestal"))

    monkeypatch.setattr(trace_paths, "_snapshot_key", lambda item: ("v1", *item))
    monkeypatch.setattr(trace_paths, "_resolve_pipeline_call", lambda item: (recipe, "the mosaic", None))
    monkeypatch.setattr("dependency_graph.tracing.trace", lambda fn, *a: fn(*a))
    groups = c.get(f"/api/parameters/mosaic/abc/{BASE}").get_json()["groups"]
    assert [g["title"] for g in groups] == ["Sky level", "NoiseXTerminator"]
    iterations = next(p for p in groups[1]["parameters"] if p["name"] == "nxt.iterations")
    assert (iterations["default"], iterations["low"], iterations["high"]) == (2, 1, 5) and iterations["help"]
    c.get(f"/api/parameters/mosaic/abc/{BASE}")
    assert traces == ["the mosaic"]


def test_an_object_that_is_not_there_is_a_404(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(trace_paths, "_snapshot_key", lambda item: None)
    assert c.get(f"/api/parameters/mosaic/nope/{BASE}").status_code == 404
