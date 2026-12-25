"""Sharing folders from the Folders page and the cart (`web_server/backend/sharing.py`)."""
from types import SimpleNamespace

import flask
import pytest

import web_server.backend.sharing as sharing
from shared_output import session
from shared_output.folder import Install

RECIPE = "Siril + GraXpert + OSS Mosaic"


@pytest.fixture
def client(monkeypatch, tmp_path):
    import context as context_module
    ctx = SimpleNamespace(output_dir=tmp_path / "out", sharing_email=None, sharing_folders=None, shared_cart=None,
                          shopping_cart=None, pipeline_presets=None)
    ctx.get = lambda key: getattr(ctx, key, None)
    monkeypatch.setattr(context_module, "local_context", ctx)
    monkeypatch.setattr(context_module, "context", ctx)
    monkeypatch.setattr("ray.is_initialized", lambda: False)
    monkeypatch.setattr(session, "install", lambda: Install(ctx.sharing_email or "", "0.5"))
    monkeypatch.setattr("state.network_settings.cluster_id", lambda: "a")
    restarts = []
    import state.actor
    import web_server.backend.announcer as announcer
    monkeypatch.setattr(state.actor, "state", SimpleNamespace(drain_and_restart=lambda: restarts.append(1)))
    monkeypatch.setattr(announcer, "announce", lambda *_: None)
    app = flask.Flask(__name__)
    app.register_blueprint(sharing.sharing_bp)
    c = app.test_client()
    c.ctx, c.restarts, c.share = ctx, restarts, str(tmp_path / "share")
    return c


def _made(client, **more):
    return client.post("/api/sharing", json={"path": client.share, "email": "ana@example.org",
                                             "pipeline": RECIPE, **more})


def test_there_are_no_sharing_folders_to_begin_with(client):
    assert client.get("/api/sharing").get_json() == {"email": "", "folders": []}


def test_a_new_folder_needs_an_email_a_place_of_its_own_and_a_recipe(client, tmp_path):
    assert client.post("/api/sharing", json={"path": client.share, "email": "nonsense"}).status_code == 400
    assert client.post("/api/sharing", json={"path": "share", "email": "ana@example.org"}).status_code == 400
    assert client.post("/api/sharing", json={"path": str(tmp_path / "out"), "email": "ana@example.org",
                                             "pipeline": RECIPE}).status_code == 400
    assert client.post("/api/sharing", json={"path": client.share, "email": "ana@example.org"}).status_code == 400
    assert client.restarts == []


def test_whoever_makes_a_folder_owns_it_and_sets_its_recipe(client, tmp_path):
    (folder,) = _made(client).get_json()["folders"]
    assert folder == {"path": client.share, "owner": "ana@example.org", "refusal": [], "clusters": [], "cart": [],
                      "recipe": {"pipeline": RECIPE, "parameters": {}}, "carted_as": RECIPE}
    assert (tmp_path / "share" / session.ROOT / "manifest.json").exists() and client.restarts == [1]


def test_a_recipe_can_be_a_variant_that_is_in_the_cart(client):
    changed = {"nxt.iterations": 1}
    client.ctx.pipeline_presets = {f"{RECIPE} [abc123]": {"pipeline": RECIPE, "parameters": changed}}
    (folder,) = _made(client, pipeline=f"{RECIPE} [abc123]").get_json()["folders"]
    assert folder["recipe"] == {"pipeline": RECIPE, "parameters": changed}
    assert folder["carted_as"].startswith(f"{RECIPE} [")


def test_someone_else_joins_and_changes_nothing(client, tmp_path):
    _made(client)
    before = (tmp_path / "share" / session.ROOT / "manifest.json").read_text()
    client.ctx.sharing_email, client.ctx.sharing_folders = None, None
    got = client.post("/api/sharing", json={"path": client.share, "email": "ben@example.org",
                                            "pipeline": "Another pipeline"}).get_json()
    (folder,) = got["folders"]
    assert got["email"] == "ben@example.org" and folder["owner"] == "ana@example.org" and folder["refusal"] == []
    assert folder["recipe"]["pipeline"] == RECIPE, "the folder's recipe is its owner's"
    assert (tmp_path / "share" / session.ROOT / "manifest.json").read_text() == before


def test_an_object_carted_into_a_folder_is_carted_under_its_recipe(client):
    changed = {"nxt.iterations": 1}
    client.ctx.pipeline_presets = {f"{RECIPE} [abc123]": {"pipeline": RECIPE, "parameters": changed}}
    name = _made(client, pipeline=f"{RECIPE} [abc123]").get_json()["folders"][0]["carted_as"]
    client.ctx.pipeline_presets = {}
    entry = {"path": client.share, "type": "mosaic", "id": "m1"}
    (folder,) = client.post("/api/sharing/cart", json=entry).get_json()["folders"]
    assert folder["cart"] == [["mosaic", "m1"]]
    assert client.ctx.shopping_cart == [("mosaic", "m1", name)]
    assert client.ctx.pipeline_presets == {name: {"pipeline": RECIPE, "parameters": changed}}
    assert session.membership() == {("mosaic", "m1", name): [session.roots()[0]]}

    (folder,) = client.delete("/api/sharing/cart", json=entry).get_json()["folders"]
    assert folder["cart"] == [] and client.ctx.shopping_cart == [] and client.ctx.pipeline_presets == {}
    assert client.post("/api/sharing/cart", json={**entry, "path": "/not/one/of/mine"}).status_code == 400


def test_leaving_a_folder_takes_its_objects_out_of_the_cart_and_keeps_the_folder(client, tmp_path):
    _made(client)
    client.post("/api/sharing/cart", json={"path": client.share, "type": "target", "id": "t1"})
    got = client.delete("/api/sharing", json={"path": client.share}).get_json()
    assert got["folders"] == [] and client.ctx.shopping_cart == [] and not client.ctx.shared_cart
    assert (tmp_path / "share" / session.ROOT / "manifest.json").exists()
