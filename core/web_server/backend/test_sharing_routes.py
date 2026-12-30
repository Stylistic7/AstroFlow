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
    # Every pipeline is loaded before the stand-in context goes in: a module
    # first imported while it is in place would keep it for the whole session
    # (`from context import context`), and fail in whichever test runs next.
    from pipelines.registry import registered_pipelines
    registered_pipelines()
    ctx = SimpleNamespace(output_dir=tmp_path / "out", sharing_email=None, sharing_folders=None, shared_cart=None,
                          sharing_accepted=None, sharing_lent_anyway=None, shopping_cart=None, pipeline_presets=None,
                          ui_stacks=None, ui_targets=None, ui_mosaics=None)
    import web_server.backend.settings as settings
    monkeypatch.setattr(settings, "share_verdicts", lambda: {})
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "home")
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


def _manifests(tmp_path) -> list:
    return sorted((tmp_path / "share" / session.ROOT).glob("manifest*.json"))


def test_whoever_makes_a_folder_sets_its_first_recipe(client, tmp_path):
    (folder,) = _made(client, finishes=["Hubble"]).get_json()["folders"]
    (manifest,) = _manifests(tmp_path)
    assert folder.pop("made") > 0 and manifest.name == "manifest.json"
    assert folder == {"path": client.share, "by": "ana@example.org", "digest": session.look(client.share)["digest"], "accepted": True,
                      "choices": 0, "refusal": [], "clusters": [], "cart": [], "lend_anyway": False, "held_back": [],
                      "recipe": {"pipeline": RECIPE, "parameters": {}, "finishes": ["Hubble"]}, "carted_as": RECIPE}
    assert client.restarts == [1]
    assert _made(client, pipeline="No such pipeline", path=str(tmp_path / "other")).status_code == 400


def test_a_recipe_can_be_a_variant_that_is_in_the_cart(client):
    changed = {"nxt.iterations": 1}
    client.ctx.pipeline_presets = {f"{RECIPE} [abc123]": {"pipeline": RECIPE, "parameters": changed}}
    (folder,) = _made(client, pipeline=f"{RECIPE} [abc123]").get_json()["folders"]
    assert folder["recipe"] == {"pipeline": RECIPE, "parameters": changed, "finishes": []}
    assert folder["carted_as"].startswith(f"{RECIPE} [")


def _as(client, email):
    """Another person's AstroFlow looks at the same folder."""
    client.ctx.sharing_email, client.ctx.sharing_folders, client.ctx.sharing_accepted = email, None, None
    client.ctx.shared_cart, client.ctx.shopping_cart = None, None


def test_someone_else_joins_by_accepting_the_recipe_they_read(client, tmp_path):
    _made(client)
    before = _manifests(tmp_path)
    _as(client, None)
    join = {"path": client.share, "email": "ben@example.org"}
    assert client.post("/api/sharing", json={**join, "pipeline": "Another pipeline"}).status_code == 400
    read = client.get("/api/sharing/recipe", query_string={"path": client.share}).get_json()
    assert (read["by"], read["pipeline"], read["files"], read["accepted"]) == ("ana@example.org", RECIPE, [], False)
    assert client.post("/api/sharing", json={**join, "accept": "not what he read"}).status_code == 400
    got = client.post("/api/sharing", json={**join, "accept": read["digest"]}).get_json()
    (folder,) = got["folders"]
    assert got["email"] == "ben@example.org" and folder["by"] == "ana@example.org"
    assert folder["refusal"] == [] and folder["accepted"]
    assert _manifests(tmp_path) == before, "joining writes no manifest"
    assert client.get("/api/sharing/recipe", query_string={"path": str(tmp_path / "nothing")}).get_json()["new"]


def test_anyone_in_the_folder_sets_the_next_recipe_and_the_others_accept_it_before_they_use_it(client, tmp_path):
    _made(client)
    anas = dict(vars(client.ctx))
    entry = {"path": client.share, "type": "mosaic", "id": "m1"}
    client.post("/api/sharing/cart", json=entry)
    anas = dict(vars(client.ctx))
    assert anas["shopping_cart"] == [("mosaic", "m1", RECIPE)]

    _as(client, None)
    read = client.get("/api/sharing/recipe", query_string={"path": client.share}).get_json()
    client.post("/api/sharing", json={"path": client.share, "email": "ben@example.org", "accept": read["digest"]})
    client.ctx.pipeline_presets = {f"{RECIPE} [abc123]": {"pipeline": RECIPE, "parameters": {"nxt.iterations": 1}}}
    assert client.post("/api/sharing/recipe", json={"path": str(tmp_path / "elsewhere"),
                                                    "pipeline": RECIPE}).status_code == 400, "not a folder he is in"
    (folder,) = client.post("/api/sharing/recipe", json={"path": client.share, "pipeline": f"{RECIPE} [abc123]"}
                            ).get_json()["folders"]
    assert folder["by"] == "ben@example.org" and folder["accepted"] and folder["refusal"] == []
    assert folder["recipe"]["parameters"] == {"nxt.iterations": 1} and len(_manifests(tmp_path)) == 1
    assert session.sweep_owed(client.share), "whoever sets a recipe sweeps the folder at the end of their next run"

    for key, value in anas.items():
        setattr(client.ctx, key, value)
    # Ana's AstroFlow has all of the new recipe's code (AstroFlow ships the
    # pipeline): it takes the recipe up by itself the next time it looks.
    (folder,) = client.get("/api/sharing").get_json()["folders"]
    assert not folder["accepted"]
    assert folder["refusal"] == ["ben@example.org set a new recipe for it: this AstroFlow takes it up when it next looks"]
    assert session.folders() == {} and client.ctx.shopping_cart == [("mosaic", "m1", RECIPE)]
    assert client.post("/api/sharing/cart", json={**entry, "id": "m2"}).status_code == 409
    assert session.adopt() == [session.roots()[0]] and session.adopt() == []
    (folder,) = client.get("/api/sharing").get_json()["folders"]
    assert folder["accepted"] and folder["refusal"] == [] and not session.sweep_owed(client.share)
    name = folder["carted_as"]
    assert name != RECIPE and client.ctx.shopping_cart == [("mosaic", "m1", name)], "what she carted moves to the new recipe"
    assert client.ctx.pipeline_presets == {name: {"pipeline": RECIPE, "parameters": {"nxt.iterations": 1}}}


PASTED = """import subprocess
from pipelines.decorators import pipeline

@pipeline("Ana's pipeline")
def run(entity, config):
    return None
"""


def test_a_folder_carries_the_code_of_a_recipe_astroflow_does_not_ship(client, tmp_path, monkeypatch):
    import extension_safety
    theirs = tmp_path / "home" / "AstroFlow" / "pipelines" / "anas_pipeline.py"
    theirs.parent.mkdir(parents=True)
    theirs.write_text(PASTED)
    allowed = []
    monkeypatch.setattr(extension_safety, "set_allowed", lambda code, flag: allowed.append((code, flag)))
    monkeypatch.setattr(session, "_listing", lambda kind: [
        {"name": "Ana's pipeline", "loaded": True, "origin": "installed", "location": f"{theirs}:4"}])
    assert _made(client, pipeline="Ana's pipeline").status_code == 200
    theirs.unlink()                                     # Ben's computer has no such file,
    allowed.clear()                                     # and he has allowed nothing

    _as(client, None)
    read = client.get("/api/sharing/recipe", query_string={"path": client.share}).get_json()
    (file,) = read["files"]
    assert (file["kind"], file["name"], file["filename"], file["source"], file["yours"]) == (
        "pipeline", "Ana's pipeline", "anas_pipeline.py", PASTED, "absent")
    assert file["reaches"] == ["runs other programs (subprocess)"]
    assert not theirs.exists() and allowed == [], "reading installs nothing"
    client.post("/api/sharing", json={"path": client.share, "email": "ben@example.org", "accept": read["digest"]})
    assert theirs.read_text() == PASTED
    assert allowed == [(extension_safety.classify(PASTED).hash, True)], "he saw what it reaches for and accepted it"

    theirs.write_text(PASTED + "# his own edit\n")
    read = client.get("/api/sharing/recipe", query_string={"path": client.share}).get_json()
    assert read["files"][0]["yours"] == "differs"


def test_a_new_recipe_with_code_this_install_lacks_waits_to_be_accepted(client, tmp_path, monkeypatch):
    import extension_safety
    theirs = tmp_path / "home" / "AstroFlow" / "pipelines" / "anas_pipeline.py"
    theirs.parent.mkdir(parents=True)
    theirs.write_text(PASTED)
    allowed = set()
    monkeypatch.setattr(extension_safety, "set_allowed", lambda code, flag: allowed.add(code))
    monkeypatch.setattr(extension_safety, "is_allowed", lambda code: code in allowed)
    monkeypatch.setattr(extension_safety, "allow_all", lambda: False)
    monkeypatch.setattr(session, "_listing", lambda kind: [
        {"name": RECIPE, "loaded": True, "origin": "built-in", "location": "x.py:1"},
        {"name": "Ana's pipeline", "loaded": True, "origin": "installed", "location": f"{theirs}:4"}])
    _made(client)
    client.post("/api/sharing/recipe", json={"path": client.share, "pipeline": "Ana's pipeline"})
    digest = session.look(client.share)["digest"]

    # Ben was in the folder under its first recipe and has no such file.
    theirs.unlink()
    allowed.clear()
    client.ctx.sharing_email = "ben@example.org"
    client.ctx.sharing_accepted = {client.share: {"digest": "the first recipe's", "carted_as": RECIPE}}
    assert session.adopt() == [] and not theirs.exists()
    (folder,) = client.get("/api/sharing").get_json()["folders"]
    assert folder["refusal"] == ["ana@example.org set a new recipe for it: look at it and accept it"]

    # With the same file installed and allowed, there is nothing to show him.
    theirs.write_text(PASTED)
    assert session.adopt() == [], "it reaches beyond AstroFlow and he has not allowed it"
    allowed.add(extension_safety.classify(PASTED).hash)
    assert session.adopt() == [session.roots()[0]]
    assert client.ctx.sharing_accepted[client.share] == {"digest": digest, "carted_as": "Ana's pipeline"}


def test_a_carried_file_is_installed_under_a_plain_file_name_or_not_at_all(client, tmp_path, monkeypatch):
    for bad in ("../../.zshrc", "_hidden.py", "test_x.py", "notes.txt", "a b.py", ".py"):
        with pytest.raises(ValueError):
            session._home("pipelines", bad)
    there = tmp_path / "home" / "AstroFlow" / "finishes"
    assert session._home("finishes", "my_finish.py") == there / "my_finish.py"
    assert session._home("finishes", "/etc/periodic/daily.py") == there / "daily.py", "wherever it says it belongs"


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
    assert len(_manifests(tmp_path)) == 1


NO_FLAT = {"ready": False, "warnings": [], "blocking": [{"code": "flat", "title": "Stacked without a flat", "detail": ""}]}


def test_a_folder_says_which_carted_masters_the_share_check_holds_back_and_lends_them_on_request(client, monkeypatch):
    """The check is a verdict with its reasons, never a wall: one master, or
    everything carted into the folder, is lent all the same."""
    import web_server.backend.settings as settings
    _made(client)
    client.ctx.ui_targets = {"t1": {"stack_ids": ["s1", "s2", "s3"]}}
    client.ctx.ui_stacks = {"s1": {"name": "Rosette", "filter": "H"}, "s2": {"name": "Rosette", "filter": "O"},
                            "s3": {"name": "Rosette", "filter": "S", "foreign": True}}
    monkeypatch.setattr(settings, "share_verdicts", lambda: {
        "s1": NO_FLAT, "s2": {"ready": True, "warnings": [], "blocking": []}, "s3": NO_FLAT})
    assert client.post("/api/sharing/cart", json={"path": client.share, "type": "target", "id": "t1"}).status_code == 200

    (folder,) = client.get("/api/sharing").get_json()["folders"]
    assert folder["lend_anyway"] is False
    assert folder["held_back"] == [{"stack": "s1", "name": "Rosette", "filter": "H",
                                    "reasons": ["Stacked without a flat"], "lent_anyway": False}], "its own, not another's"

    before = len(client.restarts)
    (folder,) = client.post("/api/sharing/lend_anyway", json={"stack": "s1", "lend": True}).get_json()["folders"]
    assert folder["held_back"][0]["lent_anyway"] is True and folder["lend_anyway"] is False
    assert session.lent_anyway() == (set(), {"s1"}) and len(client.restarts) == before + 1, "a pass rewrites the list"
    client.post("/api/sharing/lend_anyway", json={"stack": "s1", "lend": False})
    (folder,) = client.post("/api/sharing/lend_anyway", json={"path": client.share, "lend": True}).get_json()["folders"]
    assert folder["lend_anyway"] is True and session.lent_anyway() == ({client.share}, set())

    assert client.post("/api/sharing/lend_anyway", json={"path": client.share + "-other", "lend": True}).status_code == 400
    client.delete("/api/sharing", json={"path": client.share})
    assert session.lent_anyway() == (set(), set()), "leaving a folder forgets what was decided for it"
