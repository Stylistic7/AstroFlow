"""The code behind the Pipelines and Finishes pages: a listed file's source,
pasted code imported into the user's folder, and the allowances."""
import pytest
from flask import Flask

import extension_safety as es
from web_server.backend import extensions

SAFE = 'PIPELINE = "My Shared Look"\nfrom pipelines.framework import register\n'
UNSAFE = '@finish(name="Net Finish", inputs=("Linear RGB",))\ndef f(c):\n    import urllib.request\n    return c\n'


@pytest.fixture
def client(tmp_path, monkeypatch):
    class _Store(dict):
        def set(self, k, v): self[k] = v
        def delete(self, k): self.pop(k, None)
    monkeypatch.setattr(es, "_store", lambda s=_Store(): s)
    monkeypatch.setattr(extensions, "_user_dir", lambda kind: tmp_path / kind)
    app = Flask(__name__)
    app.register_blueprint(extensions.extensions_bp)
    return app.test_client(), tmp_path


def test_a_listed_files_source_is_served_and_nothing_outside_core_or_the_user_folder_is(client):
    c, home = client
    mine = home / "pipelines" / "mine.py"
    mine.parent.mkdir(parents=True)
    mine.write_text(SAFE)
    r = c.get(f"/api/registry/pipelines/source?location={mine}:1").get_json()
    assert r["source"] == SAFE and r["builtin"] is False and r["reaches"] == [] and r["allowed"] is True
    builtin = es._CORE / "pipelines" / "framework.py"
    r = c.get(f"/api/registry/pipelines/source?location={builtin}").get_json()
    assert r["builtin"] is True and r["allowed"] is True and "def register(" in r["source"]
    assert c.get(f"/api/registry/finishes/source?location={mine}").status_code == 404      # the other kind's folder
    assert c.get("/api/registry/pipelines/source?location=/etc/hosts").status_code == 404
    assert c.get(f"/api/registry/pipelines/source?location={es._CORE / 'pytest.ini'}").status_code == 404


def test_pasted_code_is_checked_then_saved_with_a_header_and_loads_at_the_next_start(client):
    c, home = client
    dry = c.post("/api/registry/pipelines/import", json={"code": SAFE, "dry_run": True}).get_json()
    assert dry == {"filename": "my_shared_look.py", "path": str(home / "pipelines" / "my_shared_look.py"),
                   "exists": False, "reaches": [], "hash": dry["hash"], "allowed": True}
    assert not (home / "pipelines").exists()                                     # a dry run writes nothing
    saved = c.post("/api/registry/pipelines/import", json={"code": SAFE}).get_json()
    assert saved["loads"] == "at the next start" and saved["exists"] is True
    text = (home / "pipelines" / "my_shared_look.py").read_text()
    assert text.startswith("# Imported into AstroFlow on ") and text.endswith(SAFE)
    again = c.post("/api/registry/pipelines/import", json={"code": SAFE})
    assert again.status_code == 409 and "already exists" in again.get_json()["error"]
    assert c.post("/api/registry/pipelines/import", json={"code": SAFE, "overwrite": True}).status_code == 200
    assert c.post("/api/registry/pipelines/import", json={"code": "def f(:"}).status_code == 400
    assert c.post("/api/registry/pipelines/import", json={}).status_code == 400


def test_an_unsafe_import_is_saved_but_not_allowed_until_the_user_says_so(client):
    c, home = client
    r = c.post("/api/registry/finishes/import", json={"code": UNSAFE}).get_json()
    assert r["filename"] == "net_finish.py" and r["reaches"] == ["uses the network (urllib)"] and r["allowed"] is False
    assert c.post("/api/registry/finishes/allow", json={"hash": r["hash"], "allowed": True}).get_json()["allowed"] is True
    assert c.get(f"/api/registry/finishes/source?location={home / 'finishes' / 'net_finish.py'}").get_json()["allowed"] is True
    assert c.post("/api/registry/finishes/allow", json={"hash": r["hash"], "allowed": False}).get_json()["allowed"] is False
    assert c.post("/api/registry/finishes/allow", json={}).status_code == 400


def test_the_global_switch(client):
    c, _ = client
    assert c.get("/api/registry/allow_unsafe").get_json() == {"allow_unsafe": False}
    assert c.post("/api/registry/allow_unsafe", json={"allow_unsafe": True}).get_json() == {"allow_unsafe": True}
    r = c.post("/api/registry/finishes/import", json={"code": UNSAFE, "dry_run": True}).get_json()
    assert r["allowed"] is True


def test_the_suggested_file_name_comes_from_the_registered_name():
    s = extensions.suggested_filename
    assert s('PIPELINE = "Siril + GraXpert + OSS Mosaic"\n', "pipelines") == "siril_graxpert_oss_mosaic.py"
    assert s('register("Group Pipeline", f)\n', "pipelines") == "group_pipeline.py"
    assert s('@pipeline("Mine", processes=Stack)\ndef f(): pass\n', "pipelines") == "mine.py"
    assert s('@finish(name="Hubble Gold", inputs=())\ndef f(c): return c\n', "finishes") == "hubble_gold.py"
    assert s("x = 1\n", "finishes") == "imported_finish.py"
    assert s("def f(:\n", "pipelines") == "imported_pipeline.py"
