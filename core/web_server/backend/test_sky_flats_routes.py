"""The sky-flats blueprint through a bare Flask app: the ranked fields carry
their five SkyFlat panes for the filter asked, so the panel shows a plan as
Telescopius pane lines without the ASIAir. The rig list, the site and the
ranking are stubbed; the pane geometry is the real one."""
import pytest
from flask import Flask

import planner.inventory as inventory
import stacks.sky_flat_plans as plans
import web_server.backend.sky_flats as sky_flats

RIG = {"key": "r1", "name": "RedCat", "ip": None, "focal_mm": 250.0, "pixel_um": 3.76, "sensor": [9576, 6388]}


@pytest.fixture
def client(monkeypatch):
    field = dict(plans.fields()[0])
    ranked = {**field, "fits": True, "window_h": 3.0, "window_start_utc": "2026-12-05T04:00Z",
              "window_end_utc": "2026-12-05T07:00Z", "max_alt_deg": 70.0, "long_enough": True}
    monkeypatch.setattr(sky_flats, "_rigs", lambda: [RIG])
    monkeypatch.setattr(inventory, "site", lambda ctx: (-122.4, 37.8))
    monkeypatch.setattr(plans, "rank_fields", lambda *a, **k: [ranked])
    app = Flask(__name__)
    app.register_blueprint(sky_flats.sky_flats_bp)
    return app.test_client(), field


def test_each_ranked_field_carries_its_five_panes_for_the_filter(client):
    c, field = client
    d = c.get("/api/sky_flats/fields?rig=r1&filter=H&date=2026-12-04").get_json()
    (f,) = d["fields"]
    assert [p["name"] for p in f["panes"]] == [f"SkyFlat H {field['id']} {i}" for i in range(1, 6)]
    assert (f["panes"][0]["ra_deg"], f["panes"][0]["dec_deg"]) == (round(field["ra_deg"], 5), round(field["dec_deg"], 5))
    assert len({(p["ra_deg"], p["dec_deg"]) for p in f["panes"]}) == 5        # the four diagonals move


def test_the_ranking_needs_the_filter_that_names_the_panes(client):
    c, _ = client
    assert c.get("/api/sky_flats/fields?rig=r1&date=2026-12-04").status_code == 400
