"""The sky-flats blueprint through a bare Flask app: the ranked fields carry
their five SkyFlat panes for the filter asked, so the panel shows a plan as
Telescopius pane lines without the ASIAir. The rig list, the site and the
ranking are stubbed; the pane geometry is the real one."""
import pytest
from flask import Flask

import stacks.sky_flat_plans as plans
import web_server.backend.sky_flats as sky_flats

RIG = {"key": "r1", "name": "RedCat", "ip": None, "focal_mm": 250.0, "pixel_um": 3.76, "sensor": [9576, 6388]}


@pytest.fixture
def client(monkeypatch):
    field = dict(plans.fields()[0])
    ranked = {**field, "fits": True, "window_h": 3.0, "window_start_utc": "2026-12-05T04:00Z",
              "window_end_utc": "2026-12-05T07:00Z", "max_alt_deg": 70.0, "long_enough": True}
    monkeypatch.setattr(sky_flats, "_rig", lambda key: RIG)
    monkeypatch.setattr(sky_flats, "_site", lambda key: (-122.4, 37.8))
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


def test_the_thumbnail_draws_the_flat_or_its_fine_structure(client, monkeypatch, tmp_path):
    """`view=flat` is grey, `view=structure` is the diverging scale, and the
    structure view no longer shows the vignetting: its corners and centre
    come out alike."""
    import io

    import numpy as np
    from PIL import Image

    import stacks.sky_flat as sky_flat
    import stacks.sky_flat_ramp as ramp
    c, _ = client
    H, W = 480, 720
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (0.25 * (W * W + H * H))
    flat = (1.0 - 0.05 * r2 + 0.003 * np.sin(xx / 40.0) * np.sin(yy / 30.0)) * 0.5
    monkeypatch.setattr(sky_flat, "sky_flat_master_path", lambda sid, out: tmp_path / "f.fits")
    import file_io.generic as generic
    monkeypatch.setattr(generic, "read_image", lambda p: flat)
    monkeypatch.setattr(ramp, "ramp_of", lambda p: ramp.measure_ramp(flat[::16, ::16]))

    grey = Image.open(io.BytesIO(c.get("/api/sky_flats/x/thumbnail.png?w=90").data))
    assert grey.mode == "L"
    g = np.asarray(grey, float)
    assert g[g.shape[0] // 2, g.shape[1] // 2] > g[1, 1] + 60            # the vignetting: corners darker

    rgb = Image.open(io.BytesIO(c.get("/api/sky_flats/x/thumbnail.png?w=90&view=structure").data))
    assert rgb.mode == "RGB"
    a = np.asarray(rgb, float)
    corner = a[:8, :8].mean(axis=(0, 1)); centre = a[a.shape[0] // 2 - 4:a.shape[0] // 2 + 4, a.shape[1] // 2 - 4:a.shape[1] // 2 + 4].mean(axis=(0, 1))
    assert a.std() > 20                                                    # the cells are drawn
    assert np.abs(corner.mean() - centre.mean()) < 40                      # the vignetting is not
    assert c.get("/api/sky_flats/x/thumbnail.png?view=other").status_code == 400


def _stacks(monkeypatch, asiairs):
    """Two cameras at 1230 mm and one at 250 mm, as their stacks report them;
    `asiairs` stands in for the rigs the poller has seen since the start."""
    from types import SimpleNamespace
    flat = lambda cam, focal, f: {"kind": "sky", "camera_id_short": cam, "camera": "ZWO ASI6200MM Pro",
                                  "focal_length": focal, "filter": f, "stable_hash": f"{cam}{focal}{f}"}
    light = lambda cam, focal, f, exp: {"camera_id_short": cam, "camera": "ZWO ASI6200MM Pro",
                                        "focal_length": focal, "filter": f, "exposure": exp}
    cals = [flat("aaaa1111", 1231, "H"), flat("bbbb2222", 1229, "O"), flat("aaaa1111", 250, "H")]
    lights = [light("aaaa1111", 1232, "H", 600.0), light("cccc3333", 250, "R", 60.0)]
    sites = SimpleNamespace(report=[{"key": "26.72,100.03", "lat": 26.72, "lon": 100.03, "frames": 900},
                                    {"key": "37.75,-122.42", "lat": 37.75, "lon": -122.42, "frames": 10000}])
    monkeypatch.setattr(sky_flats, "context", SimpleNamespace(
        ui_calibration_stacks=dict(enumerate(cals)), ui_stacks=dict(enumerate(lights)),
        get=lambda key: sites if key == "site_models" else None))
    monkeypatch.setattr(sky_flats, "_rigs", lambda: asiairs)
    monkeypatch.setattr(sky_flats, "_sky_flat_record", lambda c: {"id": c["stable_hash"]})
    app = Flask(__name__)
    app.register_blueprint(sky_flats.sky_flats_bp)
    client = app.test_client()
    return {r["key"]: r for r in client.get("/api/sky_flats").get_json()["rigs"]}, client


def test_a_rig_is_a_camera_at_a_focal_length_and_needs_no_asiair(monkeypatch):
    rigs, _ = _stacks(monkeypatch, [])
    assert sorted(rigs) == ["aaaa1111@1231", "aaaa1111@250", "bbbb2222@1229"]
    a = rigs["aaaa1111@1231"]
    assert a["ip"] is None and a["asiair"] is None
    (h,) = a["filters"]
    assert h["filter"] == "H" and h["sky_flats"] == [{"id": "aaaa11111231H"}]
    assert h["exposure_s"] == 600.0                      # its own lights' exposure, ASIAir or not


def test_the_asiair_on_a_train_lends_its_name_and_plans(monkeypatch):
    rigs, _ = _stacks(monkeypatch, [{**RIG, "ip": "10.0.0.5"}])          # the RedCat, 250 mm
    assert rigs["aaaa1111@250"]["asiair"] == "r1" and rigs["aaaa1111@250"]["name"] == "RedCat"
    assert rigs["cccc3333@250"]["asiair"] == "r1"        # a camera with lights on that train, to plan its first flat
    assert rigs["aaaa1111@1231"]["asiair"] is None


def test_a_plan_needs_no_asiair_only_a_rig_and_a_site_the_library_knows(monkeypatch):
    """The fields are ranked for the rig's optics at an observing site the
    frames state, the most used one unless another is asked for."""
    seen = []
    monkeypatch.setattr(plans, "rank_fields", lambda focal, px, sensor, night, lon, lat, minutes:
                        seen.append((focal, lon, lat)) or [])
    _, c = _stacks(monkeypatch, [])
    assert [s["key"] for s in c.get("/api/sky_flats").get_json()["sites"]] == ["37.75,-122.42", "26.72,100.03"]
    q = "/api/sky_flats/fields?rig=bbbb2222@1229&filter=O&date=2026-12-04"
    assert c.get(q).status_code == 200 and c.get(q + "&site=26.72,100.03").status_code == 200
    assert seen == [(1229.0, -122.42, 37.75), (1229.0, 100.03, 26.72)]
    assert c.get(q + "&site=0,0").status_code == 404
    assert c.get(q.replace("bbbb2222@1229", "nobody@1")).status_code == 404
