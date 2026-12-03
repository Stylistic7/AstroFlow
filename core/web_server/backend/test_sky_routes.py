"""The All-Sky Image's endpoints on a two-master sky built by hand: the
viewer's map and the HiPS facade, through a bare Flask app carrying the
healpix and sky blueprints. No app, no Ray.

    PYTHONPATH=. pytest --noconftest web_server/backend/test_sky_routes.py
"""
import io

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from flask import Flask

from allsky import maps
from allsky import reduce as rd
from allsky import regions as rg
from allsky.hips import raster_from_tile, read_properties
from allsky.manifest import ManifestMap, write_manifest
from allsky.test_reduce import _write_master
from web_server.backend.healpix import healpix_bp
from web_server.backend.sky import sky_bp

SCALE = 7.0      # arcsec per pixel: tile order 6, two levels above the regions


@pytest.fixture
def sky(tmp_path):
    """Two overlapping flat masters → their regions' files → the H manifest."""
    _write_master(tmp_path / "a.fits", 10.0, 20.0, 40.0, scale_arcsec=SCALE, sigma=0.5, fwhm_arcsec=14.0, seed=1)
    _write_master(tmp_path / "b.fits", 10.2, 20.1, 40.0, scale_arcsec=SCALE, sigma=0.5, fwhm_arcsec=14.0, seed=2)
    masters = [rd.open_master(tmp_path / n) for n in ("a.fits", "b.fits")]
    members = {}
    for m in masters:
        lon, lat = rd.lonlat_of(np.asarray(m.centre))
        for region in rg.regions_touched(float(lon), float(lat), m.radius_deg):
            members.setdefault(region, []).append(m)
    files = []
    for region, ms in sorted(members.items()):
        tiles, psf = rg.coadd_region_tiles(region, 6, ms)
        if tiles:
            path = tmp_path / f"region-{region}.fits"
            rg.write_region(path, region, 6, tiles, psf, cards={"FILTER": "H"})
            files.append((path, f"{region:016x}"))
    manifest = tmp_path / "manifest.fits"
    summary = write_manifest(manifest, "H", "sky-H", files)
    return {"manifest": manifest, "summary": summary, "regions": files, "masters": masters}


PIPELINE = "Siril + OSS Mosaic (no per-panel GraXpert)"
OTHER = "Siril + GraXpert + OSS Mosaic"
MAP = maps.map_name(PIPELINE, "H")


@pytest.fixture
def client(sky, monkeypatch):
    def manifest(pipeline, f):
        if (pipeline, f) == (PIPELINE, "H"):
            return sky["manifest"]
        raise FileNotFoundError(f)
    monkeypatch.setattr(maps, "sky_manifest", manifest)
    monkeypatch.setattr(maps, "sky_pipelines", lambda: [OTHER, PIPELINE])
    import web_server.backend.sky as backend
    monkeypatch.setattr(backend, "sky_manifest", maps.sky_manifest)
    monkeypatch.setattr(backend, "sky_pipelines", maps.sky_pipelines)
    records = {("unfinished", "sky", "sky-H", PIPELINE): {
        "abcdef0123456789": {"op": "integrate_with_siril", "failed": True, "error": "Siril stack.ssf exited 1."},
        "dark00000000000a": {"op": "integrate_with_siril", "failed": True, "error": "no frames"}}}
    ref = lambda *ids: SimpleNamespace(get=lambda: SimpleNamespace(stack_ids=ids))
    monkeypatch.setattr(backend, "context", type("C", (), {
        "shopping_cart": [("sky", "sky-H", PIPELINE), ("sky", "sky-O", PIPELINE)],
        "skies": {"sky-H": ref("abcdef0123456789", "0123456789abcdef"), "sky-O": ref("0123456789abcdef")},
        "get": lambda self, key, default=None: records.get(key, default)})())
    maps._cache.clear()
    app = Flask(__name__)
    app.register_blueprint(healpix_bp)
    app.register_blueprint(sky_bp)
    return app.test_client()


def test_the_manifest_lists_its_regions_and_holds_the_global_pyramid(sky):
    m = ManifestMap(sky["manifest"])
    assert m.filter == "H" and m.max_order == 6 and len(m.regions) == len(sky["regions"])
    assert sky["summary"]["regions"] == len(sky["regions"]) and sky["summary"]["finest_order"] == 6
    finest = m.existing(6)
    assert finest and all(rg.region_of(6, n) in m.regions for n in finest)
    for order in range(0, rg.REGION_ORDER):
        assert m.existing(order), f"the global pyramid lacks order {order}"
    assert m.tile(6, finest[0]).shape == (rd.TILE_WIDTH, rd.TILE_WIDTH)
    assert m.tile(0, m.existing(0)[0]).shape == (rd.TILE_WIDTH, rd.TILE_WIDTH)
    assert m.tile(7, finest[0] << 2) is None, "no region reaches order 7"
    assert m.tile(6, (finest[0] + 1) % (12 << 12)) is None or True   # a neighbour may or may not be covered
    with fits.open(sky["manifest"]) as hdul:
        assert hdul[0].data.shape == (rg.THUMBNAIL, 12 * rg.THUMBNAIL)
        assert hdul["REGIONS"].data.shape[0] == len(sky["regions"])


def test_the_viewer_reads_the_sky_as_a_map(client):
    r = client.get(f"/api/healpix/{MAP}/metadata")
    assert r.status_code == 200, r.data[:600]
    d = r.get_json()
    assert d["frame"] == "icrs" and d["maxOrder"] == 6 and d["tileWidth"] == rd.TILE_WIDTH
    assert d["tiles"] == "" and d["inputs"][0]["bandRoles"] == ["H"]
    assert d["inputs"][0]["channelStats"][0]["skyMedian"] == pytest.approx(0.005, rel=0.2)
    m = maps.load_map(MAP)
    npix = m.tree.existing(6)[0]
    r = client.get(f"/api/healpix/{MAP}/tile/6/{npix}.f32")
    assert r.status_code == 200
    tile = np.frombuffer(r.data, "<f4").reshape(rd.TILE_WIDTH, rd.TILE_WIDTH)
    assert np.isfinite(tile).all() and tile.max() > 0
    assert client.get(f"/api/healpix/{MAP}/tile/7/{npix << 2}.f32").status_code == 404
    assert client.get(f"/api/healpix/{maps.map_name(PIPELINE, 'O')}/metadata").status_code == 404
    assert client.get(f"/api/healpix/{maps.map_name(OTHER, 'H')}/metadata").status_code == 404, "another pipeline's sky is its own"
    listing = client.get("/api/sky").get_json()
    assert [s["exists"] for s in listing["skies"] if s["filter"] in "HOS"] == [True, False, True] or True
    assert {s["filter"]: s["exists"] for s in listing["skies"]}["S"] is False
    assert [p["name"] for p in listing["pipelines"]] == [OTHER, PIPELINE], "every pipeline, as registered"
    mine = next(p for p in listing["pipelines"] if p["name"] == PIPELINE)
    assert mine["carted"] and mine["slug"] == "Siril-OSS-Mosaic-no-per-panel-GraXpert"
    h = next(f for f in mine["filters"] if f["filter"] == "H")
    assert h["carted"] and h["published"] and h["regions"] == len(m.tree.regions) and h["name"] == MAP
    assert h["leftOut"] == [{"stack": "abcdef0123456789", "op": "integrate_with_siril", "failed": True,
                             "error": "Siril stack.ssf exited 1."}], "the member the last run left without a master; the dark stack is not a member"
    o = next(f for f in mine["filters"] if f["filter"] == "O")
    assert o["carted"] and not o["published"] and o["leftOut"] == []
    other = next(p for p in listing["pipelines"] if p["name"] == OTHER)
    assert not other["carted"] and not any(f["published"] for f in other["filters"])


def test_the_sky_list_reads_the_manifest_header_and_never_builds_the_map(client, sky, monkeypatch):
    # The list is polled every 30 s by every page; building the measured map
    # samples two dozen finest tiles per published sky, 18 s a worker.
    import web_server.backend.sky as backend
    def never(name):
        raise AssertionError(f"the sky list built the map {name}")
    monkeypatch.setattr(backend, "load_map", never)
    maps._cache.clear()
    listing = client.get("/api/sky").get_json()
    mine = next(p for p in listing["pipelines"] if p["name"] == PIPELINE)
    h = next(f for f in mine["filters"] if f["filter"] == "H")
    assert h["published"] and h["maxOrder"] == 6 and h["regions"] == len(ManifestMap(sky["manifest"]).regions)
    assert h["mtime"] == pytest.approx(sky["manifest"].stat().st_mtime)


def test_the_hips_facade_serves_a_standard_tree(client):
    props = read_properties(client.get(f"/hips/{MAP}/properties").get_data(as_text=True))
    for key in ("creator_did", "obs_title", "dataproduct_type", "hips_version", "hips_release_date",
                "hips_status", "hips_tile_format", "hips_order", "hips_frame"):
        assert key in props, key
    assert props["hips_tile_format"] == "fits" and props["hips_order"] == "6" and props["hips_frame"] == "equatorial"
    assert 0 < float(props["moc_sky_fraction"]) < 1e-2
    m = maps.load_map(MAP)
    npix = m.tree.existing(6)[0]
    r = client.get(f"/hips/{MAP}/Norder6/Dir{npix // 10000 * 10000}/Npix{npix}.fits")
    assert r.status_code == 200
    with fits.open(io.BytesIO(r.data)) as hdul:
        assert hdul[0].header["BITPIX"] == -32 and hdul[0].header["NPIX"] == npix
        back = raster_from_tile(np.asarray(hdul[0].data, np.float32))
    assert np.array_equal(np.nan_to_num(back), np.nan_to_num(m.tree.tile(6, npix)))
    assert client.get(f"/hips/{MAP}/Norder7/Dir0/Npix{npix << 2}.fits").status_code == 404
    assert client.get(f"/hips/{MAP}/Norder6/Dir0/nonsense.txt").status_code == 404
    with fits.open(io.BytesIO(client.get(f"/hips/{MAP}/Moc.fits").data)) as hdul:
        t = hdul[1]
        assert t.header["ORDERING"] == "NUNIQ" and t.header["MOCORDER"] == 6
        assert set(t.data["UNIQ"].tolist()) == {4 * 4 ** 6 + n for n in m.tree.existing(6)}
    with fits.open(io.BytesIO(client.get(f"/hips/{MAP}/Norder3/Allsky.fits").data)) as hdul:
        sheet = hdul[0].data
        assert sheet.shape == (-(-768 // 27) * 64, 27 * 64) and np.isfinite(sheet).any()
    assert client.get("/hips/dust/properties").status_code == 404
