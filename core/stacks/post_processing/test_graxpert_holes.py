"""`calibrate_master` hands GraXpert no pixel without a value, and ships none
it invented as data. A master's defects — NaN, the exact zero Siril leaves on
its darkest pixel, specks on the edge row — are filled from their neighbours
before anything is measured. A registered frame's rotated-in corner goes into
GraXpert as median sky and comes back out as exact zero (no data, as everywhere
in the pipeline). The sidecar's `repair` section counts both, and only a repair
big enough to matter raises a concern."""
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from file_io.generic import read_image
from stacks.post_processing import graxpert_stack
from stacks.post_processing.repair import REPAIR_SECTION


def _calibrate(tmp_path, monkeypatch, pixels):
    """Run `calibrate_master` on `pixels` with photometry and the master
    analysis stubbed; returns (Produced, output pixels, concerns, what GraXpert saw)."""
    import concerns
    import graxpert_cli
    import metadata.master_analysis
    import photometry.harvest
    import photometry.solution_check
    seen = {}

    def graxpert(src, dst, **_):
        a = fits.getdata(src).astype(np.float32)
        seen.update(nan=int(np.isnan(a).sum()), zeros=int((a == 0).sum()))
        fits.writeto(dst, np.full_like(a, np.nan) if seen["nan"] else a - np.median(a))

    monkeypatch.setattr(graxpert_cli, "run_background_extraction", graxpert)
    monkeypatch.setattr(photometry.harvest, "spfc_scale",
                        lambda *a, **k: (float(graxpert_stack._SPFC_REFERENCE_SCALE), 100, 0.01))
    monkeypatch.setattr(photometry.solution_check, "check_solution",
                        lambda *a: SimpleNamespace(ok=True))
    monkeypatch.setattr(metadata.master_analysis, "measure_master", lambda *a, **k: {"noise_px": 1.0})
    warned = []
    monkeypatch.setattr(concerns, "warn", lambda title, *a, **k: warned.append((title, k)))

    src = tmp_path / "master.fits"
    fits.writeto(src, pixels, fits.Header({"FILTER": "Ha"}))
    wcs = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 304.0, "CRVAL2": 38.7,
           "CRPIX1": 64.0, "CRPIX2": 64.0, "CDELT1": -0.001, "CDELT2": 0.001}
    master = SimpleNamespace(filename=str(src), plate_solution=SimpleNamespace(header=wcs),
                             stable_hash="ab12cd34ef56ab78", master_integration_s=3600.0)
    config = SimpleNamespace(development_settings=SimpleNamespace(mock_pixinsight=False),
                             background_extraction=True, background_pedestal=0.005)
    out = tmp_path / "out.fits"
    produced = graxpert_stack.calibrate_master(master, "Ha", "stack ab12", config, out)
    return produced, np.asarray(read_image(out), np.float32).squeeze(), warned, seen


def _sky():
    rng = np.random.default_rng(0)
    return (0.01 + 0.001 * rng.standard_normal((128, 128))).astype(np.float32)


def test_defects_are_repaired_and_the_corner_stays_no_data(tmp_path, monkeypatch):
    pixels = _sky()
    corner = np.zeros(pixels.shape, bool)
    for y in range(24):
        corner[y, :24 - y] = True
    pixels[corner] = 0
    pixels[70, 90] = 0            # Siril's -output_norm minimum
    pixels[30, 40] = np.nan
    pixels[0, 50:53] = np.nan     # specks on the edge row

    produced, result, warned, seen = _calibrate(tmp_path, monkeypatch, pixels)

    assert seen == {"nan": 0, "zeros": 0}                     # GraXpert saw a whole picture
    assert np.isfinite(result).all()
    assert np.array_equal(result == 0, corner)                 # no data in, no data out
    for y, x in ((70, 90), (30, 40), (0, 50), (0, 51), (0, 52)):
        assert abs(result[y, x] - 0.005) < 0.004                # repaired pixels sit at the pedestal's sky
    assert produced.sections[REPAIR_SECTION] == {
        "nonfinite_px": 4, "zero_px": int(corner.sum()) + 1, "repaired_px": 5, "repaired_regions": 3,
        "largest_repaired_px": 3, "nodata_px": int(corner.sum()), "nodata_regions": 1}
    assert warned == []


def test_a_large_repair_raises_a_concern(tmp_path, monkeypatch):
    pixels = _sky()
    pixels[40:50, 40:50] = 0
    produced, result, warned, _ = _calibrate(tmp_path, monkeypatch, pixels)
    assert not (result == 0).any()
    assert [w[0] for w in warned] == ["Repaired pixels"]
    assert warned[0][1]["repaired_px"] == 100 and warned[0][1]["largest_repaired_px"] == 100
    assert produced.sections[REPAIR_SECTION]["repaired_px"] == 100
