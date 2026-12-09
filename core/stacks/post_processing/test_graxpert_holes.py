"""`calibrate_master` hands GraXpert no pixel without a value, and ships none
it invented as data. A master's defects — NaN, the exact zero Siril leaves on
its darkest pixel, specks on the edge row — are filled from their neighbours
before anything is measured. A registered frame's rotated-in corner goes into
GraXpert as median sky and comes back out as exact zero (no data, as everywhere
in the pipeline). The sidecar's `repair` section counts both, and only a repair
big enough to matter raises a concern."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from file_io.generic import read_image
from stacks.post_processing import graxpert_stack
from stacks.post_processing.repair import REPAIR_SECTION


def _calibrate(tmp_path, monkeypatch, pixels, gain=1.0, rescale=False):
    """Run `calibrate_master` on `pixels` with photometry and the master
    analysis stubbed; returns (Produced, output pixels, concerns, what GraXpert saw).
    `gain` is what SPFC reports; `rescale=True` makes the stand-in GraXpert do
    what the real one does to an image with a pixel outside [0, 1]."""
    import concerns
    import graxpert_cli
    import metadata.master_analysis
    import photometry.harvest
    import photometry.solution_check
    seen = {}

    def graxpert(src, dst, **_):
        a = fits.getdata(src).astype(np.float32)
        seen.update(nan=int(np.isnan(a).sum()), zeros=int((a == 0).sum()),
                    min=float(a.min()), max=float(a.max()))
        if rescale:
            a = (a - a.min()) / (a.max() - a.min())
        fits.writeto(dst, np.full_like(a, np.nan) if seen["nan"] else a - np.median(a))

    monkeypatch.setattr(graxpert_cli, "run_background_extraction", graxpert)
    monkeypatch.setattr(photometry.harvest, "spfc_scale",
                        lambda *a, **k: (float(graxpert_stack._SPFC_REFERENCE_SCALE) / gain, 100, 0.01))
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

    assert (seen["nan"], seen["zeros"]) == (0, 0)             # GraXpert saw a whole picture
    assert np.isfinite(result).all()
    assert np.array_equal(result == 0, corner)                 # no data in, no data out
    for y, x in ((70, 90), (30, 40), (0, 50), (0, 51), (0, 52)):
        assert abs(result[y, x] - 0.005) < 0.004                # repaired pixels sit at the pedestal's sky
    assert produced.sections[REPAIR_SECTION] == {
        "nonfinite_px": 4, "zero_px": int(corner.sum()) + 1, "negative_px": 0, "repaired_px": 5,
        "repaired_regions": 3, "largest_repaired_px": 3, "nodata_px": int(corner.sum()), "nodata_regions": 1}
    assert warned == []


def test_a_large_repair_raises_a_concern(tmp_path, monkeypatch):
    pixels = _sky()
    pixels[40:50, 40:50] = 0
    produced, result, warned, _ = _calibrate(tmp_path, monkeypatch, pixels)
    assert not (result == 0).any()
    assert [w[0] for w in warned] == ["Repaired pixels"]
    assert warned[0][1]["repaired_px"] == 100 and warned[0][1]["largest_repaired_px"] == 100
    assert produced.sections[REPAIR_SECTION]["repaired_px"] == 100


def test_pixels_below_zero_are_repaired_and_a_core_above_one_reaches_graxpert_scaled(tmp_path, monkeypatch):
    """A cold pixel at -0.01, a near-zero value dithered under by compression,
    and a saturated core a flat gain lifted to 1.19: the negatives are filled
    from their neighbours like any pixel without a value, the core is real and
    reaches GraXpert scaled under 1 — its loader rescales the whole image on
    one pixel outside [0, 1] (2026-12-09)."""
    pixels = _sky()
    pixels[10, 10] = -0.0108
    pixels[11, 10] = -5e-6
    pixels[60:62, 60:62] = 1.19
    produced, result, warned, seen = _calibrate(tmp_path, monkeypatch, pixels)
    assert seen["min"] >= 0.0 and seen["max"] <= 1.0
    rep = produced.sections[REPAIR_SECTION]
    assert (rep["negative_px"], rep["repaired_px"]) == (2, 2)
    for y, x in ((10, 10), (11, 10)):
        assert abs(result[y, x] - 0.005) < 0.004                 # repaired pixels sit at the pedestal's sky
    assert abs((result[60, 60] - np.median(result)) - (1.19 - 0.01)) < 0.02   # scaled back, gain 1
    assert produced.sections["spfc_calibration"]["handoff"] == graxpert_stack.GRAXPERT_HANDOFF
    assert warned == []


def test_a_negative_region_is_a_repair_with_a_concern_not_a_refusal(tmp_path, monkeypatch):
    pixels = _sky()
    pixels[40:50, 40:50] = -0.02
    produced, result, warned, _ = _calibrate(tmp_path, monkeypatch, pixels)
    assert not (result < 0).any()
    assert [w[0] for w in warned] == ["Repaired pixels"]
    assert produced.sections[REPAIR_SECTION]["negative_px"] == 100


def test_a_gain_above_one_reaches_graxpert_inside_the_unit_interval(tmp_path, monkeypatch):
    """A gain of 2.5 lifts a saturated core to 2.5; GraXpert is handed the
    image scaled into [0, 1] and its answer is scaled back, so the gain the
    certificate records is the gain the pixels carry."""
    pixels = _sky()
    pixels[64, 64] = 1.0
    produced, result, warned, seen = _calibrate(tmp_path, monkeypatch, pixels, gain=2.5)
    assert seen["max"] <= 1.0
    # pedestal-pinned sky plus the gained star above it: (1.0 - 0.01) * 2.5 above the sky
    assert abs((result[64, 64] - np.median(result)) - 2.5 * 0.99) < 0.02
    assert warned == []


def test_graxpert_rescaling_the_image_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="GraXpert rescaled"):
        _calibrate(tmp_path, monkeypatch, _sky(), gain=0.1, rescale=True)
