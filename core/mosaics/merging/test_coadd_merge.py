"""The proper-coadd merge: a channel's PSF width, two placed panels of
different depth coadded on a canvas, and the stars layer under the
starless footprints."""
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from file_io.tiff_file_io import read_tiff_image
from mosaics.merging import coadd
from mosaics.placement.panel_io import write_placed_panel
from testing.shared_masters import solved_master_metadata


def _body(node):
    """The node's bare function: no Ray, no profile record, no cache."""
    f = node._function
    while hasattr(f, "__wrapped__"):
        f = f.__wrapped__
    return f


def _star(shape, cy, cx, sigma, amp):
    y, x = np.mgrid[:shape[0], :shape[1]]
    return amp * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


def test_channel_psf_measures_the_width_on_the_sky(tmp_path):
    rng = np.random.default_rng(0)
    shape = (300, 400)
    img = np.full(shape, 0.005, np.float32) + rng.normal(0, 2e-5, shape).astype(np.float32)
    for _ in range(60):
        img += _star(shape, rng.uniform(10, 290), rng.uniform(10, 390), 1.6, rng.uniform(0.02, 0.2)).astype(np.float32)
    fits.writeto(tmp_path / "c.fits", img, overwrite=True)
    meta = solved_master_metadata(tmp_path / "c.fits", nx=400, ny=300, scale=2.0)
    w = _body(coadd.channel_psf)(meta)
    assert abs(w.pixel_arcsec - 2.0) < 1e-9
    assert abs(w.fwhm_arcsec - 1.6 * 2.3548 * 2.0) < 0.15 * 1.6 * 2.3548 * 2.0


def _two_panels(tmp_path, rng):
    canvas = (120, 200)
    deep = (0.005 + rng.normal(0, 1e-4, (120, 120))).astype(np.float32)
    shallow = (0.005 + rng.normal(0, 4e-4, (120, 120))).astype(np.float32)
    write_placed_panel(tmp_path / "a.tiff", deep, (0, 0), (canvas[1], canvas[0]))
    write_placed_panel(tmp_path / "b.tiff", shallow, (80, 0), (canvas[1], canvas[0]))
    metas = [solved_master_metadata(tmp_path / "a.tiff", stable_hash="a" * 16, call_hash="a" * 16),
             solved_master_metadata(tmp_path / "b.tiff", stable_hash="b" * 16, call_hash="b" * 16)]
    widths = [coadd.PsfWidth(fwhm_arcsec=3.0, pixel_arcsec=2.0), coadd.PsfWidth(fwhm_arcsec=3.0, pixel_arcsec=2.0)]
    return canvas, metas, widths


VIEW = SimpleNamespace(resolution=np.radians(2.0 / 3600))


def test_starless_panels_coadd_by_depth(tmp_path):
    canvas, metas, widths = _two_panels(tmp_path, np.random.default_rng(1))
    produced = coadd._coadd_layer(tmp_path / "merged.tiff", "H", VIEW, [*metas, *widths], "starless")
    merged = read_tiff_image(tmp_path / "merged.tiff")
    assert merged.shape == canvas
    assert (merged[:, :200] > 0).all()                                   # covered everywhere
    assert np.std(merged[:, 10:70]) < 1.3e-4                            # the deep panel alone
    assert 3e-4 < np.std(merged[:, 130:190]) < 5e-4                     # the shallow panel alone
    assert np.std(merged[:, 85:115]) < 1.3e-4                           # the overlap: the deep panel dominates
    assert abs(np.mean(merged[:, 10:70]) - np.mean(merged[:, 130:190])) < 5e-5   # one level across the seam
    assert abs(np.mean(merged) - 0.005) < 5e-4                          # on the house pedestal (lower-quantile sky)
    panels = produced.sections["coadd"]["panels"]
    assert panels[0]["weight"] > 10 * panels[1]["weight"]
    assert produced.sections["panel_count"] == 2
    assert 2.5 < produced.sections["coadd"]["psf_fwhm_arcsec"] < 4.5


def test_stars_layer_takes_the_starless_footprints(tmp_path):
    canvas, metas, widths = _two_panels(tmp_path, np.random.default_rng(2))
    a = (_star((120, 120), 60, 100, 1.3, 0.1) + _star((120, 120), 60, 20, 1.3, 0.1)).astype(np.float32)
    b = _star((120, 120), 60, 20, 1.3, 0.1).astype(np.float32)        # canvas (60, 100): the same star as a's first
    write_placed_panel(tmp_path / "a_stars.tiff", a, (0, 0), (canvas[1], canvas[0]))
    write_placed_panel(tmp_path / "b_stars.tiff", b, (80, 0), (canvas[1], canvas[0]))
    stars = [solved_master_metadata(tmp_path / "a_stars.tiff", stable_hash="c" * 16),
             solved_master_metadata(tmp_path / "b_stars.tiff", stable_hash="d" * 16)]
    coadd._coadd_layer(tmp_path / "stars.tiff", "H", VIEW, [*metas, *stars, *widths], "stars")
    merged = read_tiff_image(tmp_path / "stars.tiff")
    assert abs(merged[60, 100] - 0.1) < 0.01                            # in both panels: the star as it is
    assert abs(merged[60, 20] - 0.1) < 0.01                             # in one panel's footprint only
    assert merged[30, 150] < 1e-9 and merged[100, 60] < 1e-9             # zero between stars (to FFT round-off), not NaN
    assert (merged >= 0).all()


def test_a_coarser_panel_is_put_on_the_canvas_flux_scale(tmp_path):
    """Masters are flux-calibrated per pixel, so a panel with 4" pixels on a
    2" canvas carries four times the counts per pixel of the same nebula;
    the coadd divides them out, and the level solve sees comparable
    panels. A panel's own region shows the nebula at the canvas scale."""
    rng = np.random.default_rng(3)
    canvas = (120, 200)
    fine = (0.005 + 0.001 + rng.normal(0, 1e-4, (120, 120))).astype(np.float32)              # nebula 0.001 per 2" pixel
    coarse = (0.005 + 0.004 + rng.normal(0, 4e-4, (120, 120))).astype(np.float32)            # the same nebula per 4" pixel
    write_placed_panel(tmp_path / "a.tiff", fine, (0, 0), (canvas[1], canvas[0]))
    write_placed_panel(tmp_path / "b.tiff", coarse, (80, 0), (canvas[1], canvas[0]))
    metas = [solved_master_metadata(tmp_path / "a.tiff", stable_hash="a" * 16, call_hash="a" * 16),
             solved_master_metadata(tmp_path / "b.tiff", stable_hash="b" * 16, call_hash="b" * 16)]
    widths = [coadd.PsfWidth(fwhm_arcsec=3.0, pixel_arcsec=2.0), coadd.PsfWidth(fwhm_arcsec=6.0, pixel_arcsec=4.0)]
    produced = coadd._coadd_layer(tmp_path / "merged.tiff", "H", VIEW, [*metas, *widths], "starless")
    merged = read_tiff_image(tmp_path / "merged.tiff")
    own, theirs, both = merged[:, 10:70], merged[:, 130:190], merged[:, 85:115]
    assert abs(np.mean(theirs) - np.mean(own)) < 5e-5                  # one nebula level across the canvas
    assert abs(np.mean(both) - np.mean(own)) < 5e-5
    assert 0.8e-4 < np.std(theirs) < 1.2e-4                             # 4e-4 per 4" pixel is 1e-4 per 2" cell
    panels = produced.sections["coadd"]["panels"]
    assert panels[0]["gain"] == 1.0 and abs(panels[1]["gain"] - 0.25) < 1e-9
    assert abs(panels[1]["weight"] / panels[0]["weight"] - 1.0) < 0.3    # equal depth per canvas cell
