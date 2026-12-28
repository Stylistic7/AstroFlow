"""The Subframe preview merge levels raw, uncalibrated frames: each panel's
own background out, then one brightness from what its stars measured."""
from types import SimpleNamespace

import numpy as np

from mosaics.merging.oss import _blend_many, _level_previews, _without_background, preview_gain
from mosaics.placement.panel_io import write_placed_panel


def _scene(h=120, w=160):
    """A flat sky with one bright patch of nebula off-centre."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return 200.0 * np.exp(-(((xx - 40) / 12) ** 2 + ((yy - 70) / 9) ** 2))


def test_a_panel_loses_its_gradient_and_keeps_its_nebula():
    scene = _scene()
    h, w = scene.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    crop = scene + 600.0 + 0.8 * xx - 0.5 * yy + 0.004 * (xx - 80) ** 2
    mask = np.ones(crop.shape, bool)
    _without_background(crop, mask)
    assert np.abs(crop - scene).max() < 2.0


def test_no_data_stays_no_data():
    crop = _scene() + 600.0
    mask = np.ones(crop.shape, bool)
    mask[:, :30] = False
    crop[~mask] = 0
    _level_previews([crop], [mask], [None], 300.0)
    assert (crop[~mask] == 0).all() and (crop[mask] > 0).all()


def test_two_nights_of_one_field_come_out_alike():
    """The same field through a clear night and a hazy one with a brighter,
    tilted sky: levelled, the two panels show the same nebula at the same
    brightness on the same pedestal."""
    scene = _scene()
    yy, xx = np.mgrid[0:scene.shape[0], 0:scene.shape[1]].astype(np.float32)
    clear = scene + 500.0
    hazy = 0.6 * scene + 900.0 + 1.5 * xx
    masks = [np.ones(scene.shape, bool)] * 2
    crops = [clear.copy(), hazy.copy()]
    _level_previews(crops, masks, [1.0e14, 0.6e14], 300.0)
    assert np.abs(crops[0] - crops[1]).max() < 3.0
    assert abs(np.median(crops[0]) - 300.0) < 1.0
    # the brightness both are brought to is the panels' median: 0.8 of the clear night's
    assert abs((crops[0] - 300.0).max() - 0.8 * 200.0) < 3.0


def test_a_frame_without_star_measurements_is_taken_as_the_median():
    scene = _scene()
    masks = [np.ones(scene.shape, bool)] * 4
    crops = [2.0 * scene + 500.0, scene + 500.0, scene + 500.0, scene + 500.0]
    _level_previews(crops, masks, [2.0, 1.0, 1.0, None], 300.0)
    assert np.abs(crops[0] - crops[1]).max() < 3.0
    assert np.abs(crops[1] - crops[3]).max() < 1e-3


def test_one_panel_alone_is_levelled_too(tmp_path):
    scene = _scene()
    yy, xx = np.mgrid[0:scene.shape[0], 0:scene.shape[1]].astype(np.float32)
    p = tmp_path / "panel.tiff"
    write_placed_panel(p, (scene + 700.0 + xx).astype(np.float32), offset_xy=(10, 20),
                       canvas_size=(200, 180), metadata={})
    out = _blend_many([p], level_solve="preview", pedestal=300.0, gains=[None])
    assert out.shape == (180, 200)
    inside = out[20:20 + scene.shape[0], 10:10 + scene.shape[1]]
    assert np.abs(inside - (scene + 300.0)).max() < 2.0
    assert (out[:20] == 0).all()


def test_a_frames_gain_is_its_stars_scale_times_the_sky_a_pixel_covers(tmp_path):
    from metadata.star_photometry import write_star_photometry
    frame = tmp_path / "light.fit"
    frame.write_bytes(b"")
    stars = np.ones((5, 10))
    stars[:, 8] = [1.0, 2.0, 3.0, 4.0, 50.0]          # scale: the median is 3
    write_star_photometry(frame, stars, {})
    meta = SimpleNamespace(filename=frame, plate_solution=SimpleNamespace(image_scale=2.0))
    assert preview_gain(meta) == 3.0 * 4.0
    bare = tmp_path / "unsolved.fit"
    bare.write_bytes(b"")
    assert preview_gain(SimpleNamespace(filename=bare, plate_solution=SimpleNamespace(image_scale=2.0))) is None
