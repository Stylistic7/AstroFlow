"""Float TIFFs are stored snapped to a quarter of their own noise: several
times smaller, the error a fourteenth of the noise, zero and NaN untouched."""
import json

import numpy as np
import pytest

from file_io.quantise import noise_per_band, quantised, snap_in_place
from file_io.tiff_file_io import _get_description, _open, read_tiff_image, write_tiff_image

SIGMA = 2e-5


def _sky(shape=(1200, 1600), sigma=SIGMA, level=0.005, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (level + rng.normal(0, sigma, shape)).astype(np.float32)


def _written(tmp_path, image, name="x.tiff", **kw):
    path = tmp_path / name
    write_tiff_image(path, image, metadata={"FILTER": "H"}, **kw)
    return path


def test_a_noisy_image_comes_back_within_a_fourteenth_of_its_noise_and_much_smaller(tmp_path):
    sky = _sky()
    lossless = _written(tmp_path, sky, "lossless.tiff", tile=(256, 256))
    path = _written(tmp_path, sky, compression="none")
    assert snap_in_place(path)
    back = read_tiff_image(path)
    assert back.dtype == np.float32 and back.shape == sky.shape
    error = (back - sky).std()
    assert 0.05 * SIGMA < error < 0.09 * SIGMA                  # step / sqrt(12) = 0.072 sigma
    assert path.stat().st_size < lossless.stat().st_size / 2.5       # 2.9x here; 4-5x on real skies
    header = json.loads(_get_description(_open(path)))
    assert header["QLEVEL"] == 4 and header["QNOISE"] == pytest.approx(SIGMA, rel=0.05)
    assert header["FILTER"] == "H"                              # what the producer wrote is kept


def test_snapping_again_changes_nothing(tmp_path):
    path = _written(tmp_path, _sky())
    snap_in_place(path)
    once = read_tiff_image(path)
    snap_in_place(path)
    assert np.abs(read_tiff_image(path) - once).max() <= 0.51 * SIGMA / 4    # never drifts by more than a step


def test_zero_stays_zero_nothing_becomes_zero_and_nan_stays_nan(tmp_path):
    sky = _sky(level=0.0)                                       # a zero-mean sky: many pixels within a step of zero
    sky[:100] = 0.0                                             # outside the footprint
    sky[200, :50] = np.nan
    faint = np.abs(sky) < SIGMA / 16
    assert faint[100:].sum() > 1000
    path = _written(tmp_path, sky)
    snap_in_place(path)
    back = read_tiff_image(path)
    assert np.all(back[:100] == 0)
    assert np.all(np.isnan(back[200, :50]))
    data = np.isfinite(sky) & (sky != 0)
    assert not np.any(back[data] == 0)                          # no hole appears in the footprint
    assert np.all(np.sign(back[data]) == np.sign(sky[data]))


@pytest.mark.parametrize("image", [
    np.full((600, 800), 0.25, np.float32),                                  # a constant
    np.tile(np.linspace(0, 1, 800, dtype=np.float32), (600, 1)),            # a ramp: no noise, only a gradient
    (np.arange(600 * 800, dtype=np.float32).reshape(600, 800) / 1e4),       # a ramp with float32's rounding in it
    np.zeros((600, 800), np.float32),                                       # nothing at all
    (np.random.default_rng(2).random((600, 800)) * 255).astype(np.uint8),   # not a float image
])
def test_an_image_without_noise_or_not_float_is_left_exactly_as_it_is(tmp_path, image):
    path = _written(tmp_path, image)
    before = path.read_bytes()
    assert quantised(_open(path)) is not None and not snap_in_place(path)
    assert path.read_bytes() == before


def test_the_step_suits_the_quietest_part_of_the_image(tmp_path):
    sky = _sky(sigma=1e-3)
    sky[:, 800:] = _sky(sigma=1e-4)[:, 800:]                    # the deep panels of a mosaic
    path = _written(tmp_path, sky)
    assert noise_per_band(_open(path))[0] == pytest.approx(1e-4, rel=0.1)
    snap_in_place(path)
    assert (read_tiff_image(path) - sky)[:, 800:].std() < 0.09 * 1e-4


def test_each_band_is_snapped_to_its_own_noise_and_an_empty_band_is_kept(tmp_path):
    rgb = np.stack([_sky(sigma=1e-3, seed=1), _sky(sigma=1e-5, seed=2), np.zeros((1200, 1600), np.float32)], axis=2)
    path = _written(tmp_path, rgb)
    noise = noise_per_band(_open(path))
    assert noise[0] == pytest.approx(1e-3, rel=0.1) and noise[1] == pytest.approx(1e-5, rel=0.1) and noise[2] == 0.0
    snap_in_place(path)
    back = read_tiff_image(path)
    assert back.shape == rgb.shape
    assert 0.05e-3 < (back[:, :, 0] - rgb[:, :, 0]).std() < 0.09e-3
    assert 0.05e-5 < (back[:, :, 1] - rgb[:, :, 1]).std() < 0.09e-5
    assert np.all(back[:, :, 2] == 0)


def test_a_flat_fill_beside_the_sky_does_not_stop_the_sky_being_snapped(tmp_path):
    sky = _sky()
    sky[:, :700] = 0.005                                        # a border filled with the pedestal
    path = _written(tmp_path, sky)
    # A patch straddling the border reads low, which only makes the step finer.
    assert 0.4 * SIGMA < noise_per_band(_open(path))[0] < 1.05 * SIGMA
    assert snap_in_place(path)
    back = read_tiff_image(path)
    assert np.all(back[:, :700] == back[0, 0]) and (back - sky)[:, 700:].std() < 0.09 * SIGMA


def test_stars_do_not_coarsen_the_step(tmp_path):
    sky = _sky()
    rng = np.random.default_rng(3)
    for y, x in zip(rng.integers(5, 1195, 800), rng.integers(5, 1595, 800)):
        sky[y - 2:y + 3, x - 2:x + 3] += 0.5
    path = _written(tmp_path, sky)
    assert noise_per_band(_open(path))[0] == pytest.approx(SIGMA, rel=0.1)


def test_a_stars_layer_is_never_made_bigger(tmp_path):
    rng = np.random.default_rng(4)
    stars = np.abs(rng.normal(0, 7e-8, (1200, 1600))).astype(np.float32)       # the residue of channel - starless
    stars[:60] = 0.0
    for y, x in zip(rng.integers(70, 1195, 400), rng.integers(5, 1595, 400)):
        stars[y - 2:y + 3, x - 2:x + 3] += rng.uniform(1e-4, 1e-2)
    path = _written(tmp_path, stars, tile=(256, 256))
    before = path.stat().st_size
    snap_in_place(path)
    assert path.stat().st_size <= before
    back = read_tiff_image(path)
    assert np.all(back[:60] == 0) and not np.any(back[60:] == 0)
    assert np.abs(back - stars).max() < 1e-7                    # whatever was done, the stars are the stars


def test_a_small_image_is_measured_whole(tmp_path):
    path = _written(tmp_path, _sky(shape=(100, 140)))
    assert noise_per_band(_open(path))[0] == pytest.approx(SIGMA, rel=0.15)
    assert snap_in_place(path)


def test_a_display_pyramid_is_snapped_at_every_level(tmp_path):
    import pyvips
    from previews.create_tile_pyramid import default_make_tile_pyramid
    sky = _sky(shape=(2048, 2048))
    source = _written(tmp_path, sky, "source.tiff")
    plain = tmp_path / "plain.tiff"
    pyvips.Image.new_from_file(str(source)).tiffsave(str(plain), tile=True, pyramid=True, compression="zstd",
                                                     tile_width=256, tile_height=256, bigtiff=True)
    pyramid = tmp_path / "pyramid.tiff"
    default_make_tile_pyramid(source, pyramid)
    assert pyramid.stat().st_size < plain.stat().st_size / 2.3
    level0 = pyvips.Image.new_from_file(str(pyramid), page=0).numpy().squeeze()
    assert 0.05 * SIGMA < (level0 - sky).std() < 0.09 * SIGMA
    level1 = pyvips.Image.new_from_file(str(pyramid), page=1).numpy().squeeze()
    assert level1.shape == (1024, 1024)
    assert abs(level1.mean() - sky.mean()) < SIGMA / 50         # the levels still average the sky


def test_publishing_snaps_a_float_tiff_unless_the_node_is_a_working_file(tmp_path):
    from products.registry import _publish
    from file_io.types import Produced
    sky = _sky()
    for quantise, expect in ((True, True), (False, False)):
        out = _written(tmp_path, sky, f".partial{quantise}.tiff", compression="none")
        final = tmp_path / f"final{quantise}.tiff"
        _publish(out, final, Produced(out), "abc123", "light", (), {}, makes_tiff=False, quantise=quantise)
        header = json.loads(_get_description(_open(final)))
        assert ("QLEVEL" in header) is expect
        assert header["CALLHASH"] == "abc123"
        assert np.array_equal(read_tiff_image(final), sky) is not expect
