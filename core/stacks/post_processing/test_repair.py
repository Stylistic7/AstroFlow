"""`repair_nodata`: pixels with no value are filled from their neighbours;
the rotated-in corners of a registered frame stay no data; a master that is
mostly holes is refused."""
import numpy as np
import pytest

from stacks.post_processing.repair import (
    NODATA_MIN_PX, REFUSE_FRACTION, repair_nodata,
)


def _sky(shape=(256, 256), seed=0):
    rng = np.random.default_rng(seed)
    return (0.01 + 0.001 * rng.standard_normal(shape)).astype(np.float32)


def _corner(img, n=24):
    """A rotated-in corner: zeros in the top-left triangle, `n` px a side."""
    for y in range(n):
        img[y, :n - y] = 0
    return (n * (n + 1)) // 2


def test_a_clean_master_passes_through_untouched():
    img = _sky()
    out, nodata, report = repair_nodata(img)
    assert np.array_equal(out, img) and not nodata.any()
    assert report == {"nonfinite_px": 0, "zero_px": 0, "negative_px": 0, "repaired_px": 0,
                      "repaired_regions": 0, "largest_repaired_px": 0, "nodata_px": 0, "nodata_regions": 0}


def test_a_lone_zero_and_a_nan_are_filled_from_their_neighbours():
    img = _sky()
    img[30, 40] = 0          # Siril's -output_norm minimum
    img[60, 10] = np.nan
    before = img.copy()
    out, nodata, report = repair_nodata(img)
    assert np.array_equal(np.isnan(before), np.isnan(img))   # the input is left alone
    assert np.isfinite(out).all() and not (out == 0).any() and not nodata.any()
    for y, x in ((30, 40), (60, 10)):
        ring = np.delete(before[y - 2:y + 3, x - 2:x + 3].ravel(), 12)
        assert abs(out[y, x] - np.median(ring)) < 1e-6
    assert report["repaired_px"] == 2 and report["repaired_regions"] == 2
    assert report["largest_repaired_px"] == 1 and report["nodata_px"] == 0
    assert report["zero_px"] == 1 and report["nonfinite_px"] == 1


def test_specks_and_lines_on_the_edge_are_defects_not_no_data():
    img = _sky()
    img[0, 50:53] = np.nan       # three NaN on the top row
    img[:, 70] = 0               # a dead column, edge to edge, 1 px wide
    out, nodata, report = repair_nodata(img)
    assert np.isfinite(out).all() and not (out == 0).any() and not nodata.any()
    assert report["repaired_px"] == 3 + img.shape[0]
    assert abs(float(np.median(out[:, 70])) - 0.01) < 0.001


def test_a_rotated_in_corner_stays_no_data():
    img = _sky()
    n = _corner(img)
    assert n >= NODATA_MIN_PX
    img[30, 40] = 0
    out, nodata, report = repair_nodata(img)
    assert nodata.sum() == n and (out[nodata] == 0).all()
    assert out[30, 40] != 0 and not (out[~nodata] == 0).any()
    assert report["nodata_px"] == n and report["nodata_regions"] == 1
    assert report["repaired_px"] == 1


def test_a_patch_is_filled_everywhere_including_its_middle():
    img = _sky()
    img[40:52, 40:52] = 0        # 12x12: the middle is beyond any 5x5 window
    out, nodata, report = repair_nodata(img)
    assert np.isfinite(out).all() and not (out == 0).any()
    patch = out[40:52, 40:52]
    assert 0.007 < patch.min() and patch.max() < 0.013
    assert report["repaired_px"] == 144 and report["largest_repaired_px"] == 144


def test_a_master_that_is_mostly_holes_is_refused():
    img = _sky()
    side = int(np.sqrt(REFUSE_FRACTION * img.size)) + 2
    img[10:10 + side, 10:10 + side] = 0
    with pytest.raises(ValueError, match="broken, not blemished"):
        repair_nodata(img)


def test_pixels_below_zero_are_filled_like_zeros():
    img = _sky()
    img[0, 0], img[4, 4], img[9, 9] = -3e-5, -0.02, 1.19
    out, nodata, report = repair_nodata(img)
    assert out.min() > 0 and out[9, 9] == np.float32(1.19)           # above 1 is a value
    assert not nodata.any()
    assert (report["negative_px"], report["repaired_px"], report["repaired_regions"]) == (2, 2, 2)
    assert abs(out[4, 4] - 0.01) < 0.005                              # the neighbours' sky


def test_fill_invalid_fills_only_what_is_not_a_value():
    """What rc-astro is handed: NaN and sub-zero pixels filled from their
    neighbours; exact zeros left as they are (no data, or a lone zero the
    caller keeps), everything else untouched."""
    from stacks.post_processing.repair import fill_invalid
    img = np.full((9, 9), 0.5, np.float32)
    img[2, 2] = -0.000002
    img[6, 6] = np.nan
    img[4, 4] = 0.0
    out = fill_invalid(img)
    assert out[2, 2] == 0.5 and out[6, 6] == 0.5 and out[4, 4] == 0.0
    assert np.isfinite(out).all() and out.min() >= 0
    assert fill_invalid(np.full((3, 3), 0.1, np.float32)).min() == np.float32(0.1)
