"""Serving FITS masters by memory map (`file_io.fits_mmap`).

As for XISF, the guards are the load-bearing tests: the fast path reinterprets
a byte range as big-endian float32, so a scaled or integer block read that way
would be a plausible wrong picture, not an error.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from file_io.fits_mmap import can_mmap, open_vips


def _pixels(img) -> np.ndarray:
    return np.ndarray(buffer=img.write_to_memory(), dtype=np.float32, shape=(img.height, img.width))


@pytest.fixture
def mono(tmp_path):
    a = (np.arange(64 * 48, dtype=np.float32).reshape(48, 64) / 1e4)
    path = tmp_path / "master.fits"
    fits.writeto(path, a, overwrite=True)
    return path, a


def test_a_float32_plane_is_mappable(mono):
    path, _ = mono
    assert can_mmap(path) is True


def test_mapped_pixels_match_astropy(mono):
    """FITS stores big-endian; the mapping must come out as the array that was
    written, to the bit, or the viewer shows a scrambled master."""
    path, expected = mono
    img, keep = open_vips(path)
    assert (img.width, img.height) == (expected.shape[1], expected.shape[0])
    assert np.array_equal(_pixels(img), expected)
    del img, keep


def test_a_degenerate_third_axis_is_still_one_plane(tmp_path):
    a = np.arange(6 * 5, dtype=np.float32).reshape(1, 5, 6)
    path = tmp_path / "cube1.fits"
    fits.writeto(path, a, overwrite=True)
    assert can_mmap(path) is True
    img, keep = open_vips(path)
    assert np.array_equal(_pixels(img), a[0])


def test_integers_and_scaled_data_fall_back_instead_of_reading_garbage(tmp_path):
    ints = tmp_path / "ints.fits"
    fits.writeto(ints, np.arange(20, dtype=np.int16).reshape(4, 5), overwrite=True)
    assert can_mmap(ints) is False
    img, keep = open_vips(ints)
    assert np.array_equal(_pixels(img), np.arange(20, dtype=np.float32).reshape(4, 5))

    scaled = tmp_path / "scaled.fits"
    hdu = fits.PrimaryHDU(np.arange(20, dtype=np.float32).reshape(4, 5))
    hdu.header["BZERO"], hdu.header["BSCALE"] = 10.0, 2.0
    hdu.writeto(scaled, overwrite=True)
    assert can_mmap(scaled) is False
    img, keep = open_vips(scaled)
    assert np.allclose(_pixels(img), fits.getdata(scaled))


def test_a_truncated_or_foreign_file_is_not_mappable(tmp_path):
    short = tmp_path / "short.fits"
    fits.writeto(short, np.zeros((40, 40), np.float32), overwrite=True)
    short.write_bytes(short.read_bytes()[:-5000])                        # into the data block, not just its padding
    assert can_mmap(short) is False
    other = tmp_path / "x.fits"
    other.write_bytes(b"not a fits at all" * 200)
    assert can_mmap(other) is False


def test_viewable_from_master_serves_fits_directly(mono):
    from catalog.queries import viewable_from_master
    path, _ = mono
    assert viewable_from_master(path) == path


def test_fits_never_gets_a_pyramid_built(mono):
    """The 272 GB must not come back on the next run."""
    from previews.create_tile_pyramid import needs_display_pyramid
    path, _ = mono
    assert needs_display_pyramid(path) is False


def test_the_sweep_counts_no_pyramid_beside_a_mapped_master(mono):
    from cache.orphan_sweep import _siblings_of
    path, _ = mono
    assert [p.suffix for p in _siblings_of(str(path))] == [".json"]


def test_a_compressed_product_is_not_mappable_but_still_opens(tmp_path):
    from file_io.fits_file_io import write_fits_image
    path = tmp_path / "compressed.fits"
    pixels = np.random.default_rng(3).random((40, 60), np.float32)
    write_fits_image(path, pixels, {"FILTER": "H"})
    assert can_mmap(path) is False
    img, keep = open_vips(path)
    assert (img.width, img.height) == (60, 40)
    assert np.allclose(img.numpy().squeeze(), pixels, atol=0.05)     # quantised: within an eighth of the noise
