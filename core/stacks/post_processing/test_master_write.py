"""post_stack_calibrate writes FITS: the master's descriptive keywords carried
over, its container and WCS cards left behind, the pixels swapped in — from
a FITS master (Siril's) and from an XISF one (PixInsight's, a shared folder's)."""
from pathlib import Path

import numpy as np
from astropy.io import fits

from file_io.fits_file_io import image_hdu, is_compressed
from file_io.generic import read_header, read_image
from file_io.xisf_file_io import write_xisf_image
from stacks.post_processing.graxpert_stack import _write_master_like

_KEYWORDS = {"FILTER": "OIII", "STBLHASH": "1234567890123456", "STACKCNT": 3,
             "CTYPE1": "RA---TAN-SIP", "CRPIX1": 2.0, "A_ORDER": 2}


def _check(out: Path, pixels: np.ndarray) -> None:
    assert np.array_equal(np.asarray(read_image(out), np.float32).squeeze(), pixels)
    h = read_header(out)
    assert h["FILTER"] == "OIII" and str(h["STBLHASH"]) == "1234567890123456" and h["STACKCNT"] == 3
    assert "CTYPE1" not in h and "CRPIX1" not in h and "A_ORDER" not in h
    assert is_compressed(out)
    with fits.open(out) as hdul:
        assert image_hdu(hdul).header["BITPIX"] == -32


def test_a_fits_master_keeps_its_keywords(tmp_path):
    src = tmp_path / "master.fit"
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4)
    fits.writeto(src, (pixels * 1000).astype(np.int16), fits.Header({**_KEYWORDS, "BZERO": 32768}))
    _write_master_like(src, tmp_path / "out.fits", pixels * 2)
    _check(tmp_path / "out.fits", pixels * 2)
    assert "BZERO" not in read_header(tmp_path / "out.fits")


def test_an_xisf_master_becomes_fits(tmp_path):
    src = tmp_path / "master.xisf"
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_xisf_image(src, pixels[..., None], _KEYWORDS)
    _write_master_like(src, tmp_path / "out.fits", pixels * 2)
    _check(tmp_path / "out.fits", pixels * 2)


def test_mock_mode_carries_the_pixels_through(tmp_path):
    src = tmp_path / "master.fits"
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4)
    fits.writeto(src, pixels, fits.Header(_KEYWORDS))
    _write_master_like(src, tmp_path / "out.fits", None)
    _check(tmp_path / "out.fits", pixels)


def test_a_tool_bound_copy_is_plain(tmp_path):
    src = tmp_path / "master.fits"
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4)
    fits.writeto(src, pixels, fits.Header(_KEYWORDS))
    _write_master_like(src, tmp_path / "plain.fits", pixels, compress=False)
    with fits.open(tmp_path / "plain.fits") as hdul:
        assert len(hdul) == 1 and np.array_equal(hdul[0].data, pixels) and hdul[0].header["FILTER"] == "OIII"


def test_a_shape_change_is_refused(tmp_path):
    src = tmp_path / "master.fits"
    fits.writeto(src, np.zeros((3, 4), np.float32), fits.Header(_KEYWORDS))
    import pytest
    with pytest.raises(ValueError, match="changed the image shape"):
        _write_master_like(src, tmp_path / "out.fits", np.zeros((4, 4), np.float32))
