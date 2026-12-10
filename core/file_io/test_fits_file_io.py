"""The FITS module: a product round-trips within the quantisation step (a
quarter of the noise, so an error of at most an eighth), exact zeros and
noiseless tiles come back exact, readers address the image HDU of a plain or a
compressed file alike, and a plain copy is what a primary-HDU-only tool gets."""
import numpy as np
import pytest
from astropy.io import fits

from file_io import fits_file_io as ff

_HEADER = {"FILTER": "OIII", "STBLHASH": "1234567890123456", "STACKCNT": 3, "EXPTIME": 300.0,
           "CTYPE1": "RA---TAN-SIP", "BZERO": 32768, "NAXIS": 2, "SIMPLE": True, "NOTHING": None}


def _smooth(shape=(150, 97), seed=0):
    rng = np.random.default_rng(seed)
    return (0.005 + 4e-6 * rng.standard_normal(shape)).astype(np.float32)


def _sigma(a):
    valid = a[a != 0]
    return 1.4826 * float(np.median(np.abs(valid - np.median(valid))))


@pytest.mark.parametrize("pixels", [_smooth(), np.random.default_rng(1).random((70, 130), np.float32)])
def test_a_noisy_image_round_trips_within_the_quantisation_step(tmp_path, pixels):
    pixels = pixels.copy()
    pixels[10:20, 30:45] = 0                          # no data stays no data
    out = tmp_path / "x.fits"
    ff.write_fits_image(out, pixels, _HEADER)
    with fits.open(out) as h:
        assert len(h) == 2 and isinstance(h[1], fits.CompImageHDU) and h[1].compression_type == "RICE_1"
    back = ff.read_fits_image(out)
    assert back.dtype == np.float32 and ff.is_compressed(out)
    assert np.array_equal(back == 0, pixels == 0)
    err = np.abs(back - pixels)[pixels != 0]
    assert err.max() <= 0.14 * _sigma(pixels)        # half a step, the step a quarter of the noise
    assert abs(float(np.mean(back[pixels != 0] - pixels[pixels != 0]))) < 0.01 * _sigma(pixels)   # dithered: no bias


@pytest.mark.parametrize("pixels", [np.arange(64 * 3 * 5, dtype=np.float32).reshape(64 * 3, 5),
                                    np.full((16, 16), 0.3, np.float32)])
def test_a_noiseless_image_round_trips_exactly(tmp_path, pixels):
    out = tmp_path / "x.fits"
    ff.write_fits_image(out, pixels, _HEADER)
    assert ff.is_compressed(out) and np.array_equal(ff.read_fits_image(out), pixels)


def test_descriptive_cards_survive_and_container_cards_do_not(tmp_path):
    out = tmp_path / "x.fits"
    ff.write_fits_image(out, _smooth(), _HEADER)
    h = ff.read_fits_header(out)
    assert h["FILTER"] == "OIII" and str(h["STBLHASH"]) == "1234567890123456"
    assert h["STACKCNT"] == 3 and h["EXPTIME"] == 300.0 and h["CTYPE1"] == "RA---TAN-SIP"
    assert "BZERO" not in h and "NOTHING" not in h
    assert h["NAXIS"] == 2 and h["NAXIS1"] == 97 and h["NAXIS2"] == 150   # the image's own, not the table's


def test_a_plain_file_reads_the_same_way(tmp_path):
    out = tmp_path / "plain.fits"
    ff.write_fits_image(out, _smooth(), _HEADER, compress=False)
    assert not ff.is_compressed(out)
    with fits.open(out) as h:
        assert len(h) == 1
    assert np.array_equal(ff.read_fits_image(out), _smooth())
    assert ff.read_fits_header(out)["FILTER"] == "OIII"


def test_geometry_comes_from_the_header_alone(tmp_path, monkeypatch):
    out = tmp_path / "x.fits"
    ff.write_fits_image(out, _smooth(), _HEADER)
    monkeypatch.setattr(fits.CompImageHDU, "data", property(lambda self: pytest.fail("decompressed")))
    g = ff.read_fits_image_geometry(out)
    assert (g.width_pixels, g.height_pixels) == (97, 150)
    assert g.dtype == np.float32


def test_a_camera_frame_is_unsigned_sixteen_bit_from_the_header_alone(tmp_path, monkeypatch):
    # A camera writes BITPIX 16 with BZERO 32768; the hot-pixel fingerprint
    # wants exactly that unsigned type, and the header alone must say so.
    out = tmp_path / "raw.fit"
    fits.PrimaryHDU(data=np.full((6, 4), 40000, np.uint16)).writeto(out)
    assert fits.getheader(out)["BZERO"] == 32768
    monkeypatch.setattr(fits.PrimaryHDU, "data", property(lambda self: pytest.fail("pixels read")))
    g = ff.read_fits_image_geometry(out)
    assert (g.width_pixels, g.height_pixels, g.dtype) == (4, 6, np.uint16)


@pytest.mark.parametrize("cards, dtype", [
    ({"BITPIX": 16}, np.int16),
    ({"BITPIX": 16, "BZERO": 32768}, np.uint16),
    ({"BITPIX": 16, "BZERO": 32768, "BSCALE": 1.0}, np.uint16),
    ({"BITPIX": 8, "BZERO": -128}, np.int8),
    ({"BITPIX": 32, "BZERO": 2147483648}, np.uint32),
    ({"BITPIX": 16, "BZERO": 100}, np.float32),
    ({"BITPIX": 16, "BSCALE": 0.5}, np.float32),
    ({"BITPIX": 32, "BSCALE": 2}, np.float64),
    ({"BITPIX": -32, "BZERO": 1.5}, np.float32),
    ({"BITPIX": -64}, np.float64),
])
def test_the_scaled_dtype_follows_the_fits_unsigned_convention(cards, dtype):
    assert ff.scaled_dtype(cards) == np.dtype(dtype)


def test_header_updates_land_in_the_image_header_and_keep_the_pixels(tmp_path):
    out = tmp_path / "x.fits"
    ff.write_fits_image(out, _smooth(), _HEADER)
    before = ff.read_fits_image(out)
    ff.update_fits_header(out, {"CALLHASH": "abc123", "PHOTREF": 0.006})
    h = ff.read_fits_header(out)
    assert h["CALLHASH"] == "abc123" and h["PHOTREF"] == 0.006 and h["FILTER"] == "OIII"
    assert ff.is_compressed(out) and np.array_equal(ff.read_fits_image(out), before)   # not re-quantised


def test_plain_copy_decompresses_for_a_primary_hdu_reader(tmp_path):
    src = tmp_path / "x.fits"
    ff.write_fits_image(src, _smooth(), _HEADER)
    copy = ff.plain_copy(src, tmp_path / "copy.fits")
    with fits.open(copy) as h:
        assert len(h) == 1 and h[0].header["BITPIX"] == -32 and h[0].header["FILTER"] == "OIII"
        assert np.array_equal(h[0].data, ff.read_fits_image(src))
    plain = tmp_path / "plain.fits"
    ff.write_fits_image(plain, _smooth(), compress=False)
    assert ff.plain_copy(plain, tmp_path / "copy2.fits").read_bytes() == plain.read_bytes()


def test_one_plane_only(tmp_path):
    with pytest.raises(ValueError, match="one image plane"):
        ff.write_fits_image(tmp_path / "x.fits", np.zeros((3, 4, 2), np.float32))
    ff.write_fits_image(tmp_path / "y.fits", np.zeros((3, 4, 1), np.float32))   # a degenerate axis is fine
    assert ff.read_fits_image(tmp_path / "y.fits").shape == (3, 4)
