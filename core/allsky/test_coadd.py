"""The shared proper-coadd maths over a canvas: one panel comes back as
itself, equal panels average, a broad and a sharp panel meet in between,
and blocks join without a seam. Exactness holds while no PSF underflows
inside the band (σ ≲ 1.5 cells); beyond that the whitening floor drops the
Nyquist corner, where nothing real lives."""
import numpy as np

from allsky.coadd import coadd_canvas, coadd_fwhm_cells, psf_hat, psf_sigma_cells, whiten

FWHM = 2 * np.sqrt(2 * np.log(2))      # of a unit-σ Gaussian


def _gauss(shape, cy, cx, sigma, amp=1.0):
    y, x = np.mgrid[:shape[0], :shape[1]]
    return amp * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


def test_one_panel_comes_back_as_itself():
    rng = np.random.default_rng(0)
    img = rng.normal(0, 1e-3, (80, 100)).astype(np.float32) + _gauss((80, 100), 40, 50, 2.0, 0.1)
    mask = np.ones(img.shape, bool)
    mean, omega, fwhm = coadd_canvas([(img, mask, (10, 90, 5, 105), 4.0, 1.5)], (120, 120), block=64, margin=16)
    assert np.allclose(mean[10:90, 5:105], img, atol=1e-5)
    assert np.isnan(mean[0, 0]) and omega[50, 50] == 4.0 and np.isnan(mean).sum() == 120 * 120 - 80 * 100
    assert abs(fwhm - 1.5 * FWHM) < 0.1


def test_two_equal_panels_average_and_the_noise_halves_in_variance():
    rng = np.random.default_rng(1)
    signal = _gauss((64, 64), 32, 32, 3.0, 0.2)
    a = (signal + rng.normal(0, 1e-2, (64, 64))).astype(np.float32)
    b = (signal + rng.normal(0, 1e-2, (64, 64))).astype(np.float32)
    mask = np.ones((64, 64), bool)
    mean, omega, _ = coadd_canvas([(a, mask, (0, 64, 0, 64), 1e4, 1.5), (b, mask, (0, 64, 0, 64), 1e4, 1.5)], (64, 64))
    assert np.allclose(mean, (a + b) / 2, atol=1e-5) and np.allclose(omega, 2e4)
    assert np.std(mean - signal) < 0.75 * np.std(a - signal)


def test_a_sharp_and_a_broad_panel_meet_between_their_widths():
    """One star of unit flux seen through a 1.2-cell and a 3.0-cell PSF:
    the coadd's star has a width between the two and a peak above the plain
    mean of the two peaks (the quadratic mean of the transfer functions
    beats their arithmetic mean)."""
    shape = (96, 96)
    sharp = (_gauss(shape, 48, 48, 1.2) / (2 * np.pi * 1.2 ** 2)).astype(np.float32)
    broad = (_gauss(shape, 48, 48, 3.0) / (2 * np.pi * 3.0 ** 2)).astype(np.float32)
    mask = np.ones(shape, bool)
    spectra = [(1.0, 1.2), (1.0, 3.0)]
    mean, _, fwhm = coadd_canvas([(sharp, mask, (0, 96, 0, 96), 1.0, 1.2), (broad, mask, (0, 96, 0, 96), 1.0, 3.0)], shape)
    assert 1.2 * FWHM < fwhm < 3.0 * FWHM
    assert abs(fwhm - coadd_fwhm_cells(spectra)) < 1e-9
    assert mean[48, 48] > 0.5 * (sharp[48, 48] + broad[48, 48])
    assert abs(np.nansum(mean) - 1.0) < 0.01                            # the flux is kept


def test_blocks_join_without_a_seam():
    rng = np.random.default_rng(2)
    img = (rng.normal(0, 1e-2, (150, 150)) + _gauss((150, 150), 70, 80, 4.0, 0.3)).astype(np.float32)
    mask = np.ones(img.shape, bool)
    whole, _, _ = coadd_canvas([(img, mask, (0, 150, 0, 150), 1.0, 1.5)], (150, 150), block=4096, margin=32)
    blocked, _, _ = coadd_canvas([(img, mask, (0, 150, 0, 150), 1.0, 1.5)], (150, 150), block=50, margin=32)
    assert np.allclose(whole, blocked, atol=1e-5)


def test_psf_helpers():
    assert psf_hat(0.0, 8).shape == (8, 5) and psf_hat(1.0, (8, 12)).shape == (8, 7)
    assert abs(psf_sigma_cells(FWHM, 1.0, 1.0, interpolated=False) - np.sqrt(1 + 1 / 12)) < 1e-9
    n = np.zeros((16, 9), complex)
    assert np.isnan(whiten(n, np.zeros((16, 16)), [(1.0, 1.0)])).all()


def test_a_broad_panels_edge_inside_a_sharp_panel_leaves_no_band():
    """A deep, broad-PSF panel (a survey) ends inside a sharp panel: the
    nebula level must be flat across the survey's edge. A step at the edge
    smeared by the survey's PSF would leave a dark band inside it and a
    bright one outside; the continuation past the footprint prevents it."""
    shape = (96, 160)
    nebula = 0.01
    sharp = np.full(shape, nebula, np.float32)
    broad = np.full((96, 90), nebula, np.float32)
    mask_all = np.ones(shape, bool)
    panels = [(sharp, mask_all, (0, 96, 0, 160), 1.0, 0.7), (broad, np.ones((96, 90), bool), (0, 96, 0, 90), 9.0, 2.5)]
    mean, omega, _ = coadd_canvas(panels, shape, block=64, margin=24)
    assert np.allclose(mean, nebula, atol=2e-5), (mean.min(), mean.max())
    assert omega[48, 20] == 10.0 and omega[48, 120] == 1.0


def test_coverage_groups_split_a_window_by_who_covers():
    from allsky.coadd import _coverage_groups
    a = np.zeros((4, 6), bool); a[:, :4] = True
    b = np.zeros((4, 6), bool); b[:, 2:] = True
    groups = {members: pixels for members, pixels in _coverage_groups([a, b])}
    assert set(groups) == {(0,), (0, 1), (1,)}
    assert groups[(0,)].sum() == 8 and groups[(0, 1)].sum() == 8 and groups[(1,)].sum() == 8
