"""Proper coaddition (Zackay & Ofek 2017, ApJ 836, 188): the Fourier-space
combination of images with different depths and point-spread functions,
shared by the all-sky reducer (`allsky/reduce.py`, per HEALPix tile) and
the mosaic merge (`mosaics/merging/coadd.py`, per block of a canvas).

Every input j is zero-mean, on one flux scale, with weight `w_j = F_j/σ_j²`
and a Gaussian PSF of σ_j cells. The coadd is

    R̂(f) = Σ_j w_j P̂_j*(f) M̂_j(f) / √( Σ_j w_j |P̂_j(f)|² ),   divided by Ω = Σ_j w_j,

a proper image: PSF `P̂_R = √(Σ w_j |P̂_j|² / Σ w_j)`, noise 1/√Ω, no
information lost. Each input's term carries the same analytic P̂_j the
denominator does, so the ratio is bounded everywhere, footprint edges
included, and a region covered by one input comes back as that input.
"""
from __future__ import annotations

import numpy as np

FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))
WHITEN_FLOOR = 1e-30       # guards the division where every P̂ has underflowed (the numerator has too)


def _shape(n) -> tuple[int, int]:
    return (n, n) if isinstance(n, (int, np.integer)) else (int(n[0]), int(n[1]))


def psf_hat(sigma_cells: float, n) -> np.ndarray:
    """`P̂(f)` of a unit-sum Gaussian of σ cells on an n × n (or ny × nx)
    grid's rfft frequencies: exp(−2π²σ²|f|²)."""
    ny, nx = _shape(n)
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    return np.exp(-2 * np.pi ** 2 * sigma_cells ** 2 * (fx * fx + fy * fy))


def transfer_shape(spectra: list[tuple[float, float]], n) -> np.ndarray:
    """`s(f) = Σ w_j |P̂_j(f)|² / Σ w_j` on the grid's rfft frequencies;
    s(0) = 1. The coadd's PSF is √s."""
    total = sum(w for w, _ in spectra)
    return sum(w * psf_hat(s, n) ** 2 for w, s in spectra) / total


def coadd_fwhm_cells(spectra: list[tuple[float, float]]) -> float:
    """The FWHM, in cells, of the coadd's PSF `P̂_R = √s`: a slice through
    the centre of its 2-D profile (√s is not separable, so a 1-D transform
    would give the PSF's projection, which is wider)."""
    n = 512
    profile = np.fft.irfft2(np.sqrt(transfer_shape(spectra, n)), s=(n, n))[0]
    profile = profile / profile[0]
    half = int(np.argmax(profile < 0.5))             # first cell below half maximum
    x = half - 1 + (profile[half - 1] - 0.5) / (profile[half - 1] - profile[half])
    return float(2 * x)


def whiten(numer_hat: np.ndarray, omega: np.ndarray, spectra: list[tuple[float, float]]) -> np.ndarray:
    """The proper coadd in flux units, `IFFT(N̂ / √s) / Ω`, from the Fourier
    numerator `N̂ = Σ w_j P̂_j M̂_j`, the weight sum Ω and the inputs' (w, σ)
    that shaped this grid. NaN where nothing covers."""
    covered = omega > 0
    if not covered.any():
        return np.full(omega.shape, np.nan, np.float32)
    s = transfer_shape(spectra, omega.shape)
    r = np.fft.irfft2(numer_hat / np.sqrt(np.maximum(s, WHITEN_FLOOR)), s=omega.shape) / np.where(covered, omega, 1.0)
    return np.where(covered, r, np.nan).astype(np.float32)


def psf_sigma_cells(fwhm_arcsec: float, pixel_arcsec: float, cell_arcsec: float, interpolated: bool = True) -> float:
    """The Gaussian σ, in cells of the output grid, of an input's PSF as it
    lands there: its own width, its pixel's box (p²/12) and, when it is
    interpolated onto the grid rather than box-averaged, the bilinear
    triangle (p²/6)."""
    p2 = pixel_arcsec ** 2
    var = (fwhm_arcsec * FWHM_TO_SIGMA) ** 2 + p2 / 12 + (p2 / 6 if interpolated else 0.0)
    return float(np.sqrt(var)) / cell_arcsec


def coadd_canvas(panels: list[tuple], canvas_shape: tuple[int, int], block: int = 1024,
                 margin: int = 48) -> tuple[np.ndarray, np.ndarray, float]:
    """The proper coadd of placed panels over a canvas, block by block.

    `panels` are `(crop, mask, bbox, w, sigma_cells)`: the panel's pixels and
    footprint over its canvas bbox `(r0, r1, c0, c1)`, zero-mean (the sky
    taken out), with its weight and PSF width in canvas cells. Each block
    is coadded with a `margin` of cells around it, the PSF kernels' reach,
    so no block edge is a Fourier edge; the margins are discarded.

    Coverage varies over a mosaic, and the coadd is made for the panels
    that cover each pixel: the pixels of a block are grouped by which
    panels cover them, and each group gets its own whitening `s` and
    weight sum `Ω` from those panels alone, so a region one panel covers
    comes back as that panel, and a region two cover as their proper
    coadd. Beyond its own footprint, each panel is continued with the
    panels' plain weighted mean (and that mean's nearest value where
    nothing covers), so no footprint edge is a step the PSF kernels would
    smear into a band along it.

    Returns `(mean, omega, fwhm_cells)`: the coadd (NaN where nothing
    covers), the weight sum, and the PSF FWHM of the coadd over every
    input together.
    """
    from scipy.ndimage import distance_transform_edt
    H, W = canvas_shape
    mean = np.full(canvas_shape, np.nan, np.float32)
    omega_all = np.zeros(canvas_shape, np.float32)
    for r0 in range(0, H, block):
        for c0 in range(0, W, block):
            r1, c1 = min(r0 + block, H), min(c0 + block, W)
            er0, er1 = max(0, r0 - margin), min(H, r1 + margin)
            ec0, ec1 = max(0, c0 - margin), min(W, c1 + margin)
            shape = (er1 - er0, ec1 - ec0)
            here = []                                   # (values, mask, w, sigma) of the panels in this window
            for crop, mask, (pr0, pr1, pc0, pc1), w, sigma in panels:
                rr0, rr1 = max(pr0, er0), min(pr1, er1)
                cc0, cc1 = max(pc0, ec0), min(pc1, ec1)
                if rr0 >= rr1 or cc0 >= cc1:
                    continue
                sub_mask = mask[rr0 - pr0:rr1 - pr0, cc0 - pc0:cc1 - pc0]
                if not sub_mask.any():
                    continue
                values = np.zeros(shape, np.float64)
                covers = np.zeros(shape, bool)
                window = (slice(rr0 - er0, rr1 - er0), slice(cc0 - ec0, cc1 - ec0))
                values[window] = np.where(sub_mask, crop[rr0 - pr0:rr1 - pr0, cc0 - pc0:cc1 - pc0], 0.0)
                covers[window] = sub_mask
                here.append((values, covers, w, sigma))
            if not here:
                continue
            omega = sum(w * covers for _, covers, w, _ in here)
            covered = omega > 0
            fill = sum(w * values for values, _, w, _ in here) / np.where(covered, omega, 1.0)
            if not covered.all():                       # continue the mean past the coverage with its nearest value
                _, nearest = distance_transform_edt(~covered, return_indices=True)
                fill = fill[nearest[0], nearest[1]]
            terms = [w * psf_hat(sigma, shape) * np.fft.rfft2(np.where(covers, values, fill))
                     for values, covers, w, sigma in here]
            tile = np.full(shape, np.nan, np.float64)
            for members, pixels in _coverage_groups([covers for _, covers, _, _ in here]):
                spectra = [(here[j][2], here[j][3]) for j in members]
                s = transfer_shape(spectra, shape)
                numer_hat = sum(terms[j] for j in members)
                r = np.fft.irfft2(numer_hat / np.sqrt(np.maximum(s, WHITEN_FLOOR)), s=shape)
                tile[pixels] = r[pixels] / sum(w for w, _ in spectra)
            ir, ic = slice(r0 - er0, r1 - er0), slice(c0 - ec0, c1 - ec0)
            mean[r0:r1, c0:c1] = tile[ir, ic]
            omega_all[r0:r1, c0:c1] = omega[ir, ic]
    spectra_all = [(w, s) for _, _, _, w, s in panels]
    fwhm = coadd_fwhm_cells(spectra_all) if spectra_all else float("nan")
    return mean, omega_all, fwhm


def _coverage_groups(masks: list[np.ndarray]):
    """The distinct sets of panels covering a window's pixels: `(members,
    pixels)` per set, `members` the indices into `masks`, `pixels` a boolean
    image of where exactly those panels cover. Pixels nobody covers are in
    no group."""
    stack = np.stack(masks, axis=-1)                                    # (ny, nx, n)
    flat = stack.reshape(-1, stack.shape[-1])
    patterns, inverse = np.unique(flat, axis=0, return_inverse=True)
    inverse = inverse.reshape(stack.shape[:2])
    for k, pattern in enumerate(patterns):
        members = tuple(int(j) for j in np.flatnonzero(pattern))
        if members:
            yield members, inverse == k
