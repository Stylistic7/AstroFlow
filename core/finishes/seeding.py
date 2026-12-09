"""Starting values measured from the image, for the sliders that ask.

A slider's `seed` names a measurement: "black", "white" and "mid" are the
stretch solved from the image (PixInsight's STF recipe: black just under
the sky, white at a bright anchor, midtones so the sky lands on `TARGET`
grey); "sky", "sigma" and "high" the measured sky median, sky noise and
bright level; "star_white" the mean of the bands' whites, which the stars
layer normalises by; "floor" the coverage floor under which a pixel is no
data. The slider's `band` picks the band the value is measured on, or pools
every band when empty. `Finish.seeds(table)` reads the values off the table
`seed_table` builds.

Twin of the viewer's finish_seed.js: the server's previews and exports must
land on the viewer's numbers, so the recipe changes in both or neither.
"""
from __future__ import annotations

import numpy as np

# Where the background lands in display units. Measured to put a real
# broadband frame's background at ~0.11 and its p99 at ~0.6, so the frame
# uses the screen; darker targets render a frame that is ~99% background
# as nearly black.
TARGET = 0.10


def _stats(finite: np.ndarray, sky: np.ndarray) -> tuple[float, float, float]:
    """(sky median, sky noise, bright level) of one band. The bright level is
    max(p99.9, median + 60σ) over every pixel: an astro frame is ~99%
    background, so p99 alone sits a few σ above sky and the stretch
    collapses onto the noise (measured 2026-09-03)."""
    if sky.size < 100:
        sky = finite
    med = float(np.median(sky)) if sky.size else 0.0
    sigma = 1.4826 * float(np.median(np.abs(sky - med))) if sky.size else 1e-6
    if finite.size:
        all_med = float(np.median(finite))
        all_mad = float(np.median(np.abs(finite - all_med)))
        all_sig = 1.4826 * all_mad if all_mad > 0 else max(all_med * 1e-3, 1e-6)
        high = max(float(np.percentile(finite, 99.9)), all_med + 60.0 * all_sig)
    else:
        high = 1.0
    return med, max(sigma, 1e-7), high


def stf(sky: float, sigma: float, high: float, target: float = TARGET) -> tuple[float, float, float]:
    """(black, white, mid) from a band's measurements: black 2.8σ under the
    sky, white at the bright level, midtones so the sky lands on `target`."""
    from mosaics.color.palettes import _solve_midtones
    black = max(0.0, sky - 2.8 * max(sigma, 1e-6))
    white = max(high, black + max(0.02 * sky, 1e-6))
    x0 = (sky - black) / max(white - black, 1e-6)
    return black, white, _solve_midtones(max(x0, 1e-6), target)


def _split(c: np.ndarray, sky_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(finite values, sky values) of a band (H, W) or the pooled image
    (H, W, bands), the latter masked per pixel then flattened."""
    if c.ndim == 3:
        fin = np.isfinite(c).all(axis=-1)
        return c[fin].ravel(), c[sky_mask & fin].ravel()
    fin = np.isfinite(c)
    return c[fin], c[sky_mask & fin]


def _measure(image: np.ndarray) -> tuple[list, dict]:
    """(per band, pooled) measurements of one image: {sky, sigma, high} of
    each band and of every band together, the sky subset being the pixels
    below the image's own luminance p60."""
    lum = image.mean(axis=-1)
    lum_f = lum[np.isfinite(lum) & (lum > 0)]
    sky_cut = float(np.percentile(lum_f, 60)) if lum_f.size > 100 else np.inf
    sky_mask = np.isfinite(lum) & (lum > 0) & (lum < sky_cut)

    def one(c, absent=0.0):
        med, sigma, high = _stats(*_split(c, sky_mask))
        return {"sky": med, "sigma": sigma, "high": high, "absent": absent}
    # A band without a single positive pixel is absent from the image (a
    # partial narrowband set zero-filled to S,H,O), which the framework's
    # coverage trim must know; the pooled image is never absent.
    return ([one(image[..., i], 0.0 if np.any(image[..., i] > 0) else 1.0)
             for i in range(image.shape[-1])], one(image))


def seed_table(composite: np.ndarray, anchors_from: np.ndarray | None = None,
               target: float = TARGET) -> dict:
    """Every seed a finish may ask for, measured on `composite`, the picture
    the finish is of (starless + stars: the stretch belongs to the picture,
    not to the layer viewed). The pinned-GHS anchors ("sky", "sigma", "high")
    come from `anchors_from` when given, the starless primary, because that
    stretch never sees the stars.

    {"bands": [{black, white, mid, sky, sigma, high, absent}, one per band],
     "pooled": {the same, over every band},
     "floor": the coverage floor, "star_white": the mean of the bands' whites}
    """
    arr = composite if composite.ndim == 3 else composite[..., None]
    bands, pooled = _measure(arr)
    if anchors_from is None:
        a_bands, a_pooled = bands, pooled
    else:
        a_bands, a_pooled = _measure(anchors_from if anchors_from.ndim == 3 else anchors_from[..., None])

    def values(m, a):
        black, white, mid = stf(m["sky"], m["sigma"], m["high"], target)
        return {"black": black, "white": white, "mid": mid, **a}

    out_bands = [values(m, a_bands[min(i, len(a_bands) - 1)]) for i, m in enumerate(bands)]
    sky_min = min(m["sky"] for m in bands + [pooled])
    return {
        "bands": out_bands,
        "pooled": values(pooled, a_pooled),
        # 60% of the faintest sky: above the ramp pyramid downsampling makes
        # between no-data zero and the sky, below real sky.
        "floor": 0.6 * sky_min if sky_min > 0 else 0.0,
        "star_white": float(np.mean([b["white"] for b in out_bands])),
    }
