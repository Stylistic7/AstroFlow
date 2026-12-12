"""How much of a night-sky flat is a RAMP — a linear gradient across the frame.

A night-sky flat is blank sky times the optics' response, so a brightness
gradient in the sky itself (light pollution, worst toward the horizon and in
broadband) is baked into the flat and imposed, inverted, on every light it
calibrates. Narrowband flats barely show one; broadband ones may.

Measured, never removed: a plane across the frame can also be real — an
optical axis off the sensor's centre, a tilted sensor — and the two cannot be
told apart from one flat. So the flat is fitted with the vignetting a
centred optical system makes (even in radius about the frame centre: r², r⁴)
plus a plane, and the plane is reported: its peak-to-peak size across the
frame, as a percentage of the flat's level, and the direction it rises. The
panel shows it; the user decides.

The same fit splits the flat for the panel: what the radial terms explain is
the vignetting, and what neither they nor the plane explain is the fine
structure — the etalon's cells in narrowband, residual dust, a star the
median missed — reported as its rms and its 1-99 % spread, and drawn on its
own (`residual_of`), where it is not drowned by the vignetting.

Cached in the flat's sidecar (`sky_flat_ramp`), bound to the file's size and
mtime, so a request never re-reads a master it has measured.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SECTION = "sky_flat_ramp"
VERSION = 2          # 2: adds the fine structure and the display ranges
SAMPLE = 16          # read every 16th pixel: a low-order fit needs no more
CLIP_SIGMA = 3.0
# The fine structure and the pictures are read through a Gaussian of this many
# samples (24 px at SAMPLE): the map's block-to-block noise goes, the etalon's
# 64-400 px cells stay. Unsmoothed, that noise saturated the picture's scale and
# made up a quarter of the structure's rms.
SMOOTH = 1.5


def _fit(img: np.ndarray):
    """`(coef, model, ok, keep)`: the centred-vignetting-plus-plane surface
    fitted to `img` with residual stars and defects clipped. `coef` is
    (level, plane x, plane y, r², r⁴) with r = 1 at the corners; `model` the
    surface on `img`'s grid; `ok` the pixels that carry a value, `keep` those
    of them the clip kept."""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    half_diag = 0.5 * np.hypot(W, H)
    x = (xx - (W - 1) / 2) / half_diag
    y = (yy - (H - 1) / 2) / half_diag
    r2 = x * x + y * y
    ok = np.isfinite(img) & (img > 0)
    A = np.column_stack([np.ones(ok.sum()), x[ok], y[ok], r2[ok], r2[ok] ** 2])
    z = img[ok]
    keep = np.ones(len(z), bool)
    for _ in range(4):                    # sigma-clip residual stars and defects
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        res = z - A @ coef
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) <= CLIP_SIGMA * max(s, 1e-12)
    c, a, b, d, e = coef
    model = c + a * x + b * y + d * r2 + e * r2 ** 2
    return coef, model, ok, keep


def _smooth(a: np.ndarray, use: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """`a` through the SMOOTH Gaussian over the `use` pixels only; a pixel the
    clip left out takes its neighbours' value, one without a value stays NaN."""
    from scipy.ndimage import gaussian_filter
    w = gaussian_filter(use.astype(np.float64), SMOOTH)
    v = gaussian_filter(np.where(use, a, 0.0), SMOOTH)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (w > 1e-3), v / w, np.nan)


def views_of(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(flat, residual)` of `image` as the panel draws them, both as fractions
    of the flat's level and smoothed (SMOOTH), NaN where the flat has no value:
    the flat about its level, and what the vignetting and the plane leave of it
    (the etalon, residual dust)."""
    img = np.asarray(image, np.float64)
    if img.ndim == 3:
        img = img[..., 0]
    coef, model, ok, keep = _fit(img)
    use = _kept(ok, keep)
    return _smooth(img / coef[0] - 1.0, use, ok), _smooth((img - model) / coef[0], use, ok)


def _kept(ok: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The pixels that carry a value and survived the fit's clip: a residual
    star or defect smoothed into its neighbours would read as structure."""
    use = np.zeros(ok.shape, bool)
    use[ok] = keep
    return use


def residual_of(image: np.ndarray) -> np.ndarray:
    """The smoothed residual of `views_of`."""
    return views_of(image)[1]


def measure_ramp(image: np.ndarray) -> dict:
    """The plane in `image` (a flat at any scale, 2-D), beside centred
    vignetting. `ramp_pct`: peak-to-peak of the plane across the frame, % of
    the flat's level. `angle_deg`: direction the plane RISES in image
    coordinates (0 = toward +x / right, 90 = toward +y / increasing row).
    `vignetting_pct`: the radial term's corner-to-centre drop.
    `structure_rms_pct` and `structure_p2p_pct`: the rms and the 1-99 % spread
    of what neither explains, smoothed (`views_of`). `flat_range_pct` and
    `structure_range_pct`: the 0.5-99.5 % range of the smoothed flat about its
    level and the larger magnitude of the smoothed residual's 0.5 and 99.5 %
    points, the ranges the panel draws them in."""
    img = np.asarray(image, np.float64)
    if img.ndim == 3:
        img = img[..., 0]
    H, W = img.shape
    half_diag = 0.5 * np.hypot(W, H)
    coef, model, ok, keep = _fit(img)
    c, a, b, d, e = coef
    span_x, span_y = W / half_diag, H / half_diag
    ramp = (abs(a) * span_x + abs(b) * span_y) / c
    corner = (d + e) / c                  # r = 1 at the corners
    use = _kept(ok, keep)
    flat_v, res_v = _smooth(img / c - 1.0, use, ok), _smooth((img - model) / c, use, ok)
    res = res_v[use]
    lo_res, p1, p99, hi_res = np.percentile(res, [0.5, 1, 99, 99.5])
    lo, hi = np.percentile(flat_v[use], [0.5, 99.5])
    return {
        "ramp_pct": round(100.0 * float(ramp), 3),
        "angle_deg": round(float(np.degrees(np.arctan2(b, a))) % 360.0, 1),
        "vignetting_pct": round(-100.0 * float(corner), 2),
        "structure_rms_pct": round(100.0 * float(np.std(res)), 3),
        "structure_p2p_pct": round(100.0 * float(p99 - p1), 3),
        "flat_range_pct": [round(100.0 * float(lo), 3), round(100.0 * float(hi), 3)],
        "structure_range_pct": round(100.0 * float(max(abs(lo_res), abs(hi_res))), 3),
        "version": VERSION,
    }


def ramp_of(path: Path) -> dict | None:
    """`measure_ramp` of the master at `path`, from its sidecar when the
    stored measurement describes the file's current bytes."""
    from file_io.generic import read_image
    from file_io.sidecar import get_section, set_section
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return None
    sec = get_section(path, SECTION) or {}
    if (sec.get("size"), sec.get("mtime_ns"), sec.get("version")) == (st.st_size, st.st_mtime_ns, VERSION):
        return sec
    img = np.asarray(read_image(path))
    if img.ndim == 3:
        img = img[..., 0]
    out = {**measure_ramp(img[::SAMPLE, ::SAMPLE]), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    set_section(path, SECTION, out)
    return out
