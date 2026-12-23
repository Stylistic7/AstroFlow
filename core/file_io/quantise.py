"""Float TIFFs are stored snapped to a grid a quarter of their own noise.

Sky noise does not compress: zstd takes a float mosaic from 452 MB to 298.
Snapped to steps of noise/4 the same mosaic is 87 MB, and the error is a
fourteenth of the noise (step/sqrt(12)), far below anything a stretch shows.
It is what the FITS products already do (`fits_file_io`, RICE with
`QUANTIZE_LEVEL` 4), done for the format that carries the tile pyramids.

* THE NOISE IS THE IMAGE'S OWN, per band, and the QUIETEST found over a grid
  of patches: a mosaic's deep panels are several times quieter than its
  shallow ones, and the step must suit the deep ones.
* AN IMAGE WITHOUT NOISE IS LEFT AS IT IS: a mask, a synthetic test frame, a
  band of zeros. There is nothing to gain and no step to choose.
* ZERO STAYS ZERO AND NOTHING BECOMES ZERO. Zero means "no data here" to the
  merges, so a faint pixel that would round to zero takes one step instead,
  keeping its sign; NaN stays NaN.

A pyramid built from a snapped image is snapped too: each level is a mean of
four values on the grid, so it lies on a grid four times finer.
"""
from __future__ import annotations

import json

import numpy as np
import pyvips

from file_io.fits_file_io import QUANTIZE_LEVEL
from file_io.tiff_file_io import _DESC, _get_description

_PATCH = 512
_PATCHES_PER_SIDE = 5
_MIN_VALID = 0.25        # of a patch's pixels, for its noise to count


def _patch_noise(patch: np.ndarray) -> float | None:
    """One band's noise in one patch, from differences of neighbours: robust
    to stars (the median ignores them) and to gradients (they cancel). None
    for a patch that says nothing: mostly empty, or without noise."""
    pairs = np.isfinite(patch[:, 1:]) & np.isfinite(patch[:, :-1]) & (patch[:, 1:] != 0) & (patch[:, :-1] != 0)
    if pairs.mean() < _MIN_VALID:
        return None
    d = (patch[:, 1:] - patch[:, :-1])[pairs]
    sigma = float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
    # A ramp or a flat fill has no noise, only float32's own rounding, which
    # shows up here as a "noise" of a few units in the last place.
    floor = 32 * np.finfo(np.float32).eps * float(np.median(np.abs(patch[:, 1:][pairs])))
    return sigma if sigma > floor else None


def noise_per_band(img: pyvips.Image) -> list[float]:
    """The quietest noise found in each band; 0.0 for a band with none (or no data)."""
    size = min(_PATCH, img.width, img.height)
    xs = sorted({int((img.width - size) * i / (_PATCHES_PER_SIDE - 1)) for i in range(_PATCHES_PER_SIDE)})
    ys = sorted({int((img.height - size) * i / (_PATCHES_PER_SIDE - 1)) for i in range(_PATCHES_PER_SIDE)})
    found: list[list[float]] = [[] for _ in range(img.bands)]
    for y in ys:
        for x in xs:
            patch = img.crop(x, y, size, size).numpy().reshape(size, size, img.bands)
            for band in range(img.bands):
                sigma = _patch_noise(patch[:, :, band])
                if sigma is not None:
                    found[band].append(sigma)
    return [min(sigmas) if sigmas else 0.0 for sigmas in found]


def quantised(img: pyvips.Image) -> pyvips.Image:
    """`img` snapped to its noise (see the module), lazily; `img` itself when
    it is not a float image or has no noise in any band. The header says
    what was done: QLEVEL, and QNOISE, the quietest band's noise."""
    if img.format != "float":
        return img
    noise = noise_per_band(img)
    if not any(np.isfinite(s) and s > 0 for s in noise):
        return img
    # A band without noise keeps its values: a step far below float32's reach.
    steps = [s / QUANTIZE_LEVEL if np.isfinite(s) and s > 0 else None for s in noise]
    bands = []
    for band, step in enumerate(steps):
        x = img[band] if img.bands > 1 else img
        if step is None:
            bands.append(x)
            continue
        q = (x / step).rint() * step
        bands.append(((q == 0) & (x != 0)).ifthenelse(x.sign() * step, q).cast("float"))
    out = (bands[0].bandjoin(bands[1:]) if len(bands) > 1 else bands[0]).copy(interpretation=img.interpretation)
    header = json.loads(_get_description(img))
    header.update(QLEVEL=QUANTIZE_LEVEL, QNOISE=min(s for s in noise if np.isfinite(s) and s > 0))
    out.set_type(pyvips.GValue.gstr_type, _DESC, json.dumps(header, ensure_ascii=True))
    return out


def snap_in_place(path) -> bool:
    """Rewrite the float TIFF at `path` snapped and zstd-tiled; False when it
    was left alone: not float, no noise, or no smaller for it. The last is a
    stars layer: stars on a floor of rounding residue a thousand times below
    the sky's noise, where the "noise" found is that residue and a grid that
    fine saves nothing."""
    from pathlib import Path

    from file_io.tiff_file_io import _atomic_tiffsave, _open
    path = Path(path)
    img = _open(path)
    snapped = quantised(img)
    if snapped is img:
        return False
    trial = path.with_name(f".{path.name}.snapped")
    try:
        _atomic_tiffsave(snapped, trial, tile=(256, 256))
        if trial.stat().st_size >= path.stat().st_size:
            return False
        trial.replace(path)
        return True
    finally:
        trial.unlink(missing_ok=True)
