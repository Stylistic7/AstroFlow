"""Repair of the pixels in a stacked master that carry no value.

A master reaches post-stack calibration with pixels that mean nothing: NaN
(a shared master's masked region — 176 of them in MDW field 1347) or exact
zero. Zero has two meanings in this pipeline. A region of zeros touching the
frame edge is a registered frame's rotated-in corner: no data, kept as zero so
every later step knows where the picture ends. A zero anywhere else is a
defect. Siril's `-output_norm` rescales a stack to [0, 1] so that its darkest
pixel lands on exactly 0 — one per master, at a random position
(`norm_to_0_1_range`, src/stacking/median_and_mean.c) — a dead column leaves
a line of them, a masked satellite a patch. Left alone they do damage out of
all proportion to their size: BlurXTerminator turns the one Siril pixel into
a pit a thousand sigma deep, StarXTerminator anchors its black point on the
pit, digs a crater there and leaves every bright star of the panel
under-filled (Lobster Claw, 2026-12-07: 8 of 47 panels).

So every invalid pixel is either filled from its neighbours or declared no
data, and the master's sidecar records which and how many (`REPAIR_SECTION`).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

REPAIR_SECTION = "repair"

# An edge-touching region of invalid pixels is no data only when it is big and
# thick: a rotated-in corner is thousands of pixels on a side; a speck on the
# edge row or a dead line is a defect like any other.
NODATA_MIN_PX = 64
NODATA_MIN_SIDE = 8
# Above this share of invalid pixels outside the no-data regions the master is
# broken, not blemished: refuse rather than invent a picture.
REFUSE_FRACTION = 0.01
# The fill is the median of the valid pixels in this square window when it
# holds at least FILL_MIN_VALID of them, otherwise the nearest valid pixel.
# Past WINDOW_FILL_MAX_PX repaired pixels the window pass is skipped and the
# nearest-valid fill stands alone.
FILL_WINDOW = 5
FILL_MIN_VALID = 4
WINDOW_FILL_MAX_PX = 20_000
# More repaired pixels than this is worth a concern on the stack's page; the
# single Siril pixel is not.
CONCERN_PX = 16

_EIGHT = np.ones((3, 3), bool)


def repair_nodata(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """`(repaired, nodata, report)` for a 2-D master.

    `repaired` is `image` with every invalid pixel (NaN, inf or exact zero)
    filled from its neighbours, except the pixels of edge-touching regions at
    least NODATA_MIN_PX big and NODATA_MIN_SIDE thick, which `nodata` marks and
    `repaired` holds at exact zero. `image` is left as it was. Raises when more
    than REFUSE_FRACTION of the frame would have to be invented."""
    img = np.asarray(image)
    assert img.ndim == 2, img.shape
    finite = np.isfinite(img)
    invalid = ~finite | (img == 0)
    report = {"nonfinite_px": int((~finite).sum()), "zero_px": int((img == 0).sum()),
              "repaired_px": 0, "repaired_regions": 0, "largest_repaired_px": 0,
              "nodata_px": 0, "nodata_regions": 0}
    if not invalid.any():
        return img, np.zeros(img.shape, bool), report

    lab, n = ndi.label(invalid, structure=_EIGHT)
    boxes = ndi.find_objects(lab)
    nodata_labels = [int(i) for i in np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
                     if i > 0 and _is_nodata(lab, int(i), boxes[int(i) - 1])]
    nodata = np.isin(lab, nodata_labels) if nodata_labels else np.zeros(img.shape, bool)
    to_fill = invalid & ~nodata
    n_fill = int(to_fill.sum())
    if n_fill > REFUSE_FRACTION * img.size:
        raise ValueError(
            f"{n_fill} of {img.size} pixels ({n_fill / img.size:.1%}) carry no value outside the "
            f"frame's no-data regions; this master is broken, not blemished — refusing to invent it")

    repaired = img.copy()
    repaired[nodata] = 0
    if n_fill:
        valid = ~invalid
        ys, xs = np.nonzero(to_fill)
        nearest = ndi.distance_transform_edt(invalid, return_distances=False, return_indices=True)
        repaired[ys, xs] = img[nearest[0][ys, xs], nearest[1][ys, xs]]
        if n_fill <= WINDOW_FILL_MAX_PX:
            r = FILL_WINDOW // 2
            for y, x in zip(ys.tolist(), xs.tolist()):
                win = (slice(max(0, y - r), y + r + 1), slice(max(0, x - r), x + r + 1))
                vals = img[win][valid[win]]
                if vals.size >= FILL_MIN_VALID:
                    repaired[y, x] = np.median(vals)
        regions, n_regions = ndi.label(to_fill, structure=_EIGHT)
        sizes = ndi.sum_labels(to_fill, regions, index=np.arange(1, n_regions + 1))
        report.update(repaired_px=n_fill, repaired_regions=int(n_regions),
                      largest_repaired_px=int(sizes.max()))
    report.update(nodata_px=int(nodata.sum()), nodata_regions=len(nodata_labels))
    return repaired, nodata, report


def clamp_to_unit(image: np.ndarray, noise: float) -> tuple[np.ndarray, dict]:
    """`(clamped, report)`: `image` held to [0, 1], the interval a normalised
    master is declared to occupy.

    Quantised compression dithers every stored value by up to half a
    quantisation step (a quarter of the tile's noise at q=4), so the darkest
    pixel Siril pinned at 0 and a saturated core pinned at 1 come back a hair
    outside the interval. GraXpert's loader min-max rescales the WHOLE image
    when a single pixel sits outside [0, 1] (2026-12-09: 270 masters shipped
    with their gain multiplied away), so the dither is clamped off here. Only
    dither may be clamped: an excursion beyond `noise` is a master with real
    negative or over-range values, and that is refused, not hidden."""
    img = np.asarray(image)
    low, high = img < 0, img > 1
    excursion = float(max(-img[low].min(initial=0.0), img[high].max(initial=1.0) - 1.0))
    report = {"clamped_low_px": int(low.sum()), "clamped_high_px": int(high.sum()),
              "clamp_excursion": excursion, "clamp_tolerance": float(noise)}
    if excursion > noise:
        raise ValueError(
            f"{int(low.sum())} pixels below 0 and {int(high.sum())} above 1, the farthest "
            f"{excursion:.3g} outside [0, 1] against a noise of {noise:.3g}; that is not "
            f"compression dither but a master outside its declared range — refusing to clamp it")
    return (np.clip(img, 0.0, 1.0) if low.any() or high.any() else img), report


def _is_nodata(lab: np.ndarray, label: int, box: tuple) -> bool:
    """An edge-touching region counts as no data when it is at least
    NODATA_MIN_PX pixels and NODATA_MIN_SIDE pixels across both ways."""
    if int((lab[box] == label).sum()) < NODATA_MIN_PX:
        return False
    return min(s.stop - s.start for s in box) >= NODATA_MIN_SIDE
