"""Server-rendered finishes: a thumbnail of any bound finish, rendered by
the SAME traced-Python finish the viewer runs live (`Finish.bake` on
numpy) over a LOW pyramid level of its input taps, seeded exactly as the
viewer seeds its first frame — pennies of compute, honest colours, and by
construction it can never drift from what the live sliders show.

Cached in the durable cache keyed on the finish's definition hash + the
input pyramids' mtimes, so edits to a finish or a rebuilt tap invalidate
naturally.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_PREVIEW_MIN_PX = 512


def read_pyramid_level(path, min_px: int = _PREVIEW_MIN_PX) -> "np.ndarray":
    """The smallest zoom level still >= `min_px` on its short side, as
    (H, W, bands) float32 — a stored TIFF pyramid page or an XISF master
    shrunk from its memory map (`previews.pyramid_pages`); no full-res
    decode ever happens here."""
    from previews.pyramid_pages import _get_vips_page, _pyramid_levels
    p = os.fspath(path)
    base = _get_vips_page(p, 0)
    n_pages = _pyramid_levels(p)
    level, dim = 0, min(base.width, base.height)
    while level + 1 < n_pages and dim // 2 >= min_px:
        level += 1
        dim //= 2
    img = _get_vips_page(p, level)
    arr = np.ndarray(buffer=img.write_to_memory(),
                     dtype={"float": np.float32, "double": np.float64,
                            "uchar": np.uint8}[img.format],
                     shape=(img.height, img.width, img.bands))
    arr = arr.astype(np.float32)
    if img.format == "uchar":
        arr /= 255.0
    return arr


def _fit(arr: "np.ndarray", shape) -> "np.ndarray":
    """`arr` resampled to the primary's (H, W) when a pyramid ladder differs."""
    import cv2
    if arr.shape[:2] != tuple(shape):
        arr = cv2.resize(arr, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        if arr.ndim == 2:
            arr = arr[..., None]
    return arr


def render_finish_preview(object_type: str, object_id: str, pipeline: str,
                          name: str, min_px: int = _PREVIEW_MIN_PX,
                          values: "dict | None" = None,
                          ) -> "tuple[bytes, str] | None":
    """(PNG bytes, status) of finish `name` bound to this object under
    `pipeline`, or None when its primary input is not servable yet. Status
    is the bound finish's (worst required input); callers must surface it
    (the 2026-08-31 lesson: dropping it showed last-good generations as
    current). `values` (a saved look's parameters) override the seeded
    ones; such renders are not cached."""
    import cv2
    from catalog import resolve_finish, stars_inputs
    from finishes.seeding import seed_table
    from context.cache import get_durable_cache
    from previews.create_tile_pyramid import payload_tags
    from previews.pyramid_pages import _get_vips_page

    b = resolve_finish(object_type, object_id, pipeline, name)
    if b is None or b.inputs[0].path is None:
        return None

    def _mtime(q):
        try:
            return int(os.path.getmtime(q))
        except OSError:
            return 0

    dc = get_durable_cache()
    # The literal 8 versions the SEEDING RECIPE (v8: seeds read by each
    # slider's declared seed and band, clamped to its range, 2026-11-29) —
    # bump it when the value derivation changes, since the finish_hash only
    # covers the finish definition.
    key = ("finish_preview", 8, object_type, object_id, pipeline, name, min_px,
           b.finish.finish_hash,
           *(_mtime(i.path) if i.path is not None else 0 for i in b.inputs))
    cached = dc.get(key) if values is None else None
    if cached is not None:
        return cached, b.status

    primary_path = os.fspath(b.inputs[0].path)
    primary = read_pyramid_level(primary_path, min_px)
    shape = primary.shape[:2]
    sources = [primary]
    for i in b.inputs[1:]:
        if i.path is None:
            sources.append(np.zeros((*shape, 3), np.float32))   # binds black
        else:
            sources.append(_fit(read_pyramid_level(i.path, min_px), shape))
    # Seed from the COMPOSITE — the stretch is a property of the picture
    # the finish screens the stars into, never of the layer viewed.
    composite = primary.astype(np.float32, copy=True)
    for i in stars_inputs(b, lambda q: payload_tags(_get_vips_page(os.fspath(q), 0))):
        st = sources[i.index]
        if st.shape[-1] >= 3 and composite.shape[-1] < 3:
            st = st[..., :3].mean(axis=-1, keepdims=True)
        composite += np.maximum(np.nan_to_num(st[..., :composite.shape[-1]]), 0.0)
    # The pinned stretches anchor on the starless picture; a primary with
    # its stars still in it is measured with them levelled.
    from previews.linear_stats import WITH_STARS, without_stars
    anchors = primary.astype(np.float32, copy=False)
    if payload_tags(_get_vips_page(primary_path, 0)).get("LAYER") == WITH_STARS:
        anchors = without_stars(anchors)
    seeded = b.finish.seeds(seed_table(composite, anchors_from=anchors))

    out = b.finish.bake(sources, {**seeded, **(values or {})})
    ok, buf = cv2.imencode(".png", cv2.cvtColor(
        (out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR))
    if not ok:
        return None
    png = buf.tobytes()
    if values is None:
        dc.set(key, png)
    return png, b.status
