import os
import warnings
import ray
import cv2
import numpy as np
from beartype import beartype
from astropy.wcs import WCS, FITSFixedWarning  # type: ignore

warnings.filterwarnings("ignore", category=FITSFixedWarning)
from scipy.interpolate import RegularGridInterpolator  # type: ignore
from itertools import product
from shapely.geometry import box
from pathlib import Path
from typing import Any
import structlog
from astropy.coordinates import SkyCoord  # type: ignore
from astropy import units as u  # type: ignore
from dataclasses import dataclass

from stacks.composite_stack import Stack
from targets.types import Target
from file_io.generic import read_image
from mosaics.placement.panel_io import write_placed_panel
from file_io.types import Produced, TiffFilePath
from context import context
# MosaicLike bound as `Mosaic`: widens beartype to accept a Target acting as
# its own single-panel mosaic WITHOUT touching the `mosaic: Mosaic`
# annotations — those serialize into the op code hash, so editing them would
# re-key every op in this module (see mosaics/types.py).
from mosaics.types import MosaicLike as Mosaic, Viewbox
from decorators import node
from decisions.settings import ProcessingConfig
from metadata.classes import ImageMetadata
from plate_solving import PlateSolution

class ProjectionFailedException(Exception):
    pass

_GB = 1024 ** 3

log = structlog.get_logger()

@dataclass(frozen=True)
class PlacedImage:
    pass

def round_to_nearest_multiple(number: float, multiple: int) -> int:
    return int(np.ceil(number / multiple) * multiple)


# The chunk size for projecting a canvas. This is a MEMORY-BOUNDING detail of
# how `place_image` walks the canvas — not a property of the viewbox, and not
# a storage format: the colour tail tiles by PANEL, and the display pyramids
# use their own 256 px tiling in `previews/create_tile_pyramid.py`.
#
# It lived on `Viewbox` as `tile_width`/`tile_height`/`num_tiles_*` until it
# was moved here. That was actively harmful twice over: `Viewbox.__hash__` is
# `hash_dataclass`, so four constants rode along in every cache key, and
# `compute_viewbox` rounded the CANVAS WIDTH up to a multiple of this while
# returning the un-rounded width — which clipped 24.6% off the right edge of
# every master. Canvas geometry has nothing to do with how it gets chunked.
_TILE_SIZE = 2048


def _num_tiles(pixels: int) -> int:
    """Chunks needed to cover `pixels`. The last one overhangs, which is
    fine — `place_image` crops the assembled buffer to the canvas."""
    return int(np.ceil(pixels / _TILE_SIZE))

@beartype
def place_tile(
    viewbox: Viewbox,
    tile_y: int,
    tile_x: int,
    wcs: Any,
    interp: RegularGridInterpolator,
    skip_empty: bool = True,
    footprint_px: Any = None,
    shrink: int = 1,
) -> tuple[int, int, np.ndarray | None]:
    tile_y_min = (
        viewbox.y_min + tile_y * _TILE_SIZE * viewbox.resolution
    )
    tile_y_max = tile_y_min + _TILE_SIZE * viewbox.resolution

    tile_x_min = (
        viewbox.x_min + tile_x * _TILE_SIZE * viewbox.resolution
    )
    tile_x_max = tile_x_min + _TILE_SIZE * viewbox.resolution

    tile_y_min_px = tile_y * _TILE_SIZE
    tile_x_min_px = tile_x * _TILE_SIZE

    if skip_empty:
        # Does this tile's rectangle INTERSECT the source footprint?
        #
        # This used to ask a one-directional question — "is any TILE corner
        # inside the SOURCE?" — which is only sound while a tile is smaller
        # than the field. When a tile CONTAINS the field, no tile corner is
        # inside it, so the tile was declared empty and the panel silently
        # placed nothing. That is reachable whenever the canvas is smaller
        # than a tile: a Downscaled canvas of 786 px against a 2048 px tile
        # dropped all 402,371 of its non-zero pixels. It also missed two
        # convex rectangles overlapping in a plus-sign, where neither shape
        # has a vertex inside the other.
        #
        # Rect-vs-polygon in CANVAS PIXEL space is symmetric, exact at
        # polygon granularity rather than four points, and cheaper — a
        # prepared-geometry `intersects` beats four SkyCoord constructions
        # plus `footprint_contains`. It also shares `project_to_viewbox` with
        # the placement path below, so the skip test and the projection
        # cannot disagree about where the field is.
        if footprint_px is None:
            footprint_px = _prepared_footprint_px(wcs, viewbox)
        if not footprint_px.intersects(
            box(tile_x_min_px, tile_y_min_px,
                tile_x_min_px + _TILE_SIZE, tile_y_min_px + _TILE_SIZE)
        ):
            return tile_y, tile_x, None

    if shrink > 1:
        return tile_y, tile_x, _place_coarsely(viewbox, tile_y_min, tile_x_min, wcs, interp, shrink)

    # Compute the RA, Dec of all the tile's pixels.
    ys = np.linspace(
        tile_y_min, tile_y_max, _TILE_SIZE, endpoint=False
    )
    xs = np.linspace(tile_x_min, tile_x_max, _TILE_SIZE, endpoint=False)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    ras, decs = viewbox.projection.unproject(xx, yy)
    ras, decs = np.degrees(ras), np.degrees(decs)

    source_xs, source_ys = wcs.all_world2pix(ras, decs, 0, quiet=True)
    tile_data = interp((source_ys, source_xs)).astype(np.float32)
    return tile_y, tile_x, tile_data


# Canvas pixels between two solved source positions on a canvas much coarser
# than its source (`_place_coarsely`).
_COARSE_STEP = 16


def _between(grid: np.ndarray, size: int) -> np.ndarray:
    """`grid`, sampled every `_COARSE_STEP` canvas pixels along both axes,
    filled in linearly to every canvas pixel of a `size` x `size` tile."""
    at = np.arange(size) / _COARSE_STEP
    below = at.astype(int)
    part = at - below
    rows = grid[below] * (1 - part)[:, None] + grid[below + 1] * part[:, None]
    return rows[:, below] * (1 - part) + rows[:, below + 1] * part


def _place_coarsely(viewbox: Viewbox, tile_y_min: float, tile_x_min: float,
                    wcs: Any, interp: RegularGridInterpolator, shrink: int) -> np.ndarray:
    """One tile of a canvas much coarser than its source, `interp` holding
    the source averaged in `shrink` blocks (`_averaged`).

    The plate solution is evaluated at every `_COARSE_STEP`th canvas pixel and
    filled in linearly between: evaluated at every pixel it was three quarters
    of the time a subframe preview took (1.35 s of 1.8 s per panel,
    2026-12-27), and over 16 canvas pixels the distortion bends the true
    position by a tenth of a source pixel, where one canvas pixel spans
    `shrink` of them."""
    points = int(np.ceil(_TILE_SIZE / _COARSE_STEP)) + 1
    span = np.arange(points) * _COARSE_STEP * viewbox.resolution
    xx, yy = np.meshgrid(tile_x_min + span, tile_y_min + span, indexing="xy")
    ras, decs = viewbox.projection.unproject(xx, yy)
    source_xs, source_ys = wcs.all_world2pix(np.degrees(ras), np.degrees(decs), 0, quiet=True)
    # onto the averaged image's own pixel grid
    xs = np.nan_to_num((_between(source_xs, _TILE_SIZE) - (shrink - 1) / 2) / shrink, nan=-1.0)
    ys = np.nan_to_num((_between(source_ys, _TILE_SIZE) - (shrink - 1) / 2) / shrink, nan=-1.0)
    image = interp.values
    tile = cv2.remap(image, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # no data beyond the outermost pixel centres, as `interp` itself answers
    tile[~((xs >= 0) & (xs <= image.shape[1] - 1) & (ys >= 0) & (ys <= image.shape[0] - 1))] = 0
    return tile


def _source_pixels_per_canvas_pixel(viewbox: Viewbox, wcs: Any, tile_range) -> float:
    """How many source pixels one canvas pixel spans, along the axis where it
    spans fewest, measured at the middle of `tile_range`."""
    ty0, ty1, tx0, tx1 = tile_range
    y = viewbox.y_min + (ty0 + ty1) / 2 * _TILE_SIZE * viewbox.resolution
    x = viewbox.x_min + (tx0 + tx1) / 2 * _TILE_SIZE * viewbox.resolution
    xs = np.array([x, x + viewbox.resolution, x])
    ys = np.array([y, y, y + viewbox.resolution])
    ras, decs = viewbox.projection.unproject(xs, ys)
    sx, sy = wcs.all_world2pix(np.degrees(ras), np.degrees(decs), 0, quiet=True)
    return float(min(np.hypot(sx[1] - sx[0], sy[1] - sy[0]), np.hypot(sx[2] - sx[0], sy[2] - sy[0])))


def _averaged(interp: RegularGridInterpolator, shrink: int) -> RegularGridInterpolator:
    """`interp`'s image averaged in `shrink` x `shrink` blocks. A canvas much
    coarser than its source reads one source pixel in `shrink` squared when
    it interpolates at a point, and shows that pixel's noise: a subframe on
    the 2048 px preview canvas kept one pixel in several hundred and was all
    grain (2026-12-27). A block touching a no-data zero is no data."""
    image = interp.values
    h, w = (image.shape[0] // shrink) * shrink, (image.shape[1] // shrink) * shrink
    blocks = image[:h, :w].reshape(h // shrink, shrink, w // shrink, shrink)
    small = blocks.mean(axis=(1, 3), dtype=np.float32)
    small[(blocks == 0).any(axis=(1, 3))] = 0
    return RegularGridInterpolator(
        (range(h // shrink), range(w // shrink)), small,
        method="linear", bounds_error=False, fill_value=0)

def _make_interpolator(
    filename: Path,
) -> tuple[RegularGridInterpolator, tuple[int, int]]:
    # TODO: The subframes need to be calibrated before being placed.
    image = read_image(filename)

    # TODO: This seems to take up a huge amount of memory with method 'cubic.'
    # Maybe tiling would reduce the intermediate memory usage.
    source_height, source_width = image.shape
    interp = RegularGridInterpolator(
        (range(source_height), range(source_width)),
        image,
        method="linear",
        bounds_error=False,
        fill_value=0,
    )
    return interp, (source_height, source_width)


# Threads for the per-tile projection pool. Capped WELL below the default
# (~cpu+4 = 28): each concurrent tile holds ~700 MB of float64 projection
# temporaries + a scipy RGI query, so the default spiked place_image to ~20 GB
# (measured phys_footprint_peak) and its honest memory reservation serialized it
# to ~2 concurrent Ray tasks. `all_world2pix` is GIL-bound single-core anyway, so
# the pool only parallelizes the interp step — capping to 4 cuts the peak ~7x for
# little wall-time cost, and lets Ray run many more place_image TASKS at once
# (real cross-process parallelism for the single-core transform).
_PROJECTION_THREADS = 4

# How tiles are projected, as a term of `place_image`'s key. An astropy WCS is
# not safe to share between threads: while the pool shared one, every
# placement carried hundreds to thousands of isolated mis-sampled pixels (up to
# 9 px off), different on every run (found 2026-12-24 comparing two runs of
# one call). Each thread now works on a copy of its own, and this term re-made
# every placement made before.
PROJECTION = "wcs-per-thread"


def _project_in_tiles(
    viewbox: Viewbox,
    interp: RegularGridInterpolator,
    wcs: WCS,
    tile_range: tuple[int, int, int, int] | None = None,
    skip_empty: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Project the source image into `viewbox`, restricted to the tile
    sub-rectangle `tile_range = (ty0, ty1, tx0, tx1)` (default: the whole
    canvas). Returns `(image, y0_px, x0_px)`: the projected, canvas-clipped
    buffer and its top-left position in full-canvas pixel coordinates.

    Restricting to the footprint's tile bbox is what keeps `place_image`'s RSS
    at bbox size instead of allocating the full ~9 GB canvas: tiles outside the
    range are `place_image`-zero anyway, so skipping them is bit-identical.
    Every surviving `place_tile` call uses the GLOBAL tile indices, so its
    pixels are byte-for-byte the full-canvas result — only the destination
    slice is shifted into the smaller buffer.

    `interp` stays in this worker's Python heap, shared by the per-tile thread
    pool: the interpolation call is numpy-heavy and releases the GIL, so
    threads get real parallelism without copying. The WCS is NOT shared (see
    `PROJECTION`): a tile borrows one of as many copies as there are threads."""
    from concurrent.futures import ThreadPoolExecutor
    from queue import SimpleQueue

    ty0, ty1, tx0, tx1 = tile_range or (
        0, _num_tiles(viewbox.num_pixels_y), 0, _num_tiles(viewbox.num_pixels_x),
    )
    buf_h = (ty1 - ty0) * _TILE_SIZE
    buf_w = (tx1 - tx0) * _TILE_SIZE
    projected_image = np.zeros((buf_h, buf_w), dtype=np.float32)

    # A canvas at the source's own scale (every full-resolution mosaic) has
    # shrink 1 and is projected exactly as before.
    # (the tenth: a ratio measured as 7.99 is 8, and 0.99 is 1)
    shrink = int(_source_pixels_per_canvas_pixel(viewbox, wcs, (ty0, ty1, tx0, tx1)) + 0.1)
    if shrink > 1:
        interp = _averaged(interp, shrink)

    # Prepare the footprint ONCE for the whole tile sweep. `prep` builds an
    # index that makes each `intersects` a hair's-breadth test; doing it per
    # tile would throw that away.
    footprint_px = _prepared_footprint_px(wcs, viewbox) if skip_empty else None

    copies: SimpleQueue = SimpleQueue()
    for _ in range(_PROJECTION_THREADS):
        copies.put(wcs.deepcopy())

    def project(tile):
        own = copies.get()
        try:
            return place_tile(viewbox, tile[0], tile[1], own, interp, skip_empty, footprint_px, max(shrink, 1))
        finally:
            copies.put(own)

    tiles = list(product(range(ty0, ty1), range(tx0, tx1)))
    with ThreadPoolExecutor(max_workers=_PROJECTION_THREADS) as ex:
        for tile_y, tile_x, tile_data in ex.map(project, tiles):
            if tile_data is None:
                continue
            ly = (tile_y - ty0) * _TILE_SIZE
            lx = (tile_x - tx0) * _TILE_SIZE
            projected_image[
                ly : ly + _TILE_SIZE,
                lx : lx + _TILE_SIZE,
            ] = tile_data

    # Drop tile-grid padding that spills past the canvas edge (num_pixels is
    # <= num_tiles * tile_size). Matching the old full-canvas slice keeps the
    # eroded canvas-edge behaviour unchanged.
    y0_px, x0_px = ty0 * _TILE_SIZE, tx0 * _TILE_SIZE
    clip_h = min(buf_h, viewbox.num_pixels_y - y0_px)
    clip_w = min(buf_w, viewbox.num_pixels_x - x0_px)
    return projected_image[:clip_h, :clip_w], y0_px, x0_px

# One whole tile of guaranteed-zero slack snapped around the projected
# footprint. The tile-snap already rounds the pixel bbox OUT to whole tiles;
# this extra tile absorbs the sub-pixel disagreement between the polygon
# projection here and place_image's own per-pixel unproject path when a
# footprint edge lands right on a tile boundary. Far larger than the erosion
# halo, so the eroded boundary always sees the same zeros the full canvas had.
_BBOX_TILE_MARGIN = 1
# Per-edge WCS samples for the footprint polygon — follows the image edges
# (incl. SIP distortion) closely; project_polygon then densifies each
# great-circle edge further, so the projected bounds bound the true footprint.
_FOOTPRINT_WCS_STEPS = 16


def _footprint_polygon_px(wcs: WCS, viewbox: Viewbox):
    """The source's footprint as a shapely polygon in CANVAS PIXEL space.

    One definition shared by the tile-skip test and the bbox snap, so the two
    cannot disagree about where the source lands."""
    from spherical_geometry.polygon import SingleSphericalPolygon
    from mosaics.trimming import project_to_viewbox

    footprint = SingleSphericalPolygon.from_wcs(wcs, steps=_FOOTPRINT_WCS_STEPS)
    return project_to_viewbox(footprint, viewbox)


def _prepared_footprint_px(wcs: WCS, viewbox: Viewbox):
    """`_footprint_polygon_px`, prepared for repeated `intersects` against
    every tile. Buffered by a pixel: the polygon samples the WCS boundary at
    `_FOOTPRINT_WCS_STEPS` per edge, so it approximates the true footprint,
    and erring outward keeps the cover a superset — a tile wrongly kept costs
    an interpolation, a tile wrongly dropped costs data."""
    from shapely.prepared import prep

    return prep(_footprint_polygon_px(wcs, viewbox).buffer(1.0))


def _footprint_tile_bbox(
    wcs: WCS, viewbox: Viewbox, source_shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Tile sub-rectangle `(ty0, ty1, tx0, tx1)` of `viewbox` covering where the
    source image projects — or None if it lands entirely off-canvas.

    Reuses the mosaic footprint machinery: `from_wcs` samples the WCS boundary
    into a spherical polygon, `project_to_viewbox` maps it to canvas pixels via
    the same `(x - x_min)/resolution` that `place_tile`'s unproject is the
    inverse of. We take the pixel bounds, snap OUT to whole tiles plus a
    one-tile margin, and clip to the canvas. Whole tiles keep each `place_tile`
    call byte-identical to the full-canvas run; the margin makes the cover a
    superset, so streaming just the bbox is bit-identical to the full canvas."""
    # `from_wcs` reads the image size off the WCS; set it explicitly from the
    # source we actually read, so the footprint is right even if the plate-
    # solution header carries no NAXIS.
    src_h, src_w = source_shape
    wcs.pixel_shape = (src_w, src_h)
    minx, miny, maxx, maxy = _footprint_polygon_px(wcs, viewbox).bounds
    if not all(np.isfinite([minx, miny, maxx, maxy])):
        return None

    m = _BBOX_TILE_MARGIN
    ty0 = max(0, int(np.floor(miny / _TILE_SIZE)) - m)
    ty1 = min(_num_tiles(viewbox.num_pixels_y), int(np.ceil(maxy / _TILE_SIZE)) + m)
    tx0 = max(0, int(np.floor(minx / _TILE_SIZE)) - m)
    tx1 = min(_num_tiles(viewbox.num_pixels_x), int(np.ceil(maxx / _TILE_SIZE)) + m)
    if ty0 >= ty1 or tx0 >= tx1:
        return None
    return (ty0, ty1, tx0, tx1)


def _assert_footprint_within_bbox(
    image: np.ndarray, y0_px: int, x0_px: int, viewbox: Viewbox,
) -> None:
    """Fail-fast guard that the projected footprint really fits inside the bbox
    buffer: no non-zero pixel may touch a buffer border that is interior to the
    canvas (a border flush against the canvas edge is fine — the footprint
    legitimately reaches the mosaic edge there). If this fires, the bbox
    under-covered and streaming just the bbox would drop footprint the full
    canvas had, so we refuse rather than write a wrong panel."""
    h, w = image.shape
    rows = np.any(image != 0, axis=1)
    if not rows.any():
        return  # blank panel; place_image's own np.any check raises
    cols = np.any(image != 0, axis=0)
    top = int(np.argmax(rows)) == 0
    bottom = int(np.argmax(rows[::-1])) == 0
    left = int(np.argmax(cols)) == 0
    right = int(np.argmax(cols[::-1])) == 0
    # A buffer border is on the canvas edge (so touching it is legitimate) when
    # its canvas coordinate is 0 or num_pixels.
    assert not (top and y0_px != 0), "footprint hits interior top of bbox"
    assert not (bottom and y0_px + h != viewbox.num_pixels_y), \
        "footprint hits interior bottom of bbox"
    assert not (left and x0_px != 0), "footprint hits interior left of bbox"
    assert not (right and x0_px + w != viewbox.num_pixels_x), \
        "footprint hits interior right of bbox"


# Erosion is done in `_EROSION_TILE`-sized blocks across a thread pool: the
# global distance transform was the single-threaded, full-canvas-memory tail
# of `place_image`. Each block distance-transforms its own footprint plus a
# `px` halo — provably (and empirically, bit-for-bit) identical to the global
# transform for the only thing we use it for, the `< px` threshold, since a
# pixel within `px` of the boundary has that boundary pixel inside an
# axis-aligned `px` box. `_EROSION_HALO_EXTRA` is pure insurance (px alone
# verified sufficient across shapes/tile sizes).
_EROSION_TILE = 2048
_EROSION_HALO_EXTRA = 4


def _erode_edges(image: np.ndarray, px: int, tile: int = _EROSION_TILE) -> np.ndarray:
    """Shape-following inward erosion of the valid-data (non-zero) region
    by `px` pixels. Removes the registration interpolation/partial-coverage
    rolloff at frame borders before the mosaic merge — PhotometricMosaic
    samples the overlap, and un-eroded edge pixels cause seam artifacts.

    `image != 0` is the footprint (the interpolator zero-fills outside it);
    the distance transform gives an exact Euclidean inward shave following
    the footprint's actual shape (not a rectangle crop), zeroing every pixel
    within `px` of the boundary. `px <= 0` is a no-op.

    No hole-filling: `place_image` writes every output pixel by projecting
    the (gap-free) source rectangle, so the footprint is a solid, simply-
    connected region — the projection cannot manufacture interior holes, and
    the pedestal-normalized masters carry a ~0.005 floor so there are no
    exact-zero *interior* values to erode around either. Distance-to-nearest-
    zero therefore already measures distance to the single outer boundary,
    which is the whole point of the shave. Dropping the global
    `binary_fill_holes` (May-2026 addition) is bit-identical on real data.

    **Erodes IN PLACE and in parallel.** The footprint `mask` is snapshotted
    from the pre-erosion image so every block reads a stable footprint (a
    block's halo must not observe a neighbour that's already been eroded);
    the float pixels are then zeroed in place, block by block, across a thread
    pool. `cv2.distanceTransform` releases the GIL and blocks write disjoint
    slices, so this turns the erosion from a single-threaded full-canvas pass
    (its own `dist` + `where` + `astype` copies, ~2–3× the canvas in RAM) into
    a many-core pass whose only extra allocation is the uint8 `mask` plus a
    handful of small per-block temporaries."""
    if px <= 0:
        return image
    from concurrent.futures import ThreadPoolExecutor

    H, W = image.shape
    mask = (image != 0).astype(np.uint8)
    halo = px + _EROSION_HALO_EXTRA

    def erode_block(y0: int, x0: int) -> None:
        y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
        hy0, hx0 = max(0, y0 - halo), max(0, x0 - halo)
        hy1, hx1 = min(H, y1 + halo), min(W, x1 + halo)
        sub = mask[hy0:hy1, hx0:hx1]
        if not sub.any():
            image[y0:y1, x0:x1] = 0.0        # block wholly outside footprint
            return
        if sub.all():
            return                            # block wholly interior -> keep
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        iy, ix = y0 - hy0, x0 - hx0
        di = dist[iy:iy + (y1 - y0), ix:ix + (x1 - x0)]
        image[y0:y1, x0:x1][di < px] = 0.0

    coords = [(y0, x0) for y0 in range(0, H, tile) for x0 in range(0, W, tile)]
    with ThreadPoolExecutor() as ex:
        list(ex.map(lambda c: erode_block(*c), coords))
    return image


def _place_image_narrow(args, kwargs):
    """Cache-key hook: project `config` to its only dependency here,
    `edge_erosion_px`, in its arg slot, beside how tiles are projected
    (`PROJECTION`). `config` is a literal that sits BEFORE the trailing
    `image_metadata` data-dependency (the graph appends dep results last),
    so it's the second-to-last positional."""
    mosaic, target, filter, viewbox, config, image_metadata = args
    return (mosaic, target, filter, viewbox,
            config.edge_erosion_px, PROJECTION, image_metadata), kwargs


# ephemeral: a multi-GB reprojection whose ONLY consumer is the merge that
# immediately follows it; CPU-cheap to re-derive.
@node(
    ephemeral=True,
    cache_key_narrow=_place_image_narrow,
    parameters=("placement",),
    auto_memory=True,
    # Reprojected into the mosaic's Mercator viewbox: non-square pixels, can't
    # solve. (A Target's viewbox is now gnomonic-with-rotation, which IS a valid
    # TAN frame with square pixels, so single-field placements could carry a
    # real WCS — worth revisiting, but flipping this re-keys every placement.)
)
def place_image(
    mosaic: Mosaic, target: Target, filter: str, viewbox: Viewbox,
    config: ProcessingConfig, image_metadata: ImageMetadata, *, out: TiffFilePath,
) -> Produced:
    """Project one panel's master into the mosaic's viewbox, then erode
    its valid-data edge.

    Pipeline-agnostic: the canvas is fully captured by the `viewbox`
    and the pixels by the upstream master. place_image just projects
    whatever it's given. The on-disk filename includes a viewbox
    content-hash prefix, so pipelines on different canvases land in
    distinct files.

    Takes the whole `config`; the cache key is narrowed to just
    `edge_erosion_px` (the only field this op depends on)."""
    assert image_metadata.plate_solution is not None, (
        f"place_image requires a plate solution on {image_metadata.filename}, "
        "but it has none. The pipeline must pass it through "
        "metadata.solve_nodes.plate_solve_image (or inherit_plate_solution)."
    )
    log.info("Placing image", mosaic=str(mosaic), target=str(target),
             filter=filter, filename=image_metadata.filename, viewbox=str(viewbox))

    wcs = WCS(image_metadata.plate_solution.header)
    interp, source_shape = _make_interpolator(image_metadata.filename)

    # Project only the tiles the source footprint actually covers, into a
    # bbox-sized buffer, then stream a full-canvas TIFF by lazily embedding that
    # bbox on a black canvas — so RSS stays at bbox size, not the ~9 GB gigapixel
    # canvas that most panels barely touch. The file on disk is byte-identical
    # to the old full-canvas write; only the peak memory changes.
    bbox = _footprint_tile_bbox(wcs, viewbox, source_shape)
    if bbox is None:
        raise ProjectionFailedException(
            f"Source for target {target.stable_hash} in mosaic "
            f"{mosaic.stable_hash} ({filter}) projects entirely off the "
            f"viewbox — likely a WCS or viewbox mismatch."
        )
    image, y0_px, x0_px = _project_in_tiles(viewbox, interp, wcs, tile_range=bbox)
    _assert_footprint_within_bbox(image, y0_px, x0_px, viewbox)
    image = _erode_edges(image, config.edge_erosion_px)

    if not np.any(image):
        raise ProjectionFailedException(
            f"Placed image for target {target.stable_hash} in mosaic "
            f"{mosaic.stable_hash} ({filter}) is entirely blank. This "
            f"likely indicates a WCS or viewbox mismatch."
        )

    # bbox-on-disk: persist only the projected bbox pixels + the bbox's (x, y)
    # offset and the canvas size (in the header), NOT a full-canvas embed. The
    # OSS/Subframe mergers read the small array + offset directly (no full-canvas
    # decompress).
    write_placed_panel(
        out, image,
        offset_xy=(x0_px, y0_px),
        canvas_size=(viewbox.num_pixels_x, viewbox.num_pixels_y),
        metadata={"FILTER": filter, "STBLHASH": target.stable_hash},
    )
    # A placed image is one panel by definition; merges sum their inputs.
    from mosaics.merging import PANEL_COUNT
    log.info("Place image complete", target=target.stable_hash, filter=filter)
    return Produced(out, sections={PANEL_COUNT: 1})
