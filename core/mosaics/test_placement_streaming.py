"""The bbox-streaming place_image path must be bit-identical to projecting the
whole canvas. `place_image` no longer materializes the full ~9 GB mosaic canvas:
it projects only the footprint's tile bbox and lazily embeds it on a black
canvas at write time. These tests prove the reconstructed full canvas equals the
old full-canvas projection pixel-for-pixel — the same guarantee
`test_edge_erosion` makes for the tiled erosion."""
import numpy as np
import pytest

from mosaics.types import Viewbox
from mosaics.placement.astroflow import (
    _project_in_tiles, _erode_edges, _footprint_tile_bbox,
    _assert_footprint_within_bbox,
)
# Reuse the synthetic WCS / viewbox / interpolator builders.
from mosaics.test_placement import (
    _make_tan_wcs, _make_viewbox_for_wcs, _make_interpolator,
)

_TILE = 128


# Chunking is a placement detail now, so shrink it here rather than
# passing a size through the viewbox. Autouse fixtures do not cross
# module boundaries, so this repeats test_placement's patch.
@pytest.fixture(autouse=True)
def _small_tiles(monkeypatch):
    import mosaics.placement.astroflow as _placement
    monkeypatch.setattr(_placement, "_TILE_SIZE", _TILE)
_EROSION_PX = 10


def _enlarge_viewbox(vb: Viewbox, pad_tiles: int) -> Viewbox:
    """Pad `vb` by `pad_tiles` whole tiles on every side, so the source
    footprint sits in the interior of a canvas much larger than itself — this
    is what makes the tile-bbox restriction non-trivial (and exercises the
    margins on all four sides)."""
    res = vb.resolution
    pad_px = pad_tiles * _TILE
    num_pixels_x = vb.num_pixels_x + 2 * pad_px
    num_pixels_y = vb.num_pixels_y + 2 * pad_px
    return Viewbox(
        projection=vb.projection,
        x_min=vb.x_min - pad_px * res,
        y_min=vb.y_min - pad_px * res,
        x_span=num_pixels_x * res,
        y_span=num_pixels_y * res,
        resolution=res,
        num_pixels_x=num_pixels_x,
        num_pixels_y=num_pixels_y,
    )


def _reconstruct(panel: np.ndarray, y0: int, x0: int, vb: Viewbox) -> np.ndarray:
    """The panel embedded at (x0, y0) on a black full-canvas image."""
    canvas = np.zeros((vb.num_pixels_y, vb.num_pixels_x), dtype=np.float32)
    canvas[y0:y0 + panel.shape[0], x0:x0 + panel.shape[1]] = panel
    return canvas


def _setup(pad_tiles: int):
    nx, ny = 100, 100
    image = np.tile(np.arange(ny, dtype=np.float64), (nx, 1)).T + 1.0  # row gradient, no zeros
    wcs = _make_tan_wcs(100.0, 0.0, 10.0, nx, ny)
    interp = _make_interpolator(image)
    vb = _enlarge_viewbox(_make_viewbox_for_wcs(wcs, nx, ny), pad_tiles)
    return wcs, interp, vb, (ny, nx)


@pytest.mark.parametrize("pad_tiles", [0, 2, 5])
def test_bbox_streaming_bit_identical_to_full_canvas(pad_tiles):
    wcs, interp, vb, source_shape = _setup(pad_tiles)

    # Reference: project the WHOLE canvas, then erode (the old place_image path).
    full, fy, fx = _project_in_tiles(vb, interp, wcs)
    assert (fy, fx) == (0, 0)
    full_eroded = _erode_edges(full.copy(), _EROSION_PX)

    # Streaming: project only the footprint's tile bbox, erode, reconstruct.
    bbox = _footprint_tile_bbox(wcs, vb, source_shape)
    assert bbox is not None
    panel, y0, x0 = _project_in_tiles(vb, interp, wcs, tile_range=bbox)
    _assert_footprint_within_bbox(panel, y0, x0, vb)  # must not fire
    panel_eroded = _erode_edges(panel.copy(), _EROSION_PX)
    recon = _reconstruct(panel_eroded, y0, x0, vb)

    assert np.array_equal(recon, full_eroded), (
        f"pad_tiles={pad_tiles}: streamed bbox differs from full canvas"
    )
    # And it must actually be the smaller buffer when there's real padding —
    # otherwise the optimization isn't doing anything.
    if pad_tiles > 0:
        assert panel.size < full.size


def test_placed_panel_roundtrip(tmp_path):
    """bbox-on-disk round-trip: `write_placed_panel` stores the bbox pixels +
    offset + canvas size; `read_placed_panel` returns them (what the OSS/Subframe
    mergers consume)."""
    from mosaics.placement.panel_io import write_placed_panel, read_placed_panel

    panel = np.arange(1, 1 + 40 * 30, dtype=np.float32).reshape(30, 40)
    canvas_w, canvas_h, x0, y0 = 200, 150, 64, 32
    src = tmp_path / "panel.tiff"
    write_placed_panel(
        src, panel, offset_xy=(x0, y0), canvas_size=(canvas_w, canvas_h),
        metadata={"FILTER": "Ha"},
    )

    arr, (rx, ry), (rw, rh) = read_placed_panel(src)
    assert np.array_equal(arr, panel)
    assert (rx, ry) == (x0, y0)
    assert (rw, rh) == (canvas_w, canvas_h)


def test_footprint_entirely_off_canvas_returns_none():
    """A source that projects nowhere near the viewbox yields no bbox (the
    caller raises ProjectionFailedException)."""
    nx, ny = 100, 100
    image = np.ones((ny, nx), dtype=np.float64)
    wcs = _make_tan_wcs(100.0, 0.0, 10.0, nx, ny)
    interp = _make_interpolator(image)
    # A viewbox centered on the opposite side of the sky.
    far_wcs = _make_tan_wcs(280.0, 0.0, 10.0, nx, ny)
    vb = _make_viewbox_for_wcs(far_wcs, nx, ny)
    assert _footprint_tile_bbox(wcs, vb, (ny, nx)) is None


def test_no_two_threads_project_through_one_wcs(monkeypatch):
    """An astropy WCS is not safe to share between threads: every tile is
    projected through a copy nobody else is using at that moment."""
    import threading
    import time
    import mosaics.placement.astroflow as placement

    wcs, interp, vb, _shape = _setup(pad_tiles=2)
    in_use, shared, seen, lock = set(), [], set(), threading.Lock()
    real = placement.place_tile

    def watched(viewbox, tile_y, tile_x, tile_wcs, *rest):
        with lock:
            if id(tile_wcs) in in_use:
                shared.append((tile_y, tile_x))
            in_use.add(id(tile_wcs))
            seen.add(id(tile_wcs))
        time.sleep(0.002)   # long enough for the pool to overlap tiles
        try:
            return real(viewbox, tile_y, tile_x, tile_wcs, *rest)
        finally:
            with lock:
                in_use.discard(id(tile_wcs))

    monkeypatch.setattr(placement, "place_tile", watched)
    first, _, _ = _project_in_tiles(vb, interp, wcs)
    assert not shared and id(wcs) not in seen and len(seen) > 1
    again, _, _ = _project_in_tiles(vb, interp, wcs)
    assert np.array_equal(first, again) and first.any()


def _coarse_viewbox(vb: Viewbox, factor: int) -> Viewbox:
    """The same patch of sky on a canvas `factor` times coarser."""
    return Viewbox(
        projection=vb.projection, x_min=vb.x_min, y_min=vb.y_min, x_span=vb.x_span, y_span=vb.y_span,
        resolution=vb.resolution * factor,
        num_pixels_x=vb.num_pixels_x // factor, num_pixels_y=vb.num_pixels_y // factor)


def test_a_canvas_much_coarser_than_its_source_averages_the_source():
    """A subframe on the preview canvas: each canvas pixel spans many source
    pixels. Read at one point, it shows one pixel's noise; averaged first, the
    noise falls by the factor and the level stays."""
    nx = ny = 800
    rng = np.random.default_rng(5)
    image = 1000.0 + rng.normal(0, 40.0, (ny, nx))
    wcs = _make_tan_wcs(100.0, 0.0, 10.0, nx, ny)
    vb = _coarse_viewbox(_make_viewbox_for_wcs(wcs, nx, ny), 8)
    placed, _, _ = _project_in_tiles(vb, _make_interpolator(image), wcs)
    inside = placed[10:-10, 10:-10]
    inside = inside[inside != 0]
    assert inside.size > 5000
    assert abs(inside.mean() - 1000.0) < 1.0
    assert inside.std() < 40.0 / 5          # 8 x 8 blocks: about 40 / 8, never the source's 40


def test_averaging_keeps_every_feature_where_it_was():
    """The block average shifts the source's coordinates by half a block; a
    ramp placed through it reads the same values as the ramp placed at its
    own scale and then reduced."""
    nx = ny = 800
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    image = 100.0 + 2.0 * xx + 3.0 * yy
    wcs = _make_tan_wcs(100.0, 0.0, 10.0, nx, ny)
    fine = _make_viewbox_for_wcs(wcs, nx, ny)
    full, _, _ = _project_in_tiles(fine, _make_interpolator(image), wcs)
    coarse, _, _ = _project_in_tiles(_coarse_viewbox(fine, 8), _make_interpolator(image), wcs)
    # canvas pixel (j, i) of the coarse canvas sits where fine pixel (8j, 8i) does
    h, w = coarse.shape
    expected = full[: h * 8 : 8, : w * 8 : 8]
    both = (coarse[5:-5, 5:-5] != 0) & (expected[5:-5, 5:-5] != 0)
    assert both.sum() > 5000
    # one coarse pixel spans 8 source pixels, 40 units of this ramp; positions are
    # filled in between every 16th pixel, here a sixth of the field apart
    assert np.abs(coarse[5:-5, 5:-5] - expected[5:-5, 5:-5])[both].max() < 1.0


def test_a_canvas_at_the_source_scale_is_not_averaged():
    wcs, interp, vb, _ = _setup(0)
    from mosaics.placement.astroflow import _source_pixels_per_canvas_pixel
    assert int(_source_pixels_per_canvas_pixel(vb, wcs, (0, 1, 0, 1)) + 0.1) == 1
    plain, _, _ = _project_in_tiles(vb, interp, wcs)
    from mosaics.placement.astroflow import place_tile
    assert np.array_equal(plain[:_TILE, :_TILE], place_tile(vb, 0, 0, wcs, interp, False)[2][:plain.shape[0], :plain.shape[1]][:_TILE, :_TILE])


def test_positions_solved_every_sixteenth_pixel_are_the_positions_solved_at_each():
    """On a coarse canvas the plate solution is evaluated on a grid and filled
    in between (`_place_coarsely`). Filled in, the source positions are the
    ones evaluated pixel by pixel to a twentieth of a canvas pixel, here with
    the grid's points a sixth of a 10 degree field apart at declination 60:
    far coarser than a preview's, whose points are a tenth of a degree apart."""
    from mosaics.placement import astroflow
    nx = ny = 800
    wcs = _make_tan_wcs(100.0, 60.0, 10.0, nx, ny)
    vb = _coarse_viewbox(_make_viewbox_for_wcs(wcs, nx, ny), 8)
    size = astroflow._TILE_SIZE
    points = int(np.ceil(size / astroflow._COARSE_STEP)) + 1

    def solved(steps, stride):
        span = np.arange(steps) * stride * vb.resolution
        xx, yy = np.meshgrid(vb.x_min + span, vb.y_min + span, indexing="xy")
        ras, decs = vb.projection.unproject(xx, yy)
        return wcs.all_world2pix(np.degrees(ras), np.degrees(decs), 0, quiet=True)

    exact_x, exact_y = solved(size, 1)
    grid_x, grid_y = solved(points, astroflow._COARSE_STEP)
    assert np.abs(astroflow._between(grid_x, size) - exact_x).max() < 8 / 20     # 8 source pixels to a canvas pixel
    assert np.abs(astroflow._between(grid_y, size) - exact_y).max() < 8 / 20


def test_a_coarse_canvas_holds_no_data_outside_the_source():
    """Beyond the source's outermost pixels the coarse placement writes the
    no-data zero, never a value faded towards it."""
    nx = ny = 800
    image = np.full((ny, nx), 1000.0)
    wcs = _make_tan_wcs(100.0, 0.0, 10.0, nx, ny)
    vb = _coarse_viewbox(_enlarge_viewbox(_make_viewbox_for_wcs(wcs, nx, ny), 1), 8)
    placed, _, _ = _project_in_tiles(vb, _make_interpolator(image), wcs)
    assert (placed == 0).sum() > 1000 and (placed != 0).sum() > 5000
    assert np.abs(placed[placed != 0] - 1000.0).max() < 0.01
