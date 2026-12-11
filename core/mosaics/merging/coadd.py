"""Proper coaddition as a mosaic merge: every panel's layers combined with
the Fourier-space coadd the all-sky reducer uses (`allsky/coadd.py`), so
panels of different depths, pixel scales and point-spread functions
combine without seams in the stars.

Where the feathered merge (`oss.py`) blends panels by distance to their
edges, this merge weights each panel by its depth, `1/σ²`, cross-correlates
it with its own PSF and whitens the sum, so a sharp panel keeps its detail,
a deep panel its depth, and the result has one well-defined PSF per place
(written as PSFFWHM, arcseconds). The overlap level solve and the pedestal
are the feathered merge's. The stars layer takes the starless layer's
footprints, weights and PSFs, which it must, since the finishes add the two
layers: between its stars a stars layer is zero, and a zero is not "no
data" there.

A channel's PSF width comes from `channel_psf`, measured on the channel
before star separation (the stars are what a PSF is measured on), and
travels as a `PsfWidth` beside the placed panels. Deconvolution (BXT) is
not run before this merge: a coadd wants the PSF it was given, and
sharpening belongs after it. `ProperCoadd()` is what a pipeline hands
`pipelines.framework.register(merge=...)`.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import ray
from beartype import beartype

from allsky.coadd import coadd_canvas, psf_sigma_cells
from cache.content_hashed import ContentHashed
from decorators import node
from dependency_graph.tracing import IdentityRef, present_terminal, record
from file_io.tiff_file_io import write_tiff_image
from file_io.types import Produced, TiffFilePath
from hashing import hash_list
from metadata.classes import ImageMetadata
from mosaics.merging.oss import (
    PANEL_COUNT, _UNSET_PEDESTAL, _apply_level_offsets, _noise_sigma, _overlap_offsets, _panel_bbox, _panel_count,
    _solve_level_offsets,
)
from mosaics.merging.polish import polish_background
from mosaics.placement.astroflow import place_image
from mosaics.placement.panel_io import read_placed_panel
from mosaics.types import MosaicLike as Mosaic
from mosaics.types import Viewbox

SKYVER = "coadd-2"      # the merge-time maths version; bump to re-key the merges


@beartype
@dataclasses.dataclass(frozen=True)
class PsfWidth(ContentHashed):
    """One channel's PSF FWHM on the sky and its pixel, what the coadd
    needs to know of a panel's optics. NaN when too few stars measured."""
    fwhm_arcsec: float
    pixel_arcsec: float


@node(num_cpus=1, auto_memory=True, sidecar_witness=True)
def channel_psf(channel: ImageMetadata) -> PsfWidth:
    """A channel's PSF width, measured on its own pixels before star
    separation (`metadata.master_analysis.psf_of`)."""
    from file_io.generic import read_image
    from metadata import visibility
    from metadata.master_analysis import NOISE_CROP, pixel_arcsec_of, psf_of
    img = np.asarray(read_image(Path(channel.filename)), np.float32).squeeze()
    h, w = img.shape
    crop = img[max(0, h // 2 - NOISE_CROP // 2):h // 2 + NOISE_CROP // 2, max(0, w // 2 - NOISE_CROP // 2):w // 2 + NOISE_CROP // 2]
    noise = visibility._noise(np.where(np.isfinite(crop), crop, np.nan))
    fwhm_px = psf_of(img, noise)["fwhm_px"]
    solution = channel.plate_solution
    pixel = pixel_arcsec_of(solution.header if solution is not None else None)
    pixel = float(pixel) if pixel else float("nan")
    return PsfWidth(fwhm_arcsec=float(fwhm_px) * pixel if fwhm_px else float("nan"), pixel_arcsec=pixel)


def _window(arr: np.ndarray, x0: int, y0: int, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """`arr`, stored at canvas offset `(x0, y0)`, over the canvas `bbox`
    `(r0, r1, c0, c1)`; zero where the array does not reach."""
    r0, r1, c0, c1 = bbox
    out = np.zeros((r1 - r0, c1 - c0), np.float32)
    sr0, sr1 = max(r0, y0), min(r1, y0 + arr.shape[0])
    sc0, sc1 = max(c0, x0), min(c1, x0 + arr.shape[1])
    if sr0 < sr1 and sc0 < sc1:
        out[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = arr[sr0 - y0:sr1 - y0, sc0 - x0:sc1 - x0]
    return out


def _read_panels(starless_paths, stars_paths=None):
    """Every placed panel once: `(crop, mask, bbox, noise)` per panel in
    canvas coordinates, and the canvas shape. The footprint and the noise
    are the STARLESS panel's (it sits on the pedestal; the eroded edge and
    the outside are zero); with `stars_paths`, the crop is the stars
    panel's pixels over that same footprint."""
    canvas_shape = None
    panels = []
    for i, p in enumerate(starless_paths):
        arr, (x0, y0), (cw, ch) = read_placed_panel(p)
        canvas_shape = (ch, cw)
        tight = _panel_bbox(arr > 0)
        if tight is None:
            panels.append((None, np.zeros((0, 0), bool), None, float("nan")))
            continue
        r0, r1, c0, c1 = tight
        bbox = (y0 + r0, y0 + r1, x0 + c0, x0 + c1)
        crop = np.ascontiguousarray(arr[r0:r1, c0:c1], dtype=np.float32)
        mask = crop > 0
        noise = _noise_sigma(crop, mask)
        if stars_paths is not None:
            stars, (sx0, sy0), _ = read_placed_panel(stars_paths[i])
            crop = np.where(mask, _window(stars, sx0, sy0, bbox), 0.0).astype(np.float32)
        panels.append((crop, mask, bbox, noise))
    return panels, canvas_shape


def _canvas_gain(pixel_arcsec: float, cell_arcsec: float) -> float:
    """What a panel's zero-mean pixel values are multiplied by on the canvas:
    the ratio of the canvas cell's area to the panel's pixel's. Masters are
    flux-calibrated per PIXEL (a star's summed counts match Gaia), so a
    panel with pixels covering more sky holds proportionally more counts
    per pixel of the same nebula, and `place_image` interpolates values
    without rescaling them; the ratio puts every panel's counts per canvas
    cell on one scale, stars and nebula alike. A panel whose pixel is the
    cell's within a tenth of a percent is left as it is (one train)."""
    gain = (cell_arcsec / pixel_arcsec) ** 2
    return 1.0 if abs(gain - 1.0) < 2e-3 else float(gain)


def _rescale_about_the_pedestal(crops, masks, widths, cell: float) -> None:
    """Before the level solve, put each starless panel's counts above the
    house pedestal on the canvas scale (`_canvas_gain`), so the overlap
    differences the solve reads compare like with like: with a coarser
    panel's nebula 2.5x brighter per pixel, the nebulosity would not cancel
    in the differences and the solve would read scene as sky offset."""
    from stacks.post_processing.background_pedestal import DEFAULT_PEDESTAL
    for crop, mask, width in zip(crops, masks, widths):
        if crop is None or not np.isfinite(width.pixel_arcsec):
            continue
        gain = _canvas_gain(width.pixel_arcsec, cell)
        if gain != 1.0:
            np.subtract(crop, np.float32(DEFAULT_PEDESTAL), out=crop, where=mask)
            np.multiply(crop, np.float32(gain), out=crop, where=mask)
            np.add(crop, np.float32(DEFAULT_PEDESTAL), out=crop, where=mask)


def _coadd_layer(out, filter: str, viewbox, inputs, layer: str) -> Produced:
    images = [i for i in inputs if isinstance(i, ImageMetadata)]
    widths = [i for i in inputs if isinstance(i, PsfWidth)]
    n = len(widths)
    assert n >= 1 and len(images) == (n if layer == "starless" else 2 * n), (len(images), n, layer)
    paths = [i.filename.resolve(strict=True) for i in images]
    panels, canvas_shape = _read_panels(paths[:n], None if layer == "starless" else paths[n:])
    cell = math.degrees(viewbox.resolution) * 3600.0
    crops, masks, bboxes, noises = (list(column) for column in zip(*panels))
    pedestal = 0.0
    if layer == "starless" and n > 1:
        _rescale_about_the_pedestal(crops, masks, widths, cell)
        offsets = _solve_level_offsets(n, _overlap_offsets(bboxes, masks, crops))
        pedestal = _apply_level_offsets(crops, masks, offsets, _UNSET_PEDESTAL) or 0.0
    # The coadd's inputs: zero-mean pixels, a depth weight and a PSF width per panel.
    noises = np.array(noises, float)
    fwhms = np.array([w.fwhm_arcsec for w in widths], float)
    fallback_noise = float(np.nanmedian(noises)) if np.isfinite(noises).any() else 1.0
    fallback_fwhm = float(np.nanmedian(fwhms)) if np.isfinite(fwhms).any() else 3.0 * cell
    coadd_inputs, report = [], []
    for image, crop, mask, bbox, width, fwhm, noise in zip(images, crops, masks, bboxes, widths, fwhms, noises):
        if crop is None:
            continue
        if pedestal:
            np.subtract(crop, np.float32(pedestal), out=crop, where=mask)
        fwhm = float(fwhm if np.isfinite(fwhm) else fallback_fwhm)
        noise = float(noise if np.isfinite(noise) and noise > 0 else fallback_noise)
        pixel = width.pixel_arcsec if np.isfinite(width.pixel_arcsec) else cell
        gain = _canvas_gain(pixel, cell)
        if gain != 1.0:
            if not (layer == "starless" and n > 1):      # otherwise rescaled before the level solve
                np.multiply(crop, np.float32(gain), out=crop, where=mask)
            noise *= gain
        coadd_inputs.append((crop, mask, bbox, 1.0 / (noise * noise), psf_sigma_cells(fwhm, pixel, cell)))
        report.append({"panel": image.stable_hash, "fwhm_arcsec": round(fwhm, 3), "pixel_arcsec": round(pixel, 3),
                       "gain": round(gain, 4), "noise": noise, "weight": 1.0 / (noise * noise)})
    mean, _, fwhm_cells = coadd_canvas(coadd_inputs, canvas_shape)
    covered = np.isfinite(mean)
    result = np.where(covered, mean + np.float32(pedestal), 0.0).astype(np.float32)
    if layer == "starless":
        np.maximum(result, np.finfo(np.float32).tiny, out=result, where=covered)   # covered pixels stay above the no-data zero
    else:
        np.maximum(result, 0.0, out=result)
    psf_arcsec = round(fwhm_cells * cell, 4)
    write_tiff_image(Path(out), result, {
        "FILTER": filter, "STBLHASH": hash_list([i.stable_hash for i in images[:n]]), "PIPELINE": "AstroFlow-OSS",
        "LAYER": layer, "SKYVER": SKYVER, "PSFFWHM": psf_arcsec,
    })
    top = max(r["weight"] for r in report)
    print(f"### proper coadd {layer}/{filter}: {len(coadd_inputs)} panels, PSF {psf_arcsec} arcsec, "
          f"relative weights {[round(r['weight'] / top, 3) for r in report]}")
    return Produced(out, sections={PANEL_COUNT: sum(_panel_count(i) for i in images[:n]),
                                   "coadd": {"psf_fwhm_arcsec": psf_arcsec, "panels": report}})


@node(display="Mosaic Starless", final=True, auto_memory=True)   # mosaic projection — non-square pixels
def proper_coadd_images(
    mosaic: Mosaic, filter: str, viewbox: Viewbox, *inputs: ImageMetadata | PsfWidth, out: TiffFilePath,
) -> Produced:
    """The per-filter STARLESS mosaic as the proper coadd of its placed
    panels: the N placed starless layers, then their N `PsfWidth`s, in one
    order. Multi-panel mosaics append `polish_background`."""
    return _coadd_layer(out, filter, viewbox, inputs, "starless")


@node(display="Mosaic Stars", final=True, auto_memory=True)   # mosaic projection — non-square pixels
def proper_coadd_stars(
    mosaic: Mosaic, filter: str, viewbox: Viewbox, *inputs: ImageMetadata | PsfWidth, out: TiffFilePath,
) -> Produced:
    """The STARS-layer twin: the N placed starless layers (footprints and
    depths), the N placed stars layers, then the N `PsfWidth`s; the same
    weights and PSFs as the starless coadd, no level solve."""
    return _coadd_layer(out, filter, viewbox, inputs, "stars")


# ── the scopes: {N× place_image → coadd}, built where the panels are ─────

def _split(targets, rest, groups: int):
    n = len(targets)
    assert len(rest) == groups * n, (len(rest), n, groups)
    return [rest[i * n:(i + 1) * n] for i in range(groups)]


@ray.remote(num_cpus=0.1)
def coadd_scope(mosaic, filter, viewbox, config, targets, *rest, dry_run=False):
    """One filter's `{N× place_image → proper_coadd_images}`; `rest` is the
    N starless layers then their N `PsfWidth`s. See `oss.merge_scope`."""
    del dry_run
    from dependency_graph.classes import Graph
    from dependency_graph.tracing import trace
    layers, widths = _split(targets, rest, 2)

    def _body():
        placed = [place_image(mosaic, t, filter, viewbox, config, c) for t, c in zip(targets, layers)]
        return proper_coadd_images(mosaic, filter, viewbox, *placed, *widths)
    return Graph(trace(_body))


@ray.remote(num_cpus=0.1)
def coadd_polish_scope(mosaic, filter, viewbox, config, targets, *rest, dry_run=False):
    """`coadd_scope` with the global background polish appended; the polish
    is the terminal the caller presents."""
    del dry_run
    from dependency_graph.classes import Graph
    from dependency_graph.tracing import trace
    layers, widths = _split(targets, rest, 2)

    def _body():
        placed = [place_image(mosaic, t, filter, viewbox, config, c) for t, c in zip(targets, layers)]
        return polish_background(mosaic, filter, proper_coadd_images(mosaic, filter, viewbox, *placed, *widths))
    return Graph(trace(_body))


@ray.remote(num_cpus=0.1)
def coadd_stars_scope(mosaic, filter, viewbox, config, targets, *rest, dry_run=False):
    """The stars layer: the starless layers placed as the starless scope
    places them (the same calls, so the same files) for the footprints, the
    stars layers placed without erosion, coadded with no level solve.
    `rest` is N starless layers, N stars layers, N `PsfWidth`s."""
    del dry_run
    from dependency_graph.classes import Graph
    from dependency_graph.tracing import trace
    starless, stars, widths = _split(targets, rest, 3)
    star_config = dataclasses.replace(config, edge_erosion_px=0)

    def _body():
        placed_starless = [place_image(mosaic, t, filter, viewbox, config, c) for t, c in zip(targets, starless)]
        placed_stars = [place_image(mosaic, t, filter, viewbox, star_config, c) for t, c in zip(targets, stars)]
        return proper_coadd_stars(mosaic, filter, viewbox, *placed_starless, *placed_stars, *widths)
    return Graph(trace(_body))


# ── the recipe a pipeline hands register(merge=...) ──────────────────────

def _placed_ref(mosaic, target, filter, viewbox, config, layer) -> IdentityRef:
    return IdentityRef(Path(place_image.filename_fn(mosaic, target, filter, viewbox, config, layer)).stem)


class ProperCoadd:
    """The merge recipe (see `pipelines.framework.merged_channels`): no
    deconvolution before the coadd, each channel's PSF measured, the scopes
    above recorded with the same path arithmetic they run."""
    bxt = False

    def starless(self, mosaic, filter, viewbox, config, entries, polish):
        targets = tuple(t for t, _, _, _ in entries)
        layers = [s for _, _, s, _ in entries]
        widths = [channel_psf(c) for _, c, _, _ in entries]
        placed = [_placed_ref(mosaic, t, filter, viewbox, config, s) for t, _, s, _ in entries]
        merge_path = proper_coadd_images.filename_fn(mosaic, filter, viewbox, *placed, *widths)
        if polish:
            polish_path = polish_background.filename_fn(mosaic, filter, IdentityRef(Path(merge_path).stem))
            handle = record(coadd_polish_scope, mosaic, filter, viewbox, config, targets, *layers, *widths)
            return present_terminal(handle, polish_background, path=polish_path)
        handle = record(coadd_scope, mosaic, filter, viewbox, config, targets, *layers, *widths)
        return present_terminal(handle, proper_coadd_images, path=merge_path)

    def stars(self, mosaic, filter, viewbox, config, entries):
        star_config = dataclasses.replace(config, edge_erosion_px=0)
        targets = tuple(t for t, _, _, _ in entries)
        starless = [s for _, _, s, _ in entries]
        stars = [s for _, _, _, s in entries]
        widths = [channel_psf(c) for _, c, _, _ in entries]
        placed = [_placed_ref(mosaic, t, filter, viewbox, config, s) for t, _, s, _ in entries]
        placed_stars = [_placed_ref(mosaic, t, filter, viewbox, star_config, s) for t, _, _, s in entries]
        stars_path = proper_coadd_stars.filename_fn(mosaic, filter, viewbox, *placed, *placed_stars, *widths)
        handle = record(coadd_stars_scope, mosaic, filter, viewbox, config, targets, *starless, *stars, *widths)
        return present_terminal(handle, proper_coadd_stars, path=stars_path)
