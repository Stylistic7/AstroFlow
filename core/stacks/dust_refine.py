"""A run's dust-mote shadows at full resolution.

The fold (`stacks/dust_epochs.py`) finds the motes and decides the epochs on
8 px block maps, where a shadow's edge is two samples wide: a profile read
there misses the edge by a pixel or two, which at 1.2 % of the sky per pixel
of edge left a 1-2 % ring at every deep mote in a corrected master
(2026-12-01). The epoch still says which motes exist and roughly where. This
reads, for each of them, a cutout of the run's own subs, flattens each
against the sky beyond the shadow, medians them across the run, and fits the
centre to a quarter pixel and the dip per 1 px of radius: the model the
stacker folds into that run's flat (`stacks.calibration_selection.calibrate`)."""
import numpy as np
import structlog
from astropy.io import fits
from scipy import ndimage

from decorators import node
from stacks.dust_epochs import MIN_DEPTH, QUANTUM, TOLERANCE, Mote, MoteModel
from stacks.dust_runs import BLOCK, PEDESTAL_PER_OFFSET
from stacks.run import Run

log = structlog.get_logger()

MAX_SUBS = 48        # subs read per run, evenly spaced over the night: their median reads a 1 px annulus to ~0.1 % of the sky
MIN_SUBS = 4         # fewer cannot median their stars out or read a core to half a percent: the epoch's shadow stays
MARGIN = 2.5         # the cutout reaches this many extents from the centre ...
MIN_HALF = 160       # ... and at least this many px, so the sky beyond the shadow is well sampled
FAR = 1.3            # the sky reference is the smooth of what lies beyond this many extents
POS_QUANTUM = 0.25   # px: a refined centre is rounded to this, an extent to 1 px
SETTLE = 8           # px of radius over which the dip must stay under 2 % of the core for the shadow to have ended
STAR_SIGMA = 4.0     # a pixel this many noise sigmas above the sky reference is a star: masked. A ratio, as the
                     # block maps use, would clip the bright half of a sub's 6 % per-pixel noise and bias the median
EDGE = 0.25          # a shadow's edge spans about this fraction of its extent


def worth_refining(m: Mote, edge: float = EDGE) -> bool:
    """Whether the fold's block sampling can miss `m`'s edge by more than
    TOLERANCE: a block across an edge of depth / (`edge` x extent) per pixel.
    A sharp mote (19 % over 48 px) misses by 12 % and must be read per run;
    a soft one (1 % over 300 px) by 0.1 %, and there the pooled epoch
    profile, from every night, beats a single run's noisy read of a
    low-contrast shadow (first pass, 2026-12-01: soft motes refined to 0.7-1.6x
    the epoch's depth)."""
    return m.extent > 0 and m.depth * BLOCK / (edge * m.extent) >= TOLERANCE


def _cutout(path, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """A sub's pixels in [y0:y1, x0:x1], reading only that window of a FITS."""
    if str(path).lower().endswith((".fit", ".fits", ".fts")):
        with fits.open(path, memmap=False, do_not_scale_image_data=True) as hdul:
            hdu = hdul[0]
            data = np.asarray(hdu.section[y0:y1, x0:x1], np.float32)
            return data * float(hdu.header.get("BSCALE", 1.0)) + float(hdu.header.get("BZERO", 0.0))
    from file_io.generic import read_image
    return np.asarray(read_image(path), np.float32).squeeze()[y0:y1, x0:x1]


def shadow(cutouts: list, cx: float, cy: float, extent: float, star_sigma: float = STAR_SIGMA) -> np.ndarray:
    """The run's shadow map (1.0 = no dust) about (cx, cy), in cutout
    coordinates: each cutout over the smooth of its own sky beyond FAR
    extents (the shadow does not dent its reference; stars are masked out of
    it in a second pass), stars masked at STAR_SIGMA of the sub's own noise,
    the median across the run."""
    yy, xx = np.mgrid[: cutouts[0].shape[0], : cutouts[0].shape[1]]
    far = (np.hypot(xx - cx, yy - cy) > FAR * extent).astype(np.float32)
    sigma = max(float(extent), 24.0)
    maps = []
    for c in cutouts:
        w = far
        for _ in range(2):
            ref = ndimage.gaussian_filter(c * w, sigma) / np.maximum(ndimage.gaussian_filter(w, sigma), 1e-6)
            resid = c - ref
            noise = 1.4826 * float(np.median(np.abs(resid[far > 0])))
            bad = (c <= 0) | (ref <= 0) | (resid > star_sigma * noise)
            w = far * (~bad).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = c / ref
        r[bad] = np.nan
        maps.append(r)
    with np.errstate(all="ignore"):
        s = np.nanmedian(np.stack(maps), axis=0)
    return np.where(np.isfinite(s), s, 1.0).astype(np.float32)


def radial(s: np.ndarray, cx: float, cy: float, extent: float) -> tuple[np.ndarray, float, tuple[float, float]]:
    """The dip (1 - s) per 1 px of radius about the dip's centroid, refined
    three times within 0.75 extents, and the extent: the first radius past
    half the old one where the dip stays under 2 % of the core for SETTLE px."""
    yy, xx = np.mgrid[: s.shape[0], : s.shape[1]]
    dip = 1.0 - s.astype(np.float64)
    pos = np.clip(dip, 0, None)
    for _ in range(3):
        w = pos * (np.hypot(xx - cx, yy - cy) <= 0.75 * extent)
        tot = float(w.sum())
        if tot <= 0:
            break
        cx, cy = float((w * xx).sum() / tot), float((w * yy).sum() / tot)
    d = np.hypot(xx - cx, yy - cy)
    rmax = int(min(cx, cy, s.shape[1] - 1 - cx, s.shape[0] - 1 - cy))
    # sample k is the median within half a pixel of radius k: what the
    # renderer places at radius k (binning by floor would sit it half a
    # pixel out, 0.7 % of the sky at a sharp edge)
    bins = np.round(d).astype(int)
    prof = np.array([float(np.median(dip[bins == r])) if np.any(bins == r) else np.nan for r in range(rmax)])
    ok = np.isfinite(prof)
    prof = np.interp(np.arange(rmax), np.flatnonzero(ok), prof[ok]) if ok.any() else np.zeros(rmax)
    prof = ndimage.median_filter(prof, size=3, mode="nearest")
    # the shadow is read against the sky just beyond it: the reference under
    # the mote is an extrapolation, and nebula a percent above or below it
    # would float the whole profile (and never let its end be found)
    lo, hi = int(1.2 * extent), int(min(1.5 * extent, rmax))
    floor = float(np.median(prof[lo:hi])) if hi > lo else 0.0
    prof = prof - floor
    core = float(np.median(dip[d < 4.0])) - floor  # the core from ~50 px, not the 3 of the innermost ring
    prof[:2] = core
    ext = float(min(rmax - 1, 1.5 * extent))
    for r in range(int(0.5 * extent), rmax - SETTLE):
        if prof[r:r + SETTLE].max() < 0.02 * core:
            ext = float(r)
            break
    prof = np.clip(prof, 0, None)
    prof[int(ext) + 1:] = 0.0
    return prof, ext, (cx, cy)


def refine_motes(frames: list, model: MoteModel, run: str = "", max_subs: int = MAX_SUBS, min_subs: int = MIN_SUBS,
                 star_sigma: float = STAR_SIGMA, edge: float = EDGE) -> MoteModel:
    """`model`'s motes with their shadows read off `frames` — `(path,
    header)` pairs of one run's subs, pedestal removed as the maps do — at
    full resolution: the run's own model. A soft mote keeps the epoch's
    shadow (`worth_refining`), and so does one the run cannot read: fewer
    than MIN_SUBS subs, a dip under MIN_DEPTH or off the epoch's by more than
    a factor of two (noise, not dust), a shadow that never ends inside the
    cutout, or a centre too close to the frame's edge."""
    frames = sorted(frames, key=lambda f: str(f[0]))
    if len(frames) < min_subs:
        log.info("dust motes kept: too few subs to refine", run=run[:8], subs=len(frames))
        return MoteModel.of(model.motes, epoch=model.epoch, final=model.final, error=model.error, run=run)
    if len(frames) > max_subs:
        frames = [frames[i] for i in np.round(np.linspace(0, len(frames) - 1, max_subs)).astype(int)]
    first = frames[0][1]
    height, width = int(first["NAXIS2"]), int(first["NAXIS1"])
    motes, record = [], []
    for m in model.motes:
        if not worth_refining(m, edge):
            motes.append(m)
            record.append({"x": m.x, "y": m.y, "epoch_depth": round(m.depth, 4), "extent": m.extent, "kept_epoch": True, "soft": True})
            continue
        half = int(max(MARGIN * m.extent, MIN_HALF))
        x0, x1 = max(0, int(m.x) - half), min(width, int(m.x) + half)
        y0, y1 = max(0, int(m.y) - half), min(height, int(m.y) + half)
        cuts = [_cutout(p, y0, y1, x0, x1) - PEDESTAL_PER_OFFSET * float(h.get("OFFSET", 0) or 0) for p, h in frames]
        s = shadow(cuts, m.x - x0, m.y - y0, m.extent, star_sigma)
        prof, ext, (cx, cy) = radial(s, m.x - x0, m.y - y0, m.extent)
        core = float(prof[:2].mean())
        room = min(cx, cy, s.shape[1] - 1 - cx, s.shape[0] - 1 - cy)
        usable = (bool(np.isfinite(core)) and MIN_DEPTH <= core and 0.5 * m.depth <= core <= 2.0 * m.depth
                  and room >= 1.5 * m.extent + SETTLE and ext < 1.5 * m.extent - 1)
        refined = Mote(x=round((cx + x0) / POS_QUANTUM) * POS_QUANTUM, y=round((cy + y0) / POS_QUANTUM) * POS_QUANTUM,
                       extent=float(round(ext)), profile=tuple(float(round(v / QUANTUM) * QUANTUM) for v in prof[: int(ext) + 1]),
                       step=1.0)
        motes.append(refined if usable else m)
        record.append({"x": m.x, "y": m.y, "epoch_depth": round(m.depth, 4), "depth": round(core, 4), "extent": ext,
                       "shift_px": [round(cx + x0 - m.x, 2), round(cy + y0 - m.y, 2)], "kept_epoch": not usable})
    log.info("dust motes refined", run=run[:8], subs=len(frames), motes=record)
    return MoteModel.of(motes, epoch=model.epoch, final=model.final, error=model.error, run=run)


@node(num_cpus=1, resources={"diskcache": 0.001})
def refine_run_motes(run: Run, model: MoteModel, min_subs: int, max_subs: int, star_sigma: float, edge: float) -> MoteModel:
    """The epoch `model`'s motes with `run`'s own shadows (`refine_motes`).
    Head-pinned like every reader of raw subs. The thresholds are arguments
    so that a change to them moves this node's key (`calibrate` passes the
    module's constants): the first pass kept reusing refinements made
    before the four-sub gate and the sharp-only rule existed, because only
    this body is hashed, never the helpers it calls. A change to the
    helpers' METHOD still needs an edit here to re-key."""
    return refine_motes([(m.filename, m.header) for m in run.metadata.values()], model, run=run.content_hash,
                        max_subs=max_subs, min_subs=min_subs, star_sigma=star_sigma, edge=edge)
