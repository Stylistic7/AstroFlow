"""The All-Sky Image's nodes: sky offsets per master, one region at a time,
then the filter's manifest.

Every argument is positional (a node called in a trace takes no keywords),
the `Sky` comes first so products and concerns file under it, and the
parameter named `filter` is what routes the deliverable.

Every result carries the identity the trace predicted for it: a region or
a manifest through the content hash stamped in its file, a pair table or
the offsets through a `content_hash` field the cache layer sets to the
node's call hash. A region no master lands on is still written, with no
tiles, and the manifest leaves it out: the trace predicts every path, the
sweep keeps every file, nothing is None at run time that was a handle in
the trace.

The sky is kept out of every node's cache key (`_without_sky`): a node keys
on what it reads, the masters and measurements it is handed, so two
pipelines whose masters are the same share the sky they make, and a filter
whose roster changes re-keys only what the change reaches.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog

from allsky import reduce as rd
from allsky import regions as rg
from allsky.sky import Sky
from decorators import node
from file_io.sidecar import get_section
from file_io.types import FitsFilePath, Produced
from metadata.classes import ImageMetadata
from stacks.post_processing.background_pedestal import DEFAULT_PEDESTAL

log = structlog.get_logger()

SECTION = "sky"             # the manifest's sidecar section
REGION_SECTION = "sky_region"


def _without_sky(args, kwargs):
    """Cache-key hook: everything but the sky, which routes and names only."""
    return tuple(args[1:]), kwargs


@dataclass(frozen=True)
class PairTable:
    """One master's sky differences against its neighbours, keyed
    `"<a>|<b>"` by content hash as `[difference, pixels]`, and its noise by
    content hash. `content_hash` is the measuring node's call hash."""
    pairs: dict
    sigma: dict
    content_hash: str = ""


@dataclass(frozen=True)
class SkyOffsets:
    """One additive offset per master, by content hash. `content_hash` is
    the solving node's call hash."""
    offsets: dict
    content_hash: str = ""


def open_master(meta: ImageMetadata) -> rd.Master | None:
    """The reducer's view of a post-processed master, or None when it has no
    usable noise. A master whose sidecar measured no PSF (a star-removed
    shared master) is taken as Nyquist-sampled: FWHM = 2 pixels. The pedestal
    every post-processed master carries at DEFAULT_PEDESTAL is its initial
    offset, so the sky's zero sits near zero flux."""
    path = Path(meta.filename)
    try:
        m = rd.open_master(path)
    except ValueError:
        probe = rd.open_master(path, psf_fwhm=1.0)
        m = dataclasses.replace(probe, fwhm_arcsec=2.0 * probe.pixel_arcsec)
    if not (np.isfinite(m.sigma) and m.sigma > 0):
        return None
    return dataclasses.replace(m, offset=DEFAULT_PEDESTAL * m.scale)


@node(num_cpus=1, auto_memory=True, cache_key_narrow=_without_sky)
def measure_master_pairs(sky: Sky, master: ImageMetadata, *neighbours: ImageMetadata) -> PairTable:
    """This master's sky difference against each neighbour it overlaps and its
    own noise: what the filter's offset solve adds up. The recipe hands each
    pair to one of its two masters, so no pair is measured twice."""
    a = open_master(master)
    if a is None:
        return PairTable({}, {})
    pairs = {}
    for other in neighbours:
        b = open_master(other)
        if b is None:
            continue
        d, n = rd.pair_difference(a, b)
        if d is not None:
            pairs[f"{master.content_hash}|{other.content_hash}"] = [d, n]
    return PairTable(pairs, {master.content_hash: a.sigma})


@node(cache_key_narrow=_without_sky)
def solve_sky_offsets(sky: Sky, filter: str, *measured: PairTable) -> SkyOffsets:
    """One additive offset per master (by content hash) from every measured
    pair, the reducer's solve: a reference per connected group pinned at zero,
    quantised to a twentieth of each master's noise."""
    pairs_by_key: dict[str, list] = {}
    sigma: dict[str, float] = {}
    for m in measured:
        pairs_by_key.update(m.pairs)
        sigma.update(m.sigma)
    ids = sorted(sigma)
    index = {cid: i for i, cid in enumerate(ids)}
    pairs = []
    for key, (d, n) in pairs_by_key.items():
        a, b = key.split("|")
        if a in index and b in index:
            pairs.append((index[a], index[b], d, n))
    if not ids:
        return SkyOffsets({})
    offsets = rd.solve_offsets(ids, [sigma[i] for i in ids], pairs)
    log.info("sky offsets solved", filter=filter, masters=len(ids), pairs=len(pairs))
    return SkyOffsets({cid: float(o) for cid, o in zip(ids, offsets)})


@node(num_cpus=2, auto_memory=True, scheduling_strategy="SPREAD", cache_key_narrow=_without_sky)
def coadd_region(sky: Sky, filter: str, region: int, order: int, offsets: SkyOffsets,
                 *masters: ImageMetadata, out: FitsFilePath) -> Produced:
    """Every tile of one region the masters reaching it cover, by proper
    coaddition, with the region's pyramid, in one FITS; a region none lands on
    is written with no tiles. The viewer reads the regions themselves
    (`allsky.manifest_map`), so the sweep keeps them as products
    (`orphan_sweep.KEPT_OPS`), never as working values."""
    used, opened = [], []
    for meta in masters:
        m = open_master(meta)
        if m is None:
            continue
        used.append(meta)
        opened.append(dataclasses.replace(m, offset=m.offset + offsets.offsets.get(meta.content_hash, 0.0)))
    tiles, psf = rg.coadd_region_tiles(region, order, opened) if opened else ({}, {})
    rg.write_region(out, region, order, tiles, psf, cards={"FILTER": filter, "SKY": sky.stable_hash})
    return Produced(out, sections={REGION_SECTION: {
        "filter": filter, "region": region, "order": order, "tiles": len(tiles),
        "masters": [{"id": meta.content_hash, "fwhm_arcsec": m.fwhm_arcsec, "weight": m.weight(),
                     "offset": m.offset}
                    for meta, m in zip(used, opened)],
    }})


@node(final=True, display="Sky", cache_key_narrow=_without_sky)
def publish_sky(sky: Sky, filter: str, *regions: ImageMetadata, out: FitsFilePath) -> Produced:
    """The filter's manifest over every region holding tiles
    (`allsky.manifest`): the product the viewer and the HiPS facade read."""
    from allsky.manifest import write_manifest
    summary = write_manifest(out, filter, sky.stable_hash,
                             [(Path(m.filename), m.content_hash) for m in regions])
    log.info("sky published", filter=filter, regions=summary["regions"], masters=len(summary["masters"]))
    return Produced(out, sections={SECTION: summary})
