"""A mosaic's neighbours: the targets outside it whose footprints overlap
it, whatever their optical train, with whether each is foreign (every
stack a shared master). A mosaic's own panels are the same train by
`targets_overlap`; a pipeline that coadds across trains
(`pipelines.framework.register(admits_foreign=True)`) takes its extra
panels from here. Computed once per pass from the identified mosaics and
targets, like the mosaics themselves.
"""
from __future__ import annotations

import ray
import structlog
from beartype import beartype

from cache.context_ref import ContextRef
from context import context
from decorators import node
from mosaics.types import MosaicsDict
from stacks.composite_stack import Stack
from stacks.types import StackHash
from targets.types import Target, TargetHash

log = structlog.get_logger()
MIN_AREA_FRAC = 0.03      # as targets_overlap: enough overlap to level-match, not a corner graze


def footprints_overlap(a, b, min_area_frac: float = MIN_AREA_FRAC) -> bool:
    """Whether footprints `a` and `b` share at least `min_area_frac` of the
    smaller (the geometry of `mosaics.identification.targets_overlap`,
    without its same-train test). A mosaic's footprint is the union of its
    panels', a target's one polygon; both are compared as multi-part
    polygons, which is the form the library intersects across kinds."""
    from spherical_geometry.polygon import MalformedPolygonError, SphericalPolygon
    from mosaics.identification import _sampled_overlap_frac
    a = a if isinstance(a, SphericalPolygon) else SphericalPolygon([a])
    b = b if isinstance(b, SphericalPolygon) else SphericalPolygon([b])
    if not a.intersects_poly(b):
        return False
    try:
        inter = a.intersection(b)
    except MalformedPolygonError:
        return _sampled_overlap_frac(a, b) >= min_area_frac
    polys = list(inter.polygons)
    if not polys:
        return False
    inter = max(polys, key=lambda p: p.area())
    return bool(inter.area() / max(min(a.area(), b.area()), 1e-30) >= min_area_frac)


def _all_foreign(target: Target, stacks: dict) -> bool:
    from stacks.foreign import is_foreign
    return all(is_foreign(stacks[sid].get()) for sid in target.stack_ids)


@node
def mosaic_neighbours(mosaics: MosaicsDict, targets: dict[TargetHash, ContextRef[Target]],
                      stacks: dict[StackHash, ContextRef[Stack]]) -> dict:
    """`{mosaic id: ((target id, foreign), ...)}` for every mosaic with a
    neighbour: targets outside it whose footprint overlaps it. HEALPix cells
    prefilter the candidates; the footprints decide."""
    resolved = {k: ref.get() for k, ref in targets.items()}
    out: dict = {}
    for mid, mref in mosaics.items():
        mosaic = mref.get()
        members = set(mosaic.target_ids)
        cells = set(mosaic.healpix_cells)
        hits = []
        for tid, target in resolved.items():
            if tid in members or not (cells & set(target.healpix_cells)):
                continue
            if footprints_overlap(mosaic.footprint, target.footprint):
                hits.append((tid, _all_foreign(target, stacks)))
        if hits:
            out[mid] = tuple(sorted(hits))
    log.info("mosaic neighbours", mosaics=len(out), neighbours=sum(len(v) for v in out.values()))
    return out


@ray.remote(num_cpus=0.1)
@beartype
def store_mosaic_neighbours(neighbours: dict) -> dict:
    context.mosaic_neighbours = neighbours
    return neighbours


def foreign_neighbours(mosaic) -> tuple[Target, ...]:
    """The foreign targets overlapping `mosaic`, as a pipeline's extra panels."""
    entries = (context.mosaic_neighbours or {}).get(mosaic.stable_hash, ())
    return tuple(context.targets[tid].get() for tid, foreign in entries if foreign)
