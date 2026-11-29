"""A mosaic's neighbours: overlapping targets from outside it, and which
of them are foreign (every stack a shared master)."""
import datetime

from frozendict import frozendict
from spherical_geometry.polygon import SingleSphericalPolygon

from attributes.astrometric_attributes import healpix_cells_from_poly
from cache.context_ref import ContextRef
from mosaics import neighbours as nb
from mosaics.types import MosaicsDict
from stacks.composite_stack import StacksDict
from stacks.types import StackHash
from targets.types import Target, TargetHash
from units import ArcsecondsPerPixel, Degrees, Radians

_DATE = datetime.datetime(2024, 2, 5, 16, 29, 43)


def _poly(ra0, ra1, dec0=-1, dec1=1):
    return SingleSphericalPolygon.from_radec([ra0, ra1, ra1, ra0], [dec0, dec0, dec1, dec1])


def _target(name, ra0, ra1):
    fp = _poly(ra0, ra1)
    ra = (ra0 + ra1) / 2
    return Target(name=name, stable_hash=TargetHash(name), content_hash=name, oldest_date=_DATE, newest_date=_DATE,
                  stack_ids=(StackHash(name + "-s"),), center=(Degrees(ra), Degrees(0.0)),
                  stable_center=(Degrees(ra), Degrees(0.0)), image_scale=ArcsecondsPerPixel(2.0),
                  rotation_angle=Radians(0.0), footprint=fp, healpix_cells=healpix_cells_from_poly(fp),
                  projected_footprints=frozendict())


class _Ref(ContextRef):
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class _Mosaic:
    def __init__(self, *targets):
        self.target_ids = tuple(t.stable_hash for t in targets)
        self.footprint = targets[0].footprint
        for t in targets[1:]:
            self.footprint = self.footprint.union(t.footprint)
        self.healpix_cells = tuple(sorted({c for t in targets for c in t.healpix_cells}))


class _Foreign:
    pass


def test_footprints_overlap_needs_a_real_share_of_the_smaller_footprint():
    a = _poly(100, 104)
    assert nb.footprints_overlap(a, _poly(102, 106))             # half of each
    assert nb.footprints_overlap(a, _poly(103, 110, -3, 3))      # a quarter of the smaller
    assert not nb.footprints_overlap(a, _poly(103.97, 108))      # a sliver
    assert not nb.footprints_overlap(a, _poly(110, 114))         # apart


def test_neighbours_are_the_overlapping_targets_outside_the_mosaic(monkeypatch):
    import stacks.foreign
    monkeypatch.setattr(stacks.foreign, "is_foreign", lambda s: isinstance(s, _Foreign))
    own = [_target("p1", 100, 104), _target("p2", 103, 107)]
    mdw, mine, far = _target("mdw", 101, 106), _target("mine", 105, 109), _target("far", 150, 154)
    mosaics = MosaicsDict({"m": _Ref(_Mosaic(*own))})
    targets = {t.stable_hash: _Ref(t) for t in (*own, mdw, mine, far)}
    stacks = StacksDict({t.stack_ids[0]: _Ref(_Foreign() if t is mdw else object()) for t in (*own, mdw, mine, far)})
    body = nb.mosaic_neighbours._function
    while hasattr(body, "__wrapped__"):        # the bare function: no Ray, no profile record
        body = body.__wrapped__
    assert body(mosaics, targets, stacks) == {"m": (("mdw", True), ("mine", False))}

