"""The Sky entity, its blocked members and the All-Sky recipe's wiring: pure, no Ray.

    PYTHONPATH=. pytest --noconftest allsky/test_sky.py
"""
import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from allsky.sky import FILTERS, Sky
from allsky.regions import REGION_ORDER
from products.product import object_class, url_type_of


def _stack(sid, content, day, **attrs):
    """A Stack by type alone -- what beartype checks -- with just the fields
    the code under test reads."""
    from stacks.composite_stack import Stack
    s = object.__new__(Stack)
    s.__dict__.update(stable_hash=sid, content_hash=content, oldest_date=datetime.datetime(2026, 1, day),
                      newest_date=datetime.datetime(2026, 1, day, 6), **attrs)
    return s


def test_a_sky_is_named_by_its_filter_and_hashed_by_its_members():
    a, b = _stack("s-b", "c1", 3), _stack("s-a", "c2", 1)
    sky = Sky.of("H", [a, b])
    assert sky.stable_hash == "sky-H" and sky.filter == "H"
    assert sky.stack_ids == ("s-a", "s-b") and sky.foreign_ids == ()
    assert sky.oldest_date == b.oldest_date and sky.newest_date == a.newest_date
    same = Sky.of("H", [b, a])
    assert same.content_hash == sky.content_hash, "membership order is not content"
    grown = Sky.of("H", [a, b, _stack("s-c", "c3", 5)])
    assert grown.content_hash != sky.content_hash and grown.stable_hash == sky.stable_hash
    assert url_type_of(sky) == "sky" and object_class("sky") is Sky
    assert tuple(FILTERS) == ("L", "H", "S", "O", "R", "G", "B")


def test_a_blocked_member_stays_a_member_and_moves_the_content():
    a, b = _stack("s-a", "c1", 1), _stack("s-b", "c2", 2)
    sky = Sky.of("H", [a, b], blocked=["s-b", "gone"])
    assert sky.stack_ids == ("s-a", "s-b") and sky.blocked_ids == ("s-b",), "only a member can be blocked"
    assert sky.content_hash != Sky.of("H", [a, b]).content_hash, "what the sky shows changed"
    assert "1 blocked" in str(sky)


def test_the_recipe_measures_each_pair_once_and_reduces_every_region_reached(monkeypatch):
    import pipelines.all_sky_image as recipe

    def square(ra, dec, half):
        ra_c = [ra - half, ra + half, ra + half, ra - half]
        dec_c = [dec - half, dec - half, dec + half, dec + half]
        return SimpleNamespace(to_radec=lambda: (np.array(ra_c), np.array(dec_c)))

    # Three stacks: two overlapping at 0.4″/px and 2.2″/px, one far away.
    stacks = {
        "s1": _stack("s1", "c1", 1, center=(10.0, 20.0), image_scale=0.4, footprint=square(10.0, 20.0, 0.5)),
        "s2": _stack("s2", "c2", 2, center=(10.5, 20.3), image_scale=2.2, footprint=square(10.5, 20.3, 1.0)),
        "s3": _stack("s3", "c3", 3, center=(200.0, -40.0), image_scale=2.2, footprint=square(200.0, -40.0, 1.0)),
    }
    refs = {k: SimpleNamespace(get=lambda v=v: v) for k, v in stacks.items()}
    monkeypatch.setattr(recipe, "context", SimpleNamespace(stacks=refs))
    calls = {"pairs": [], "offsets": None, "regions": [], "publish": None, "config": []}
    monkeypatch.setattr(recipe, "post_processed_master", lambda stack, cfg: (calls["config"].append(cfg.background_extraction), f"M({stack.stable_hash})")[1])
    monkeypatch.setattr(recipe, "measure_master_pairs", lambda sky, m, *others: (calls["pairs"].append((m, others)), f"P({m})")[1])
    monkeypatch.setattr(recipe, "solve_sky_offsets", lambda sky, f, *measured: (calls.__setitem__("offsets", (f, measured)), "OFF")[1])
    monkeypatch.setattr(recipe, "coadd_region", lambda sky, f, region, order, offsets, *ms: (calls["regions"].append((region, order, offsets, ms)), f"R{region}")[1])
    monkeypatch.setattr(recipe, "publish_sky", lambda sky, f, *regions: (calls.__setitem__("publish", (f, regions)), "SKY")[1])
    sky = Sky.of("H", list(stacks.values()), blocked=["s3"])
    config = SimpleNamespace(background_extraction=True)
    monkeypatch.setattr(recipe, "replace", lambda c, **kw: SimpleNamespace(**{**vars(c), **kw}))
    out = recipe.for_sky._function(sky, config) if hasattr(recipe.for_sky, "_function") else recipe.for_sky(sky, config)
    assert out == "SKY"
    assert calls["config"] == [False, False, False], "every master is made with background extraction off, the blocked one's too"
    # The one overlapping pair is measured once, by the master whose id sorts first.
    assert calls["pairs"] == [("M(s1)", ("M(s2)",))]
    assert calls["offsets"] == ("H", ("P(M(s1))",))
    regions = calls["regions"]
    assert regions and all(o >= REGION_ORDER for _, o, *_ in regions)
    orders = {}
    for region, order, offsets, ms in regions:
        assert offsets == "OFF"
        orders[frozenset(ms)] = max(orders.get(frozenset(ms), 0), order)
    # A region with the 0.4″ master is at order 10; the blocked s3 reaches no region.
    assert orders[frozenset({"M(s1)", "M(s2)"})] == 10
    assert not any("M(s3)" in ms for ms in orders), "a blocked member is kept off the sky"
    assert calls["publish"][0] == "H" and len(calls["publish"][1]) == len(regions)
