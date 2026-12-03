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
    import allsky.recipe as recipe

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
    master = lambda stack, cfg: (calls["config"].append(cfg.background_extraction), f"M({stack.stable_hash})")[1]
    monkeypatch.setattr(recipe, "measure_master_pairs", lambda sky, m, *others: (calls["pairs"].append((m, others)), f"P({m})")[1])
    monkeypatch.setattr(recipe, "solve_sky_offsets", lambda sky, f, *measured: (calls.__setitem__("offsets", (f, measured)), "OFF")[1])
    monkeypatch.setattr(recipe, "coadd_region", lambda sky, f, region, order, offsets, *ms: (calls["regions"].append((region, order, offsets, ms)), f"R{region}")[1])
    monkeypatch.setattr(recipe, "publish_sky", lambda sky, f, *regions: (calls.__setitem__("publish", (f, regions)), "SKY")[1])
    sky = Sky.of("H", list(stacks.values()), blocked=["s3"])
    config = SimpleNamespace(background_extraction=True)
    out = recipe.sky_filter(sky, config, master)
    assert out == "SKY"
    assert calls["config"] == [True, True, True], "every master is the pipeline's own, with its config, the blocked one's too"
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


def test_a_pipeline_registered_through_the_framework_offers_the_sky():
    """`register` gives every pipeline a sky entry point; the All-Sky Image is
    not a pipeline of its own."""
    import importlib
    from pathlib import Path
    from pipelines.registry import registered_pipelines
    reg = registered_pipelines()
    assert "All-Sky Image" not in {n for (n, _) in reg}
    files = sorted(Path(__file__).parent.parent.glob("pipelines/hybrid_*.py"))
    assert len(files) >= 7
    for f in files:
        name = importlib.import_module(f"pipelines.{f.stem}").PIPELINE
        assert (name, Sky) in reg, f"{name} offers the sky"
    assert ("Subframe", Sky) not in reg, "the preview pipeline is not registered through the framework"
    from pipelines.hybrid_siril_oss_mosaic import for_sky
    assert reg[("Siril + OSS Mosaic (no per-panel GraXpert)", Sky)] is for_sky


def test_the_sky_nodes_results_carry_an_identity():
    """Pair tables and offsets are dataclasses with a `content_hash` field, the
    shape the cache layer stamps with the call hash, so the trace's handles
    and the runtime values agree; the offsets' map is read by content hash."""
    import dataclasses
    from allsky import sky_nodes as sn
    assert any(f.name == "content_hash" for f in dataclasses.fields(sn.PairTable))
    assert any(f.name == "content_hash" for f in dataclasses.fields(sn.SkyOffsets))
    sky = Sky.of("H", [_stack("s-a", "c1", 1)])
    assert sn.solve_sky_offsets._function(sky, "H", sn.PairTable({}, {})) == sn.SkyOffsets({})
    # Two masters a pixel apart in level: the solve pins one and lifts the other.
    pairs = sn.PairTable({"a|b": [1.0, 400]}, {"a": 0.1, "b": 0.1})
    solved = sn.solve_sky_offsets._function(sky, "H", pairs).offsets
    assert set(solved) == {"a", "b"} and abs((solved["a"] - solved["b"]) - 1.0) < 0.1


def test_a_region_no_master_lands_on_is_written_empty_and_left_out_of_the_manifest(tmp_path):
    from allsky import regions as rg
    from allsky.manifest import write_manifest
    empty = tmp_path / "r.fits"
    rg.write_region(empty, 7, 6, {}, {}, cards={"FILTER": "H"})
    header = rg.region_header(empty)
    assert header["NTILES"] == 0 and header["REGION"] == 7 and rg.region_contents(empty) == []
    summary = write_manifest(tmp_path / "manifest.fits", "H", "sky-H", [(empty, "0" * 16)])
    assert summary["regions"] == 0 and summary["masters"] == []
