"""Unit tests for `cache.orphan_sweep.sweep` — TRACE-as-authority (2026-08-17).

Liveness is what the TRACE says should exist, for every cart item and the
pipelines implicitly carted per mosaic. The runtime
census is gone: it recorded only what one complete pass landed, so it
under-pinned, needed a completeness guard, and that guard deadlocked (a failed
run stored no census, so the sweep freed nothing exactly when space was needed).
A trace over-pins instead — it names files not built yet — which is the safe
direction for a deletion authority.

Floors that keep a sweep from ever deleting live data:
  * an unresolvable cart item raises; the sweep aborts before deleting;
  * an EMPTY live set refuses to delete anything (misconfiguration signal);
  * version-log pins and each primary's siblings (sidecar + pyramid) stay live.

`traced_paths_for` and `_pinned_versions` are monkeypatched — tests never touch
Ray or the real durable cache.
"""
import types

import pytest

import cache.orphan_sweep as orphan_sweep
from dependency_graph.trace_paths import TraceResolutionError


def _ctx(tmp_path, cart=(), mosaics=None):
    out = tmp_path / "Processed"
    out.mkdir(exist_ok=True)
    return types.SimpleNamespace(
        shopping_cart=list(cart),
        mosaics=mosaics or {},
        output_dir=str(out),
    )


def _fake_trace(monkeypatch, by_item):
    """`{item: [paths]}`; an item absent from the map raises, exercising the
    strict-refusal floor. A bare path is a FINAL (a product); an entry may be
    a dict with `is_final` False for an intermediate."""
    import dependency_graph.trace_paths as tp
    from pathlib import Path

    def fake(item, *a, **kw):
        key = tuple(item)
        if key not in by_item:
            raise TraceResolutionError(f"cannot resolve {key!r}")
        return [e if isinstance(e, dict) else {"path": e, "op_name": Path(e).parent.name, "is_final": True, "is_ephemeral": False}
                for e in by_item[key]]

    monkeypatch.setattr(tp, "traced_paths_for", fake)


def _intermediate(path, ephemeral: bool = False) -> dict:
    from pathlib import Path
    return {"path": str(path), "op_name": Path(path).parent.name, "is_final": False, "is_ephemeral": ephemeral}


def _no_pins(monkeypatch):
    monkeypatch.setattr(orphan_sweep, "_pinned_versions", lambda: set())


def test_live_set_refuses_on_an_unresolvable_item(tmp_path, monkeypatch):
    """A cart item whose trace fails must RAISE, never silently drop out of
    the live set — dropping it would condemn all of its outputs as orphans."""
    _no_pins(monkeypatch)
    _fake_trace(monkeypatch, {})           # every item unresolvable
    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])
    with pytest.raises(TraceResolutionError):
        orphan_sweep.live_set(ctx)


def test_live_set_covers_the_cart_and_each_primary_s_siblings(tmp_path, monkeypatch):
    """The cart is the whole declaration: an item not in it pins nothing. Every
    primary drags its sidecar and pyramid in with it."""
    _no_pins(monkeypatch)
    _fake_trace(monkeypatch, {
        ("target", "t1", "P"): ["/o/a.tiff"],
        ("target", "t2", "P"): ["/o/b.tiff"],          # traceable, but not in the cart
    })
    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])

    live = orphan_sweep.live_set(ctx)

    assert {"/o/a.tiff", "/o/a.tiff.json", "/o/a_tiles.tiff"} <= live
    assert "/o/b.tiff" not in live


def test_mosaics_implicitly_carry_the_subframe_pipeline(tmp_path, monkeypatch):
    """`build_preview_graph` dispatches Subframe over EVERY mosaic — its own
    comment calls that "implicitly in the cart" — and those ops publish real
    files, so the live set must include them or the sweep eats the previews."""
    _no_pins(monkeypatch)
    _fake_trace(monkeypatch, {
        ("mosaic", "m1", "Subframe"): ["/o/sub.tiff"],
    })
    ctx = _ctx(tmp_path, mosaics={"m1": object()})

    assert "/o/sub.tiff" in orphan_sweep.live_set(ctx)


def test_sweep_deletes_only_untraced_files(tmp_path, monkeypatch):
    _no_pins(monkeypatch)
    out = tmp_path / "Processed" / "an_op"
    out.mkdir(parents=True)
    live_file = out / "keep.tiff"
    live_pyr = out / "keep_tiles.tiff"
    orphan = out / "dead.tiff"
    for f in (live_file, live_pyr, orphan):
        f.write_bytes(b"x" * 10)

    _fake_trace(monkeypatch, {("target", "t1", "P"): [str(live_file)]})
    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])

    report = orphan_sweep.sweep(ctx, delete=True)

    assert live_file.exists()
    assert live_pyr.exists()             # sibling of a traced primary
    assert not orphan.exists()
    assert report["deleted"] == 1
    assert report["footprints"] == {"target/t1/P": 20}      # the primary and its pyramid: what removal frees


def test_empty_live_set_refuses_to_delete(tmp_path, monkeypatch):
    """An empty cart is a misconfiguration signal, never license to wipe the
    output tree — every file would classify as an orphan."""
    _no_pins(monkeypatch)
    _fake_trace(monkeypatch, {})
    out = tmp_path / "Processed" / "an_op"
    out.mkdir(parents=True)
    victim = out / "everything.tiff"
    victim.write_bytes(b"precious")

    ctx = _ctx(tmp_path)                  # empty cart, archive, mosaics
    report = orphan_sweep.sweep(ctx, delete=True)

    assert report["skipped_empty_live"] is True
    assert report["deleted"] == 0
    assert victim.exists()


def test_version_log_pins_survive(tmp_path, monkeypatch):
    """The N-1 the UI is still showing must never be swept mid-rebuild."""
    out = tmp_path / "Processed" / "an_op"
    out.mkdir(parents=True)
    pinned = out / "last_good.tiff"
    pinned.write_bytes(b"still on screen")
    monkeypatch.setattr(orphan_sweep, "_pinned_versions",
                        lambda: {str(pinned)})
    _fake_trace(monkeypatch, {("target", "t1", "P"): ["/o/other.tiff"]})

    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])
    orphan_sweep.sweep(ctx, delete=True)

    assert pinned.exists()


def test_scope_interior_orphans_are_reported_as_a_gc_bug(tmp_path, monkeypatch):
    """An ephemeral op's outputs are reclaimed in-run, so one surfacing here
    means that reclaim did not run. Report it rather than absorbing it silently
    (458 leaked `place_image` files, 2026-08-17). Which ops are ephemeral is
    what the traces say."""
    _no_pins(monkeypatch)
    interior = tmp_path / "Processed" / "place_image"
    interior.mkdir(parents=True)
    leaked = interior / "leaked.tiff"
    leaked.write_bytes(b"y" * 100)
    _fake_trace(monkeypatch, {("target", "t1", "P"): ["/o/a.tiff", _intermediate(interior / "traced.tiff", ephemeral=True)]})

    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])
    report = orphan_sweep.sweep(ctx, delete=False)

    assert report["scope_gc_leaks"]["place_image"][0] == 1
    assert report["scope_gc_leaks"]["place_image"][1] == 100


def test_untraced_files_modified_since_the_boot_are_spared(tmp_path, monkeypatch):
    """A running node's scratch and half-written outputs are in no trace; they are newer than the
    app's boot. A crash leftover is older. The sweep deletes only the latter."""
    import os
    import time

    _no_pins(monkeypatch)
    out = tmp_path / "Processed" / "an_op"
    out.mkdir(parents=True)
    live_file, leftover, in_flight = out / "keep.tiff", out / "dead.tiff", out / ".siril-scratch.fit"
    for f in (live_file, leftover, in_flight):
        f.write_bytes(b"x" * 10)
    boot = time.time() - 3600.0
    os.utime(leftover, (boot - 7200.0, boot - 7200.0))                  # written before the boot
    _fake_trace(monkeypatch, {("target", "t1", "P"): [str(live_file)]})
    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])

    report = orphan_sweep.sweep(ctx, delete=True, spare_since=boot)

    assert live_file.exists() and in_flight.exists() and not leftover.exists()
    assert report["deleted"] == 1 and [p for p, _ in report["spared"]] == [str(in_flight)]
    assert report["by_dir"]["an_op"] == [1, 10, 1, 10]                   # the spared file is counted nowhere


def test_the_boot_is_read_from_the_ray_session_name():
    import datetime

    start = orphan_sweep.session_start("/tmp/ray/session_2026-11-05_16-15-14_181293_53689")
    assert start == datetime.datetime(2026, 11, 5, 16, 15, 14).timestamp()
    with pytest.raises(RuntimeError):
        orphan_sweep.session_start("/tmp/ray")


def test_the_sweep_takes_what_an_earlier_pass_left_but_spares_this_pass(tmp_path, monkeypatch):
    """The spare window is the PASS, not the boot: a partial file a node left
    when the disk filled during the last pass goes at this pass's sweep, while
    what this pass's running nodes are writing stays."""
    import os
    import time

    _no_pins(monkeypatch)
    out = tmp_path / "Processed" / "an_op"
    out.mkdir(parents=True)
    live_file, stranded, in_flight = out / "keep.tiff", out / ".dead.partial.1.tiff", out / ".live.partial.2.tiff"
    for f in (live_file, stranded, in_flight):
        f.write_bytes(b"x" * 10)
    pass_start = time.time() - 600.0
    os.utime(stranded, (pass_start - 3600.0, pass_start - 3600.0))        # the previous pass, after the boot
    monkeypatch.setattr(orphan_sweep, "session_start", lambda *a: pass_start - 86400.0)
    _fake_trace(monkeypatch, {("target", "t1", "P"): [str(live_file)]})
    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])
    ctx.pass_started_at = pass_start

    report = orphan_sweep.sweep(ctx, delete=True, spare_since=orphan_sweep.spare_since(ctx))

    assert live_file.exists() and in_flight.exists() and not stranded.exists()
    assert report["deleted"] == 1


def test_the_window_is_the_boot_before_any_pass_began(tmp_path, monkeypatch):
    monkeypatch.setattr(orphan_sweep, "session_start", lambda *a: 1000.0)
    assert orphan_sweep.spare_since(_ctx(tmp_path)) == 1000.0 - orphan_sweep.CLOCK_MARGIN_S


def test_a_file_a_cache_hit_read_this_pass_is_spared(tmp_path, monkeypatch):
    """A placement a killed scope left is untraced and older than this pass,
    so the sweep would take it — but this pass's merge holds it as a cache
    hit. The hit touched the file and its sidecar (`mark_read`), so the
    window spares them; its untouched neighbour goes."""
    import os
    import time

    _no_pins(monkeypatch)
    out = tmp_path / "Processed" / "place_image"
    out.mkdir(parents=True)
    live_file = tmp_path / "Processed" / "an_op" / "keep.tiff"
    live_file.parent.mkdir()
    live_file.write_bytes(b"x" * 10)
    held, held_sidecar, left = out / "held.tiff", out / "held.tiff.json", out / "left.tiff"
    pass_start = time.time() - 600.0
    for f in (held, held_sidecar, left):
        f.write_bytes(b"x" * 10)
        os.utime(f, (pass_start - 3600.0, pass_start - 3600.0))          # the previous pass wrote them
    _fake_trace(monkeypatch, {("target", "t1", "P"): [str(live_file)]})
    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])
    ctx.pass_started_at = pass_start

    assert orphan_sweep.mark_read(types.SimpleNamespace(filename=held)) == [held, held_sidecar]
    report = orphan_sweep.sweep(ctx, delete=True, spare_since=orphan_sweep.spare_since(ctx))

    assert held.exists() and held_sidecar.exists() and not left.exists()
    assert report["deleted"] == 1
    assert {p for p, _ in report["spared"]} == {str(held), str(held_sidecar)}


def test_mark_read_takes_a_bare_path_and_tolerates_a_missing_sidecar(tmp_path):
    f = tmp_path / "a.tiff"
    f.write_bytes(b"x")
    assert orphan_sweep.mark_read(f) == [f]                               # no sidecar: the primary alone
    assert orphan_sweep.mark_read({"not": "a file"}) == []                # a result without a file


def test_a_file_read_between_the_walk_and_the_unlink_is_kept(tmp_path, monkeypatch):
    """The walk classifies thousands of files, then the unlink runs over them
    seconds later; a hit that touches one in between must still hold it, so
    the unlink reads the mtime again."""
    import time

    _no_pins(monkeypatch)
    out = tmp_path / "Processed" / "place_image"
    out.mkdir(parents=True)
    live_file = tmp_path / "Processed" / "an_op" / "keep.tiff"
    live_file.parent.mkdir()
    live_file.write_bytes(b"x" * 10)
    late = out / "late.tiff"
    late.write_bytes(b"x" * 10)                                           # touched after the walk: fresh now
    pass_start = time.time() - 600.0
    real = orphan_sweep.walk_and_classify

    def classified_before_the_touch(*a, **kw):
        orphans, by_dir, spared = real(*a, **kw)
        return orphans + [(str(late), 10)], by_dir, [s for s in spared if s[0] != str(late)]

    monkeypatch.setattr(orphan_sweep, "walk_and_classify", classified_before_the_touch)
    _fake_trace(monkeypatch, {("target", "t1", "P"): [str(live_file)]})
    ctx = _ctx(tmp_path, cart=[("target", "t1", "P")])

    report = orphan_sweep.sweep(ctx, delete=True, spare_since=pass_start)

    assert late.exists() and report["deleted"] == 0 and report["orphans"] == []
    assert str(late) in {p for p, _ in report["spared"]}


# ── intermediates live only through the items that accumulate ───────────

def _tree(tmp_path, *names):
    out = tmp_path / "Processed"
    paths = []
    for n in names:
        f = out / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 10)
        paths.append(f)
    return paths


def test_a_finished_unstarred_item_keeps_its_products_and_gives_up_its_working_values(tmp_path, monkeypatch):
    _no_pins(monkeypatch)
    final, inter, inter_sidecar = _tree(tmp_path, "merge/final.tiff", "bxt_channel/work.tiff", "bxt_channel/work.tiff.json")
    _fake_trace(monkeypatch, {("mosaic", "m1", "P"): [str(final), _intermediate(inter)]})
    ctx = _ctx(tmp_path, cart=[("mosaic", "m1", "P")])

    report = orphan_sweep.sweep(ctx, delete=True)

    assert final.exists() and not inter.exists() and not inter_sidecar.exists()
    assert report["released"] == [1, 10]


def test_a_starred_item_keeps_its_working_values(tmp_path, monkeypatch):
    _no_pins(monkeypatch)
    final, inter = _tree(tmp_path, "merge/final.tiff", "bxt_channel/work.tiff")
    _fake_trace(monkeypatch, {("mosaic", "m1", "P"): [str(final), _intermediate(inter)]})
    ctx = _ctx(tmp_path, cart=[("mosaic", "m1", "P")])
    ctx.planner_stars = [["mosaic", "m1"]]

    report = orphan_sweep.sweep(ctx, delete=True)

    assert final.exists() and inter.exists() and report["deleted"] == 0


def test_a_working_value_shared_with_a_starred_item_stays(tmp_path, monkeypatch):
    """A panel in two mosaics: the unstarred one may be finished, the starred
    one still reads the panel's SXT every night."""
    _no_pins(monkeypatch)
    f1, f2, inter = _tree(tmp_path, "merge/a.tiff", "merge/b.tiff", "sxt_channel/panel.tiff")
    _fake_trace(monkeypatch, {("mosaic", "done", "P"): [str(f1), _intermediate(inter)],
                              ("mosaic", "live", "P"): [str(f2), _intermediate(inter)]})
    ctx = _ctx(tmp_path, cart=[("mosaic", "done", "P"), ("mosaic", "live", "P")])
    ctx.planner_stars = [["mosaic", "live"]]

    orphan_sweep.sweep(ctx, delete=True)

    assert inter.exists()


def test_an_item_still_building_keeps_everything(tmp_path, monkeypatch):
    """A final not yet on disk means the item is mid-rebuild: its
    intermediates are the work in progress, not litter."""
    _no_pins(monkeypatch)
    (inter,) = _tree(tmp_path, "bxt_channel/work.tiff")
    missing_final = tmp_path / "Processed" / "merge" / "not_yet.tiff"
    _fake_trace(monkeypatch, {("mosaic", "m1", "P"): [str(missing_final), _intermediate(inter)]})
    ctx = _ctx(tmp_path, cart=[("mosaic", "m1", "P")])

    orphan_sweep.sweep(ctx, delete=True)

    assert inter.exists()


def test_a_sky_counts_as_starred(tmp_path, monkeypatch):
    """The skies are rebuilt from the starred stacks every night, so they keep
    the post-processed masters they read."""
    _no_pins(monkeypatch)
    manifest, master = _tree(tmp_path, "publish_sky/h.fits", "post_stack_calibrate/m.xisf")
    _fake_trace(monkeypatch, {("sky", "sky-H", "P"): [str(manifest), _intermediate(master)]})
    ctx = _ctx(tmp_path, cart=[("sky", "sky-H", "P")])

    orphan_sweep.sweep(ctx, delete=True)

    assert master.exists()


def test_a_kept_op_is_a_product_whatever_names_it(tmp_path, monkeypatch):
    _no_pins(monkeypatch)
    final, fringe = _tree(tmp_path, "merge/final.tiff", "build_sky_flat/system.xisf")
    _fake_trace(monkeypatch, {("mosaic", "m1", "P"): [str(final), _intermediate(fringe)]})
    ctx = _ctx(tmp_path, cart=[("mosaic", "m1", "P")])

    orphan_sweep.sweep(ctx, delete=True)

    assert fringe.exists()
