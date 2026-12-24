"""End to end on a Ray test context: masters in a shared master folder, of
the pointing our frames cover, are identified as foreign stacks in OUR
target and every one reaches a pipeline's channel, labelled by whether our
pipeline made it; a file that changed under its sidecar is measured again;
our own master is published into the folder on request, and the folder is
then current."""
from dataclasses import replace
from pathlib import Path

from frozendict import frozendict

from compute_graph import build_compute_graph
from context import context
from decisions.decisions import DecisionKey, DecisionOverride, ObjectType
from dependency_graph import run_graph
from file_io.sidecar import get_section
from stacks.foreign import ForeignStack, local_pipeline_stamps
from stacks.publish_shared import SHARED, publish_shared_masters, shared_dirs_changed
from testing import make_synthetic_frames
from testing.shared_masters import declare_identity, describe_for_coadd, write_shared_master

OURS, THEIRS, OTHER = "5" * 16, "e" * 16, "c" * 16


def test_shared_masters_of_our_pointing_join_our_target_and_merge_labelled_by_their_stamp(test_context, tmp_path):
    import math
    make_synthetic_frames(ra=100, dec=50, prefix="foo", number=10, dither=0, dest_dir=context.input_dirs[0])
    share = tmp_path / "share"
    share.mkdir()
    context.shared_dirs = [share]

    # Pass 1: our own stack, from the synthetic frames. Its solved geometry is
    # what the foreign masters must match to share its target.
    run_graph(build_compute_graph())
    ((local_id, local_ref),) = context.stacks.items()
    mine = local_ref.get()
    geometry = dict(ra=mine.center[0] + 0.0005, dec=mine.center[1] + 0.0005, scale=float(mine.image_scale),
                    nx=mine.width_pixels, ny=mine.height_pixels, rotation_deg=math.degrees(mine.rotation_angle))

    # A post-processed master of ours — of OUR stack (its stable hash), in the
    # version log — carrying the stamp our pipeline writes: the admission
    # reference, and later the file we publish.
    ours = write_shared_master(Path(context.output_dir) / "post_stack_calibrate" / ("0" * 16 + ".fits"),
                               **geometry, call_hash="0" * 16, stable_hash=local_id, stamp=OURS)
    context[("product_versions", "Stack", local_id, "P", "Post-Processed", "H")] = [
        {"path": str(ours.filename), "call_hash": "0" * 16, "ts": 0.0}]
    assert local_pipeline_stamps() == (("P", OURS),)

    # Two of theirs on our pointing: one by our pipeline, one by another.
    write_shared_master(share / ("f" * 16 + ".fits"), **geometry,
                        call_hash="f" * 16, stable_hash=THEIRS, stamp=OURS, observer="A friend")
    write_shared_master(share / ("d" * 16 + ".fits"), **geometry,
                        call_hash="d" * 16, stable_hash=OTHER, stamp="unknown" + "0" * 9)

    # Pass 2: the folder changed, so a pass picks them up.
    run_graph(build_compute_graph())

    stacks = {h: ref.get() for h, ref in context.stacks.items()}
    foreign = {h: s for h, s in stacks.items() if isinstance(s, ForeignStack)}
    local = {h: s for h, s in stacks.items() if not isinstance(s, ForeignStack)}
    assert len(local) == 1 and set(foreign) == {THEIRS, OTHER}
    assert foreign[THEIRS].same_pipeline and not foreign[OTHER].same_pipeline
    assert foreign[THEIRS].observer == "A friend" and foreign[THEIRS].shared_dir == str(share)
    assert not foreign[THEIRS].contents

    targets = {h: ref.get() for h, ref in context.targets.items()}
    assert len(targets) == 1, "same pointing, sensor, scale and rotation: one target, not " + str(
        [(t.stack_ids, t.sensor, round(float(t.image_scale), 4), round(math.degrees(t.rotation_angle), 2))
         for t in targets.values()])
    (target,) = targets.values()
    assert set(target.stack_ids) == set(local) | set(foreign)
    assert {s.stable_hash for s in target.stacks_for("H")} == set(local) | set(foreign), \
        "every foreign stack reaches a pipeline's channel"

    ui = context.ui_stacks
    assert ui[THEIRS]["foreign"] and ui[THEIRS]["same_pipeline"] and ui[THEIRS]["shared_dir"] == str(share)
    assert ui[OTHER]["foreign"] and not ui[OTHER]["same_pipeline"] and ui[OTHER]["stacked_by"] == "astroflow"
    assert not ui[local_id]["foreign"]

    # Publishing is opt-in: nothing of ours is in the folder until we say so.
    publish_shared_masters(context)
    assert not (share / ("0" * 16 + ".fits")).exists()
    context.settings = replace(context.settings, decision_overrides=frozendict({
        DecisionKey.sharing(ObjectType.STACK, local_id, str(share)): DecisionOverride(choice=SHARED)}))
    # ... and the share gate holds a master back until it can be weighted: this
    # one has no measured PSF, no flux calibration, and was stacked without a
    # flat (metadata/share_gate.py says so; the UI shows the same reasons).
    from metadata.share_gate import concerns_from_cache, stacks_readiness
    from stacks.publish_shared import current_masters
    from context import get_cache
    verdict = stacks_readiness(context.ui_stacks, current_masters({local_id}),
                               lambda sid: concerns_from_cache(get_cache(), sid))[local_id]
    assert not verdict["ready"] and {"psf", "flux"} <= {r["code"] for r in verdict["blocking"]}
    publish_shared_masters(context)
    copy = share / ("0" * 16 + ".fits")
    assert not copy.exists()
    describe_for_coadd(ours.filename)
    declare_identity(ours.filename)
    context[("concerns", "Stack", local_id)] = {}          # the fixture has no flats; that is its concern, not this test's
    publish_shared_masters(context)
    assert copy.exists() and get_section(copy, "shared")["pipeline"] == "P"
    assert get_section(copy, "plate_solution")["data"] is not None
    assert not shared_dirs_changed(context), "our own publish is not a change worth a drain"
    from hashing.pipeline_stamp import stamp_of
    from metadata.sidecar_io import read_image_metadata
    published = read_image_metadata(copy)
    assert stamp_of(published.header) == OURS and published.header["STBLHASH"] == local_id

    # Our own copy, read back from the folder, is our stack — not a second one.
    run_graph(build_compute_graph())
    stacks = {h: ref.get() for h, ref in context.stacks.items()}
    assert {h for h, s in stacks.items() if isinstance(s, ForeignStack)} == {THEIRS, OTHER}
    assert not isinstance(stacks[local_id], ForeignStack) and stacks[local_id].contents
    assert len(context.targets) == 1

    # Withdrawing retires the copy.
    context.settings = replace(context.settings, decision_overrides=frozendict())
    publish_shared_masters(context)
    assert not copy.exists() and not (share / ("0" * 16 + ".fits.json")).exists()
    assert (share / ("f" * 16 + ".fits")).exists(), "theirs is not ours to touch"


    # A shared file that changed under its sidecar is measured again, not
    # trusted: with no star field to solve, the grown copy drops out.
    import os, time
    grown = share / ("d" * 16 + ".fits")
    with open(grown, "ab") as f:
        f.write(b"\0" * 2880)
    os.utime(grown, (time.time() - 3600, time.time() - 3600))   # long settled
    run_graph(build_compute_graph())
    assert OTHER not in context.stacks and THEIRS in context.stacks
    assert get_section(grown, "image_metadata") is not None, "measured here, in place"
    assert get_section(grown, "plate_solution") is None, "blank pixels: nothing to solve"
