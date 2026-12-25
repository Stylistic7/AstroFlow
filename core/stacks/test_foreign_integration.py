"""End to end on a Ray test context: masters of other people in the output
folder, of the pointing our frames cover, are identified as foreign stacks
in OUR target and every one reaches a pipeline's channel, labelled by
whether our pipeline made it; a file that changed under its sidecar is
measured again. In a shared output folder each cluster lists the masters it
stands behind, and another cluster's master is read for as long as its
maker lists it."""
from pathlib import Path

from compute_graph import build_compute_graph
from context import context
from dependency_graph import run_graph
from file_io.sidecar import get_section
from metadata.shared_masters import changed, imports_dir, lists_dir
from shared_output import session
from shared_output.folder import Install, read_json, write_json
from stacks.foreign import ForeignStack, local_pipeline_stamps
from stacks.publish_shared import list_masters
from testing import make_synthetic_frames
from testing.shared_masters import declare_identity, describe_for_coadd, write_shared_master

OURS, THEIRS, OTHER = "5" * 16, "e" * 16, "c" * 16


def test_imported_masters_of_our_pointing_join_our_target_and_merge_labelled_by_their_stamp(test_context):
    import math
    make_synthetic_frames(ra=100, dec=50, prefix="foo", number=10, dither=0, dest_dir=context.input_dirs[0])
    share = imports_dir(context.output_dir)
    share.mkdir()

    # Pass 1: our own stack, from the synthetic frames. Its solved geometry is
    # what the foreign masters must match to share its target.
    run_graph(build_compute_graph())
    ((local_id, local_ref),) = context.stacks.items()
    mine = local_ref.get()
    geometry = dict(ra=mine.center[0] + 0.0005, dec=mine.center[1] + 0.0005, scale=float(mine.image_scale),
                    nx=mine.width_pixels, ny=mine.height_pixels, rotation_deg=math.degrees(mine.rotation_angle))

    # A post-processed master of ours — of OUR stack (its stable hash), in the
    # version log — carrying the stamp our pipeline writes: the admission
    # reference.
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
    assert foreign[THEIRS].observer == "A friend"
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
    assert ui[THEIRS]["foreign"] and ui[THEIRS]["same_pipeline"]
    assert ui[OTHER]["foreign"] and not ui[OTHER]["same_pipeline"] and ui[OTHER]["stacked_by"] == "astroflow"
    assert not ui[local_id]["foreign"]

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


def test_in_a_shared_output_folder_each_cluster_lists_its_masters_and_reads_the_others(test_context, monkeypatch):
    import math
    make_synthetic_frames(ra=100, dec=50, prefix="foo", number=10, dither=0, dest_dir=context.input_dirs[0])
    out = Path(context.output_dir)
    run_graph(build_compute_graph())
    ((local_id, local_ref),) = context.stacks.items()
    mine = local_ref.get()
    geometry = dict(ra=mine.center[0] + 0.0005, dec=mine.center[1] + 0.0005, scale=float(mine.image_scale),
                    nx=mine.width_pixels, ny=mine.height_pixels, rotation_deg=math.degrees(mine.rotation_angle))
    ours = write_shared_master(out / "post_stack_calibrate" / ("0" * 16 + ".fits"),
                               **geometry, call_hash="0" * 16, stable_hash=local_id, stamp=OURS)
    describe_for_coadd(ours.filename)
    declare_identity(ours.filename)
    context[("product_versions", "Stack", local_id, "P", "Post-Processed", "H")] = [
        {"path": str(ours.filename), "call_hash": "0" * 16, "ts": 0.0}]
    context[("concerns", "Stack", local_id)] = {}          # the fixture has no flats; that is its concern, not this test's

    # A folder that is not shared has no lists.
    list_masters(context)
    assert not lists_dir(out).exists()

    ana = Install("ana@example.org", "0.5")
    monkeypatch.setattr(session, "install", lambda: ana)
    from state.network_settings import cluster_id
    me = cluster_id()       # the real one: the graph is built in another process
    context.sharing_email = ana.email
    session.share(ana.email)
    list_masters(context)
    assert read_json(lists_dir(out) / f"{me}.json") == {"masters": ["post_stack_calibrate/" + "0" * 16 + ".fits"]}
    assert get_section(ours.filename, "shared")["pipeline"] == "P"
    assert not changed(out), "our own list is not a change worth a drain"

    # Cluster b's master arrives in the same folder of the output folder as
    # ours. It is nobody's panel until b lists it.
    theirs = write_shared_master(out / "post_stack_calibrate" / ("f" * 16 + ".fits"), **geometry,
                                 call_hash="f" * 16, stable_hash=THEIRS, stamp=OURS, observer="A friend")
    assert not changed(out)
    write_json(lists_dir(out) / "another-cluster.json", {"masters": ["post_stack_calibrate/" + "f" * 16 + ".fits",
                                                       "post_stack_calibrate/still_arriving.fits"]})
    assert changed(out)
    run_graph(build_compute_graph())
    stacks = {h: ref.get() for h, ref in context.stacks.items()}
    assert {h for h, s in stacks.items() if isinstance(s, ForeignStack)} == {THEIRS}
    assert stacks[THEIRS].master_path == str(theirs.filename) and stacks[THEIRS].observer == "A friend"
    assert not isinstance(stacks[local_id], ForeignStack) and stacks[local_id].contents, "ours is never read back"
    assert len(context.targets) == 1
    assert not changed(out)

    # b stops listing it (quarantined there, or stacked again): the file is
    # still in the folder, and it is no longer anybody's panel.
    write_json(lists_dir(out) / "another-cluster.json", {"masters": []})
    run_graph(build_compute_graph())
    assert set(context.stacks) == {local_id} and Path(theirs.filename).exists()
