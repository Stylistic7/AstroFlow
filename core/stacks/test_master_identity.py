"""A master says what it is (`stacks.master_identity`), so an instance that
receives it without its subframes is, for every later step, the instance
that made it: the same stack, the same target, the same keys."""
import json
from pathlib import Path

from file_io.sidecar import set_section
from metadata.sidecar_io import read_image_metadata
from stacks.foreign import ForeignStack
from stacks.master_identity import SECTION, declared, stack_attributes, stack_record
from testing.shared_masters import solved_master_metadata, write_shared_master


def _a_stack(tmp_path, **kw):
    """Any Stack will do for the record; a foreign one needs no frames."""
    return ForeignStack.from_master(solved_master_metadata(tmp_path / "source.fits", **kw),
                                    same_pipeline=None, shared_dir="")


def test_a_stack_survives_its_record(tmp_path):
    stack = _a_stack(tmp_path, ra=120.0, dec=-40.0, rotation_deg=33.0)
    back = stack_attributes(json.loads(json.dumps(stack_record(stack))))
    for name, value in back.items():
        if name == "footprint":
            assert (value.points == stack.footprint.points).all() and (value.inside == stack.footprint.inside).all()
        else:
            assert value == getattr(stack, name), name
    assert type(back["exposure"]) is type(stack.exposure) and back["oldest_date"].tzinfo is not None


def test_a_declared_master_is_its_owners_stack_here(tmp_path):
    owner = _a_stack(tmp_path, nx=9576, ny=6388, stable_hash="0" * 16)
    meta = write_shared_master(tmp_path / "share" / "m.fits", nx=400, ny=300, stable_hash="0" * 16)
    set_section(meta.filename, SECTION, {"master": "a" * 16, "raw": "b" * 16, "stack": stack_record(owner)})
    assert declared(meta.filename)["master"] == "a" * 16
    received = [ForeignStack.from_master(read_image_metadata(meta.filename), same_pipeline=same, shared_dir="")
                for same in (True, False, None)]
    for stack in received:
        assert stack.content_hash == owner.content_hash, "the label is no part of a declared identity"
        assert (stack.width_pixels, stack.height_pixels) == (9576, 6388), "the owner's sensor, not the cropped master's"
        assert stack.stable_hash == owner.stable_hash and stack.stable_center == owner.stable_center
        assert stack.master.content_hash == "a" * 16 and stack.raw_identity == "b" * 16
        assert Path(stack.master.filename) == meta.filename and stack.master.plate_solution is not None
        assert not stack.contents


def test_a_master_that_declares_nothing_is_named_as_before(tmp_path):
    meta = write_shared_master(tmp_path / "m.fits")
    stack = ForeignStack.from_master(read_image_metadata(meta.filename), same_pipeline=True, shared_dir="")
    assert stack.master is None and stack.raw_identity == ""
    assert stack.content_hash != ForeignStack.from_master(meta, same_pipeline=False, shared_dir="").content_hash


def _keys(graph) -> set:
    from dependency_graph.classes import Node
    return {(getattr(getattr(n.task, "_function", n.task), "__name__", str(n.task)), n.content_hash)
            for n in graph if isinstance(n, Node) and getattr(n, "content_hash", None)}


def test_a_received_panel_is_keyed_as_its_owner_keys_it(test_context, tmp_path):
    """The owner traces a pipeline over a panel it has the subframes of; an
    instance holding only the published master traces the same pipeline.
    Everything the receiver would do is something the owner does, under the
    same key — and stacking is not among it."""
    from cache.context_ref import ContextRef
    from compute_graph import build_compute_graph
    from context import context
    from decisions.settings import ProcessingConfig
    from dependency_graph import run_graph
    from dependency_graph.classes import Node
    from pipelines.registry import discover_pipelines, registered_pipelines
    from targets import target_channel
    from targets.types import Target
    from testing import make_synthetic_frames

    make_synthetic_frames(ra=100, dec=50, prefix="foo", number=10, dither=0, dest_dir=context.input_dirs[0])
    run_graph(build_compute_graph())
    ((stack_id, ref),) = context.stacks.items()
    mine = ref.get()
    (target,) = [r.get() for r in context.targets.values()]

    discover_pipelines()
    pipeline = registered_pipelines()[("Siril + GraXpert + OSS Mosaic", Target)]
    config = ProcessingConfig()
    owner = pipeline(target, config)
    (declare,) = [n for n in owner if isinstance(n, Node)
                  and getattr(getattr(n.task, "_function", None), "__name__", "") == "declare_master"]
    master, raw = owner[declare]   # its two image inputs, in call order

    # What the owner publishes: the master, with the sidecar its pipeline wrote.
    import math
    shared = write_shared_master(
        tmp_path / "share" / "m.fits", ra=mine.center[0], dec=mine.center[1], scale=float(mine.image_scale),
        nx=mine.width_pixels - 40, ny=mine.height_pixels - 30, rotation_deg=math.degrees(mine.rotation_angle),
        stable_hash=stack_id, filter=mine.filter)
    set_section(shared.filename, SECTION, {"master": master.content_hash, "raw": raw.content_hash,
                                           "stack": stack_record(mine)})

    # The receiver: the same library with the subframes' stack replaced by the master.
    received = ForeignStack.from_master(read_image_metadata(shared.filename), same_pipeline=True, shared_dir="")
    assert received.content_hash == mine.content_hash
    theirs = Target.from_stacks([received])
    assert (theirs.content_hash, theirs.stable_hash, theirs.sensor) == (target.content_hash, target.stable_hash, target.sensor)
    context.stacks = {stack_id: ContextRef.store(("stacks", stack_id), received)}
    target_channel._resolved_by_filter.cache_clear()
    target_channel._members.cache_clear()
    receiver = pipeline(theirs, config)

    owners, receivers = _keys(owner), _keys(receiver)
    names = {name for name, _ in receivers}
    assert receivers <= owners, sorted(receivers - owners)
    assert {"compute_viewbox_measured", "merge_target_channel_oss"} <= names, sorted(names)
    assert not names & {"integrate_with_siril", "post_stack_calibrate", "declare_master", "foreign_master"}, sorted(names)
    # What only the owner does is the stack's own recipe, up to its master.
    assert {name for name, _ in owners - receivers} == {
        "integrate_with_siril", "plate_solve_image", "analyze_master", "post_stack_calibrate",
        "inherit_plate_solution", "declare_master"}


def test_a_quarantine_ends_at_the_master(test_context, tmp_path):
    """The owner has two filters of a panel and quarantines one. Whoever
    receives the panel gets one master, and keys what follows as the owner
    does: nothing after a master knows a quarantine was made."""
    import datetime
    import math
    from cache.context_ref import ContextRef
    from compute_graph import build_compute_graph
    from context import context
    from decisions.decisions import DecisionKey, ObjectType
    from decisions.helpers import exclude
    from decisions.settings import ProcessingConfig
    from dependency_graph import run_graph
    from dependency_graph.classes import Node
    from frozendict import frozendict
    from pipelines.registry import discover_pipelines, registered_pipelines
    from targets import target_channel
    from targets.types import Target
    from testing import make_synthetic_frames

    for prefix, filter, day in (("h", "H", 1), ("o", "O", 2)):
        make_synthetic_frames(ra=100, dec=50, prefix=prefix, number=5, dither=0, filter=filter,
                              start_datetime=datetime.datetime(2023, 12, day, 20, 0, 0),
                              dest_dir=context.input_dirs[0])
    run_graph(build_compute_graph())
    (target,) = [r.get() for r in context.targets.values()]
    (h,), (o,) = target.stacks_for("H"), target.stacks_for("O")

    discover_pipelines()
    pipeline = registered_pipelines()[("Siril + GraXpert + OSS Mosaic", Target)]
    quarantined = ProcessingConfig(decisions=frozendict(exclude(DecisionKey.quarantine(ObjectType.STACK, o.stable_hash))))
    owner = pipeline(target, quarantined)
    (declare,) = [n for n in owner if isinstance(n, Node)
                  and getattr(getattr(n.task, "_function", None), "__name__", "") == "declare_master"]
    master, raw = owner[declare]

    shared = write_shared_master(
        tmp_path / "share" / "m.fits", ra=h.center[0], dec=h.center[1], scale=float(h.image_scale),
        nx=h.width_pixels, ny=h.height_pixels, rotation_deg=math.degrees(h.rotation_angle),
        stable_hash=h.stable_hash, filter="H")
    set_section(shared.filename, SECTION, {"master": master.content_hash, "raw": raw.content_hash,
                                           "stack": stack_record(h)})
    received = ForeignStack.from_master(read_image_metadata(shared.filename), same_pipeline=True, shared_dir="")
    context.stacks = {h.stable_hash: ContextRef.store(("stacks", h.stable_hash), received)}
    target_channel._resolved_by_filter.cache_clear()
    target_channel._members.cache_clear()
    receiver = pipeline(Target.from_stacks([received]), ProcessingConfig())

    owners, receivers = _keys(owner), _keys(receiver)
    assert receivers <= owners, sorted(receivers - owners)
    assert "merge_target_channel_oss" in {name for name, _ in receivers}
