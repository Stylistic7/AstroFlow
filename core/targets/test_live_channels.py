"""Quarantine settled at trace time (`targets/target_channel.live_channels`)
and all the way down at integration: a stack with every run out is a member
of no channel, so the panel simply lacks that filter instead of promising a
master the integration can only refuse — which held every finish of e308 at
the previous generation (2026-10-27). A STACK key takes every run with it
(before 2026-10-28 it took only the run carrying the stack's id)."""
import dataclasses
import datetime

from frozendict import frozendict

from compute_graph import build_compute_graph
from context import context
from decisions.decisions import DecisionKey, DecisionType, ObjectType
from decisions.helpers import exclude
from decisions.resolve import resolve_decisions
from dependency_graph import run_graph
from testing import make_synthetic_frames


def _frames(prefix, filter, day):
    make_synthetic_frames(
        ra=100, dec=50, prefix=prefix, number=5, dither=0, filter=filter,
        start_datetime=datetime.datetime(2023, 12, day, 20, 0, 0),
        dest_dir=context.input_dirs[0],
    )


def _run_key(stack, run):
    return DecisionKey.quarantine(ObjectType.STACK, run, parent_stack_id=stack.stable_hash)


def test_quarantine_drops_runs_stacks_and_channels(test_context):
    _frames("h1", "H", 1)
    _frames("h2", "H", 5)     # a second session → a second run in the H stack
    _frames("o1", "O", 1)
    run_graph(build_compute_graph())
    assert len(context.targets) == 1
    target = context.targets[next(iter(context.targets))].get()
    assert target.filters == ["H", "O"]
    (h_stack,), (o_stack,) = target.stacks_for("H"), target.stacks_for("O")
    assert len(h_stack.contents) == 2 and h_stack.stable_hash in h_stack.contents
    other = next(r for r in h_stack.contents if r != h_stack.stable_hash)

    # A STACK key takes every run with it at integration.
    stack_key = frozendict(exclude(DecisionKey.quarantine(ObjectType.STACK, h_stack.stable_hash)))
    assert resolve_decisions(h_stack, (DecisionType.QUARANTINE,), stack_key, 1) is None

    # One run keyed: the stack keeps its channel with the other run.
    one = frozendict(exclude(_run_key(h_stack, h_stack.stable_hash)))
    left = resolve_decisions(h_stack, (DecisionType.QUARANTINE,), one, 1)
    assert set(left.contents) == {other}
    assert target.channels(one) == {"H": (h_stack,), "O": (o_stack,)}

    # Every run keyed: the channel is gone; the target keeps O; identity untouched.
    both = frozendict(exclude(_run_key(h_stack, h_stack.stable_hash)) | exclude(_run_key(h_stack, other)))
    assert target.channels(both) == {"O": (o_stack,)}
    assert h_stack.stable_hash in target.stack_ids

    # Every stack out: the target has no channels, and a key of its own says the same.
    all_out = frozendict(dict(both) | exclude(DecisionKey.quarantine(ObjectType.STACK, o_stack.stable_hash)))
    assert target.channels(all_out) == {}
    assert target.channels(frozendict(exclude(
        DecisionKey.quarantine(ObjectType.TARGET, target.stable_hash)))) == {}


def test_a_quarantined_stack_leaves_the_targets_identity(test_context):
    """What is left is the target an instance that never had the stack
    identifies, so the two key every step after the masters alike."""
    from targets.target_channel import live_target
    from targets.types import Target
    _frames("h1", "H", 1)
    _frames("o1", "O", 2)
    run_graph(build_compute_graph())
    target = context.targets[next(iter(context.targets))].get()
    (h_stack,), (o_stack,) = target.stacks_for("H"), target.stacks_for("O")

    assert live_target(target, frozendict()) is target, "untouched: the same identity, nothing re-keyed"
    without_o = live_target(target, frozendict(exclude(DecisionKey.quarantine(ObjectType.STACK, o_stack.stable_hash))))
    never_had_o = Target.from_stacks([h_stack])
    assert without_o.stack_ids == (h_stack.stable_hash,)
    assert without_o.content_hash == never_had_o.content_hash != target.content_hash
    assert without_o.stable_hash == target.stable_hash, "the pages and products stay this target's"
    assert without_o.channels(frozendict()) == {"H": (h_stack,)}
    assert live_target(target, frozendict(exclude(DecisionKey.quarantine(ObjectType.TARGET, target.stable_hash)))) is None


def test_a_quarantine_never_removes_a_master_someone_else_published(monkeypatch):
    """A quarantine keeps back what this instance makes. A master that
    arrived with its identity is its owner's to withdraw."""
    from types import SimpleNamespace
    from decisions.quarantine import Quarantine
    from targets import target_channel
    mine = SimpleNamespace(stable_hash="mine", content_hash="m")
    theirs = SimpleNamespace(stable_hash="theirs", content_hash="t", master=object())
    undeclared = SimpleNamespace(stable_hash="survey", content_hash="s", master=None)
    monkeypatch.setattr(target_channel, "_members", lambda ids: (mine, theirs, undeclared))

    @dataclasses.dataclass(frozen=True)
    class Panel:
        stable_hash: str
        stack_ids: tuple
        content_hash: str

    target = Panel("T", ("mine", "theirs", "survey"), "all")
    keys = frozendict(exclude(DecisionKey.quarantine(ObjectType.TARGET, "T")))
    live = target_channel._live(target, Quarantine(keys))
    assert live.stack_ids == ("theirs",), "ours and the survey's are out; the published one stays"
    each = frozendict(exclude(DecisionKey.quarantine(ObjectType.STACK, "theirs"))
                      | exclude(DecisionKey.quarantine(ObjectType.STACK, "survey")))
    assert target_channel._live(target, Quarantine(each)).stack_ids == ("mine", "theirs")
