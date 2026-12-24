"""Per-(target, filter) artifact identity and grouping helpers.

A `TargetChannel` is the canonical "this target's R-channel image" — one
master per (target, filter) pair, regardless of whether the user shot
one stack at one exposure or multiple stacks across exposures (HDR).

The sentinel dataclass exists only so `@makes_image(TargetChannel, ...)`
can register the merge producer. The actual merge implementation lives
in `targets/merging/pixinsight.py` (PixInsight HDRComposition) and
`targets/merging/oss.py` (the PixInsight-free HDR combine).

The graph-building that pipelines do (stack + merge per channel) is in
each `@pipeline` body now — see `core/pipelines/*.py`.
"""
import dataclasses
from dataclasses import dataclass
from functools import lru_cache

from context import context
from decisions.decisions import ObjectType
from hashing import hash_list
from stacks.composite_stack import Stack
from targets.types import Target


@dataclass(frozen=True)
class TargetChannel:
    """Sentinel for the producer registry; payload is on disk."""
    pass


def group_stacks_by_filter(stacks: list[Stack]) -> dict[str, list[Stack]]:
    """Group light stacks by their filter, dropping non-light stacks.

    Stable ordering: filters alphabetical, stacks-within-filter by
    stable_hash so the cache key is deterministic.
    """
    by_filter: dict[str, list[Stack]] = {}
    for s in stacks:
        if s.filter is None:
            continue
        by_filter.setdefault(s.filter, []).append(s)
    return {
        f: sorted(by_filter[f], key=lambda s: s.stable_hash)
        for f in sorted(by_filter)
    }


@lru_cache(maxsize=None)
def _members(stack_ids: tuple) -> tuple[Stack, ...]:
    """Every Stack `stack_ids` names, read from context once per process: a
    target's stack-id set is stable in a session (Target is frozen), and a
    pipeline body's nested loops would otherwise fetch each stack again and
    again (10.8 s of a 24-target trace, ~13 ms per fetch over Ray)."""
    from cache.context_ref import ContextRef
    refs = context.stacks
    return tuple(ContextRef.get_many([refs[sid] for sid in stack_ids]))


@lru_cache(maxsize=None)
def _resolved_by_filter(stack_ids: tuple) -> dict[str, tuple[Stack, ...]]:
    """`stack_ids`' stacks grouped by filter. One shared object per key:
    don't mutate it."""
    return {f: tuple(group) for f, group in group_stacks_by_filter(list(_members(stack_ids))).items()}


def channel_stacks_for(target: Target, filter: str) -> tuple[Stack, ...]:
    """The constituent Stacks for one (target, filter) channel."""
    return _resolved_by_filter(target.stack_ids).get(filter, ())


def filters_for_target(target: Target) -> list[str]:
    """Filters this target was imaged in, in deterministic order."""
    return list(_resolved_by_filter(target.stack_ids).keys())


def _quarantine(decision_overrides):
    from decisions.quarantine import Quarantine
    return Quarantine(decision_overrides, lambda sid: context.stacks[sid].get())


def _withheld(stack: Stack, quarantine, keyed: bool) -> bool:
    """Whether a quarantine keeps `stack` out. A quarantine withholds what
    THIS instance makes; a master someone else published with its identity
    (`stacks.master_identity`) is theirs to withdraw, and is never out here."""
    if getattr(stack, "master", None) is not None:
        return False
    return keyed or quarantine.stack(stack.stable_hash)


def _live(target: Target, quarantine, keyed: bool = False) -> Target | None:
    members = _members(target.stack_ids)
    keyed = keyed or target.stable_hash in quarantine.explicit[ObjectType.TARGET]
    kept = [s for s in members if not _withheld(s, quarantine, keyed)]
    if len(kept) == len(members):
        return target
    if not kept:
        return None
    return dataclasses.replace(
        target, stack_ids=tuple(s.stable_hash for s in kept),
        content_hash=hash_list(sorted(s.content_hash for s in kept)))


def live_target(target: Target, decision_overrides) -> Target | None:
    """`target` as every pipeline sees it: without the stacks a quarantine
    withholds (`decisions/quarantine.py`), and IDENTIFIED by the ones that
    remain; None when none does.

    A quarantine is local. It decides which masters this instance makes, so
    which it publishes, and nothing after a master knows of it: the target
    here is the target an instance holding only the published masters
    identifies, content hash included, and the two key every later step
    alike. An untouched target is returned as it is, and clearing a key
    brings the old identity, and with it the cache, straight back.

    Membership is settled HERE, at trace time, not inside the integration:
    a stack that stays promised with nothing to integrate raises "no frames
    after applying decisions", and one such panel channel held every finish
    of its mosaic at the previous generation (549e 2026-10-24, e308
    2026-10-27). The computed subframe gate reads metadata and stays the
    integration's to refuse."""
    return _live(target, _quarantine(decision_overrides))


def live_channels(target: Target, decision_overrides) -> dict[str, tuple[Stack, ...]]:
    """`filter -> member stacks` of the live target (`live_target`): a
    filter with no member left is absent, and a target with none has no
    channels at all."""
    live = live_target(target, decision_overrides)
    return {} if live is None else dict(_resolved_by_filter(live.stack_ids))


def live_panels(mosaic, decision_overrides) -> tuple[Target, ...]:
    """The mosaic's live targets (`live_target`). A key on the mosaic
    withholds every stack of ours in it, like a key on each of its targets."""
    quarantine = _quarantine(decision_overrides)
    keyed = mosaic.stable_hash in quarantine.explicit[ObjectType.MOSAIC]
    return tuple(t for t in (_live(t, quarantine, keyed) for t in mosaic.targets) if t is not None)


def live_mosaic(mosaic, panels: tuple):
    """`mosaic` holding just `panels` (its `live_panels`) and identified by
    them, as an instance that never had the withheld stacks identifies it."""
    if [t.content_hash for t in mosaic.targets] == [t.content_hash for t in panels]:
        return mosaic
    ids = {t.stable_hash for t in panels}
    return dataclasses.replace(
        mosaic, target_ids=tuple(t for t in mosaic.target_ids if t in ids),
        panel_target_ids=tuple(t for t in mosaic.panel_target_ids if t in ids),
        content_hash=hash_list(sorted(t.content_hash for t in panels)))
