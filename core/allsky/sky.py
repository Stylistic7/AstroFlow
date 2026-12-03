"""The All-Sky Image's objects: one `Sky` per filter, the whole library's
eligible stacks of that filter.

To the user the All-Sky Image is one thing, a peer of the mosaics: the cart
menu on the Starmap adds it under a pipeline, the cart panel lists it once,
and `/sky/<pipeline>/<filter>` shows it. The graph works it filter by
filter, each filter its own cart entry and its own trace, because a
filter's hundreds of masters take many minutes to trace and must not trace
again when another filter gains a frame; the seven traces run side by side.
A sky's identity is its filter (`stable_hash = "sky-H"`); its content is its
members' content, so a frame landing anywhere in the library moves the hash
of exactly the sky it belongs to.

Eligible: a light stack, own or shared (`stacks.foreign.ForeignStack`),
whose filter is one of the seven roles, which is not quarantined and, for
an own stack, holds at least the stack minimum of frames. The builder
decides this each pass from the stacks table.

A member whose master the last run could not make stays a member and is
BLOCKED: the recipe makes its master again but keeps it off the sky until
it lands (`dependency_graph.members` keeps the record, written when a run
concludes). Without that, the graph's rule that a failed ancestor skips its
consumers would hold the whole filter back for one bad stack, every pass.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass

import ray
import structlog
from beartype import beartype

from attributes.chronology_attributes import ChronologyAttributes
from cache.content_hashed import ContentHashed
from cache.context_ref import ContextRef
from context import context
from decorators import node
from decisions.quarantine import Quarantine
from hashing import hash_list, hash_list_int
from pix.tasks.filters import normalize_filter
from stacks.composite_stack import Stack
from stacks.foreign import ForeignStack

log = structlog.get_logger()

FILTERS = ("L", "H", "S", "O", "R", "G", "B")     # the UI's order (catalog.queries.filters_for)


@beartype
@dataclass(frozen=True)
class Sky(ContentHashed, ChronologyAttributes[str]):
    filter: str
    stack_ids: tuple[str, ...]        # every member, by stable hash, sorted
    foreign_ids: tuple[str, ...]      # the members that are shared masters
    blocked_ids: tuple[str, ...]      # members whose master the last run could not make: kept off the sky

    @classmethod
    def of(cls, filter: str, stacks: list[Stack], blocked=()) -> "Sky":
        ids = {s.stable_hash for s in stacks}
        blocked_ids = tuple(sorted(b for b in blocked if b in ids))
        return cls(
            content_hash=hash_list([*sorted(s.content_hash for s in stacks), ("blocked", *blocked_ids)]),
            stable_hash=f"sky-{filter}",
            oldest_date=min(s.oldest_date for s in stacks),
            newest_date=max(s.newest_date for s in stacks),
            filter=filter,
            stack_ids=tuple(sorted(ids)),
            foreign_ids=tuple(sorted(s.stable_hash for s in stacks if isinstance(s, ForeignStack))),
            blocked_ids=blocked_ids,
        )

    @property
    def id(self) -> str:
        """Display alias for `stable_hash`, as a Target's and a Mosaic's."""
        return self.stable_hash

    def __hash__(self):
        return hash_list_int([self.content_hash])

    def __str__(self):
        return (f"Sky {self.filter}: {len(self.stack_ids)} stacks, {len(self.foreign_ids)} shared, "
                f"{len(self.blocked_ids)} blocked")


class SkiesDict(dict[str, ContextRef["Sky"]]):
    def __hash__(self):
        from cache.context_ref import dict_content_hash
        return hash_list_int([dict_content_hash(self)])


def eligible(stack: Stack, quarantine: Quarantine, min_frames: int) -> str | None:
    """The sky a stack belongs to, by filter role, or None."""
    if stack.image_type != "light" or quarantine.stack(stack.stable_hash):
        return None
    if not isinstance(stack, ForeignStack) and len(stack.all_frames()) < min_frames:
        return None
    return normalize_filter(stack.filter)


@node
def identify_skies(min_frames: int, decision_overrides, stacks: dict[str, ContextRef[Stack]],
                   unfinished: tuple) -> SkiesDict:
    """One Sky per filter with an eligible stack, the members its last run
    left without a master blocked (`unfinished`, from `unfinished_skies`).
    Literals first, then the dependencies in order: the graph hands a node
    its dependencies after its arguments."""
    resolved = {k: ref.get() for k, ref in stacks.items()}
    quarantine = Quarantine(decision_overrides, stack_of=resolved.get)
    members: dict[str, list[Stack]] = {}
    for stack in resolved.values():
        role = eligible(stack, quarantine, min_frames)
        if role in FILTERS:
            members.setdefault(role, []).append(stack)
    blocked = dict(unfinished)
    skies = SkiesDict()
    for role in FILTERS:
        if role in members:
            sky = Sky.of(role, members[role], blocked.get(f"sky-{role}", ()))
            skies[sky.stable_hash] = ContextRef.store_large(sky)
            log.info("sky identified", filter=role, stacks=len(sky.stack_ids), shared=len(sky.foreign_ids),
                     blocked=len(sky.blocked_ids))
    return skies


@ray.remote(num_cpus=0.1)
def unfinished_skies() -> tuple:
    """Per sky, the members whose master its last run of each pipeline could
    not make (`dependency_graph.members`), read fresh every pass, as
    `((sky_id, (stack_id, ...)), ...)`: what `identify_skies` blocks."""
    from dependency_graph.members import unfinished_key
    from pipelines.registry import registered_pipelines
    pipelines = [name for (name, processes) in registered_pipelines() if processes is Sky]
    out = []
    for role in FILTERS:
        blocked: set[str] = set()
        for name in pipelines:
            blocked.update(context.get(unfinished_key("sky", f"sky-{role}", name)) or {})
        if blocked:
            out.append((f"sky-{role}", tuple(sorted(blocked))))
    return tuple(out)


@ray.remote(num_cpus=0.1)
def store_skies(skies: SkiesDict) -> SkiesDict:
    context.skies = skies
    log.info("Stored skies", count=len(skies))
    return skies
