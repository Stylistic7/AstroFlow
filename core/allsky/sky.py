"""The All-Sky Image's object: one `Sky` per filter, the whole library's
eligible stacks of that filter.

A Sky is what the cart holds and a pipeline processes to make the all-sky
image, as a Mosaic is for a mosaic. There is one per filter so that a new
H master re-traces the H sky alone and the filters trace side by side. Its
identity is the filter (`stable_hash = "sky-H"`); its content is its
members' content, so a frame landing anywhere in the library moves the
hash of exactly the sky it belongs to.

Eligible: a light stack, own or shared (`stacks.foreign.ForeignStack`),
whose filter is one of the seven roles, which is not quarantined and, for
an own stack, holds at least the stack minimum of frames. The builder
decides this each pass from the stacks table; a stack whose master cannot
be made is left to the quarantine, which the concern the pipeline files
names.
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

    @classmethod
    def of(cls, filter: str, stacks: list[Stack]) -> "Sky":
        return cls(
            content_hash=hash_list(sorted(s.content_hash for s in stacks)),
            stable_hash=f"sky-{filter}",
            oldest_date=min(s.oldest_date for s in stacks),
            newest_date=max(s.newest_date for s in stacks),
            filter=filter,
            stack_ids=tuple(sorted(s.stable_hash for s in stacks)),
            foreign_ids=tuple(sorted(s.stable_hash for s in stacks if isinstance(s, ForeignStack))),
        )

    @property
    def id(self) -> str:
        """Display alias for `stable_hash`, as a Target's and a Mosaic's."""
        return self.stable_hash

    def __hash__(self):
        return hash_list_int([self.content_hash])

    def __str__(self):
        return f"Sky {self.filter}: {len(self.stack_ids)} stacks, {len(self.foreign_ids)} shared"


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
def identify_skies(min_frames: int, decision_overrides, stacks: dict[str, ContextRef[Stack]]) -> SkiesDict:
    """One Sky per filter with an eligible stack. Literals first, the stacks
    table last: the graph hands a node its dependencies after its arguments."""
    resolved = {k: ref.get() for k, ref in stacks.items()}
    quarantine = Quarantine(decision_overrides, stack_of=resolved.get)
    members: dict[str, list[Stack]] = {}
    for stack in resolved.values():
        role = eligible(stack, quarantine, min_frames)
        if role in FILTERS:
            members.setdefault(role, []).append(stack)
    skies = SkiesDict()
    for role in FILTERS:
        if role in members:
            sky = Sky.of(role, members[role])
            skies[sky.stable_hash] = ContextRef.store_large(sky)
            log.info("sky identified", filter=role, stacks=len(sky.stack_ids), shared=len(sky.foreign_ids))
    return skies


@ray.remote(num_cpus=0.1)
def store_skies(skies: SkiesDict) -> SkiesDict:
    context.skies = skies
    log.info("Stored skies", count=len(skies))
    return skies
