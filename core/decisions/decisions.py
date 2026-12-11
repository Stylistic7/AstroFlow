from __future__ import annotations
import contextvars
from contextlib import contextmanager

from enum import Enum
from dataclasses import dataclass, field
from typing import Any
from frozendict import frozendict
from hashing import hash_dataclass


class DecisionType(str, Enum):
    QUARANTINE = "quarantine"
    ROTATION_OUTLIER = "rotation_outlier"
    SUBFRAME_QUALITY = "subframe_quality"
    CALIBRATION_BIAS = "calibration_bias"
    CALIBRATION_DARK = "calibration_dark"
    CALIBRATION_FLAT = "calibration_flat"
    # RETIRED, kept LOADABLE. There is no fringe calibration type any more
    # (a night-sky flat is a flat, stacks/sky_flat.py) and nothing creates
    # this key. But decision points computed before the collapse are pickled
    # in the durable store under STACK-keyed entries, and `ContextActor.
    # or_equals` unpickles the stored value to compare — a str-Enum unpickles
    # BY VALUE, so a missing value raises and the StateActor retries forever
    # (boot105, 2026-09-25). A value that exists in the store cannot be
    # deleted; it can only be migrated out. Remove this with that migration.
    CALIBRATION_FRINGE = "calibration_fringe"
    # Not a calibration CHOICE but a promotion: "the frames of this stack are
    # blank sky, build a NIGHT-SKY FLAT from them". The user is the only one
    # who can know that — blank-sky frames arrive stamped `Light` like any
    # other, so nothing in the header distinguishes them. The result is an
    # ordinary flat and is chosen through CALIBRATION_FLAT like any other
    # (see `stacks/sky_flat.py`).
    #
    # The VALUE is a persistence identifier: DecisionKeys are pickled into
    # the durable store and a str-Enum unpickles BY VALUE, so a member whose
    # value vanishes fails the ENTIRE settings blob on load (every override,
    # not just its own). It therefore keeps the value it was first stored
    # under. Rename it only with a migration that rewrites the stored keys.
    SKY_FLAT_SOURCE = "fringe_source"
    PROJECT_KIND = "project_kind"          # planner: "lrgb" or "narrowband" (R/G/B = star colour)
    MOSAIC_MEMBERSHIP = "mosaic_membership"  # "standalone": kept out of every mosaic however it overlaps
    SHARING = "sharing"                      # subject = a shared master folder; "shared": this object's masters go there
    TIME_LAPSE_CANVAS = "time_lapse_canvas"  # subject = a mosaic; the night (ISO date) whose extent frames its time-lapse
    TIME_LAPSE_NIGHTS = "time_lapse_nights"  # subject = a mosaic; "A..B" (ISO dates): the nights its time-lapse builds this pass
    TIME_LAPSE_LOOK = "time_lapse_look"      # subject = a mosaic; the id of the saved Hubble look its time-lapse bakes with
    TIME_LAPSE_SKIP = "time_lapse_skip"      # subject = a mosaic; "stack:frames ..." as-of states its time-lapse treats as not yet shot


# Lower precedence = applied first by resolve_decisions.
DECISION_PRECEDENCE: dict["DecisionType", int] = {
    DecisionType.QUARANTINE: 0,
    DecisionType.ROTATION_OUTLIER: 1,
    DecisionType.SUBFRAME_QUALITY: 2,
}


class BinaryChoice(str, Enum):
    INCLUDE = "include"
    EXCLUDE = "exclude"


class ObjectType(str, Enum):
    STACK = "stack"
    TARGET = "target"
    MOSAIC = "mosaic"
    # A run inside a stack. Run-level keys need their own type: a run's hash
    # is its oldest subframe's, and so is its stack's, so the run holding
    # the stack's oldest sub has the stack's id -- typed as STACK its key
    # would be the stack-level key (whole stack quarantined, 2026-10-01).
    RUN = "run"


_CAL_TYPE_TO_DECISION_TYPE: dict[str, DecisionType] = {
    "bias": DecisionType.CALIBRATION_BIAS,
    "dark": DecisionType.CALIBRATION_DARK,
    "flat": DecisionType.CALIBRATION_FLAT,
}


@dataclass(frozen=True, order=True)
class DecisionKey:
    """A typed key into the decision overrides dict.

    `parent_stack_id` is the stack hash that owns this decision — used
    by per-stack cache filtering. For stack/target/mosaic-level
    decisions, `parent_stack_id == subject_id`. For run-level decisions,
    `subject_id` is the run hash and -- for quarantine -- `object_type`
    is RUN, never inferred from subject != parent (see ObjectType.RUN).
    """
    decision_type: DecisionType
    object_type: ObjectType
    parent_stack_id: str
    subject_id: str

    def __hash__(self):
        return hash_dataclass(self)

    def matches_stack(self, stack_id: str) -> bool:
        """True if this decision belongs to the given stack."""
        return self.parent_stack_id == stack_id

    @classmethod
    def quarantine(
        cls,
        object_type: "ObjectType",
        object_id: str,
        parent_stack_id: str | None = None,
    ) -> "DecisionKey":
        """Stack/target/mosaic-level key, or -- with `parent_stack_id` -- the
        RUN-level key (quarantine, RUN, stack, run). The run type is what
        keeps the run that carries the stack's own id distinct from the
        stack-level key."""
        if parent_stack_id is not None:
            return cls(
                DecisionType.QUARANTINE, ObjectType.RUN, parent_stack_id, object_id,
            )
        return cls(DecisionType.QUARANTINE, object_type, object_id, object_id)

    @classmethod
    def sky_flat_source(cls, stack_id: str) -> "DecisionKey":
        """Whether this stack's frames are blank sky to build a NIGHT-SKY
        FLAT from. A whole-stack decision, so subject and parent are the same
        — the same shape `subframe_quality` uses."""
        return cls(
            DecisionType.SKY_FLAT_SOURCE, ObjectType.STACK, stack_id, stack_id,
        )

    @classmethod
    def project_kind(cls, object_type: "ObjectType", object_id: str) -> "DecisionKey":
        """What a target or mosaic is for: "lrgb", or "narrowband" with R/G/B
        as star colour. The planner infers it from the hours shot
        (`planner.inventory.project_kind`); this override says otherwise.
        The choice is the kind string."""
        return cls(DecisionType.PROJECT_KIND, object_type, object_id, object_id)

    @classmethod
    def mosaic_membership(cls, target_id: str) -> "DecisionKey":
        """Whether a target may be folded into a mosaic. Membership is
        inferred from footprint overlap alone, and only the user knows two
        overlapping fields are different projects: the choice "standalone"
        keeps the target out of every mosaic (`mosaics.identification`)."""
        return cls(DecisionType.MOSAIC_MEMBERSHIP, ObjectType.TARGET, target_id, target_id)

    @classmethod
    def time_lapse_canvas(cls, mosaic_id: str) -> "DecisionKey":
        """The night (an ISO date) whose extent frames this mosaic's
        time-lapse (`pipelines/time_lapse.py`). Absent: the newest night —
        which moves as the project grows, re-framing and re-keying every
        frame; pinning it keeps the frames built so far built."""
        return cls(DecisionType.TIME_LAPSE_CANVAS, ObjectType.MOSAIC, mosaic_id, mosaic_id)

    @classmethod
    def time_lapse_nights(cls, mosaic_id: str) -> "DecisionKey":
        """The window of nights this mosaic's time-lapse builds in one pass,
        "A..B" with inclusive ISO dates; absent: every night. A night's
        native intermediates are products a trace keeps alive, so the
        window is what bounds the disk (`pipelines/time_lapse.py`)."""
        return cls(DecisionType.TIME_LAPSE_NIGHTS, ObjectType.MOSAIC, mosaic_id, mosaic_id)

    @classmethod
    def time_lapse_look(cls, mosaic_id: str) -> "DecisionKey":
        """Which saved look (`web_server/backend/finish_saves.py`, the id of a
        save of the mosaic's production Hubble finish) the time-lapse bakes
        its frames with; absent: the finish's defaults. A decision rather
        than "the newest save" because a pipeline's trace is cached on its
        config, and only a config change re-bakes the frames."""
        return cls(DecisionType.TIME_LAPSE_LOOK, ObjectType.MOSAIC, mosaic_id, mosaic_id)

    @classmethod
    def time_lapse_skip(cls, mosaic_id: str) -> "DecisionKey":
        """As-of states the time-lapse leaves out, "stack:frames" pairs
        separated by spaces: that stack, on the nights its membership holds
        exactly that many frames, counts as not yet shot. For a state the
        photometric calibration refuses (a 22-frame B stack through cloud,
        2026-03-10): the refusal is right and deterministic, and left in it
        fails every frame until the stack's next run (23 nights)."""
        return cls(DecisionType.TIME_LAPSE_SKIP, ObjectType.MOSAIC, mosaic_id, mosaic_id)

    @classmethod
    def sharing(cls, object_type: "ObjectType", object_id: str, folder: str) -> "DecisionKey":
        """This stack's, target's or mosaic's masters are published into the
        shared master folder `folder` (`stacks.publish_shared`). Opt-in, one
        key per object and folder; a target or mosaic choice sends every
        component stack, the way quarantine does. Absent: never shared."""
        return cls(DecisionType.SHARING, object_type, object_id, folder)

    @classmethod
    def rotation_outlier(cls, stack_id: str, run_id: str) -> "DecisionKey":
        return cls(
            DecisionType.ROTATION_OUTLIER, ObjectType.STACK, stack_id, run_id,
        )

    @classmethod
    def subframe_quality(cls, stack_id: str) -> "DecisionKey":
        return cls(
            DecisionType.SUBFRAME_QUALITY, ObjectType.STACK, stack_id, stack_id,
        )

    @classmethod
    def calibration(
        cls, cal_type: str, stack_id: str, run_id: str,
    ) -> "DecisionKey":
        return cls(
            _CAL_TYPE_TO_DECISION_TYPE[cal_type],
            ObjectType.STACK,
            stack_id,
            run_id,
        )


@dataclass(frozen=True)
class DecisionPoint:
    key: DecisionKey
    decision_type: DecisionType
    default_choice: Any
    title: str
    description: str
    metadata: frozendict = field(default_factory=frozendict)
    object_type: ObjectType = ObjectType.STACK
    object_id: str = ""
    subject_id: str = ""

    def __hash__(self):
        return hash_dataclass(self)

    @staticmethod
    def make(
        key: DecisionKey,
        title: str,
        description: str,
        metadata: dict | frozendict = frozendict(),
    ) -> "DecisionPoint":
        return DecisionPoint(
            key=key,
            decision_type=key.decision_type,
            default_choice=None,  # Filled by resolve_decision's lazy default
            title=title,
            description=description,
            metadata=frozendict(metadata) if isinstance(metadata, dict) else metadata,
            object_type=key.object_type,
            object_id=key.parent_stack_id,
            subject_id=key.subject_id,
        )


@dataclass(frozen=True)
class DecisionOverride:
    choice: Any

    def __hash__(self):
        return hash_dataclass(self)


def _decisions_key(object_type: ObjectType, object_id: str):
    """Context key for per-object decision storage."""
    return ("decisions", object_type.value, object_id)


# A trace resolves thousands of decisions, and `resolve_decision` refreshes
# each one's default for the UI with a write to the context. Written one at
# a time those were 5,500 round trips to the context actor, 23 s of a
# 144-stack mosaic's 123 s trace (2026-12-10). Under `batched_decision_writes`
# the refreshes merge in memory and go in one call when the batch closes.
_batch: contextvars.ContextVar[dict | None] = contextvars.ContextVar("decision_writes", default=None)


@contextmanager
def batched_decision_writes():
    pending: dict = {}
    token = _batch.set(pending)
    try:
        yield
    finally:
        _batch.reset(token)
        if pending:
            from context import context
            context.or_equals_many(pending)


def _refresh_for_ui(obj_key, decision: DecisionPoint) -> None:
    pending = _batch.get()
    if pending is None:
        from context import context
        context.or_equals(obj_key, {decision.key: decision})
    else:
        pending.setdefault(obj_key, {})[decision.key] = decision


def resolve_decision(
    decision: DecisionPoint,
    overrides: frozendict[DecisionKey, DecisionOverride],
    default: Any,
) -> Any:
    """Resolve a decision value.

    Two-tier resolution:
    1. User override → return immediately.
    2. Otherwise → compute the default fresh from the supplied callable
       (or use the value).

    The cache in context is kept up to date for the UI's benefit (what
    list_decisions reads) but is never consulted as the source of truth
    here. A "default" is by definition "what the current code would
    pick now"; serving a stale cached default for a calibration choice
    that no longer exists in cal_stacks is the bug class this avoids.
    Computing fresh on every call is cheap relative to the work that
    follows it — the heavy index-building inside callers like
    resolve_calibration is amortized once per call site, not per
    decision.
    """
    from dataclasses import replace

    value = default() if callable(default) else default

    # Refresh the cached DecisionPoint so the UI display path sees the
    # current default. Pipeline never reads back from this cache.
    decision = replace(decision, default_choice=value)
    _refresh_for_ui(_decisions_key(decision.object_type, decision.object_id), decision)

    override = overrides.get(decision.key)
    if override is not None:
        return override.choice

    return value


def get_decisions_for_object(
    object_type: ObjectType, object_id: str,
) -> dict[DecisionKey, DecisionPoint]:
    """Read all decisions for a specific object from context."""
    from context import context
    return context.get(_decisions_key(object_type, object_id), {})


# Decisions that change nothing a pipeline computes, so they must not enter
# any cache key: SHARING only says where a finished master is copied
# (`stacks.publish_shared`) — baked into the stack's key it would re-stack the
# master on every toggle.
OUTSIDE_THE_PIPELINE = frozenset({DecisionType.SHARING})


def decisions_for_stack(
    decision_overrides: frozendict, stack_id: str,
) -> frozendict:
    """Filter decision overrides to only those keyed to a specific stack.

    Passing per-stack filtered decisions into @node functions ensures
    that changing one stack's decisions doesn't invalidate another
    stack's cache.
    """
    return frozendict({
        k: v for k, v in decision_overrides.items()
        if k.matches_stack(stack_id) and k.decision_type not in OUTSIDE_THE_PIPELINE
    })


def decisions_for_objects(
    decision_overrides: frozendict, object_ids,
) -> frozendict:
    """Filter decision overrides to those OWNED by any id in `object_ids` —
    the containment closure of a pipeline's entity (the object itself plus
    every contained object: a mosaic's targets, their stacks).

    `parent_stack_id` is the owning object's id for every DecisionKey shape
    (== subject_id for object-level keys, == the owning stack for run-level
    keys), so ownership is a single-field membership test.

    The mosaic/target analogue of `decisions_for_stack`, and the same
    invariant: a decision on an UNRELATED object must never move this
    pipeline's cache keys. Before this existed, mosaic pipelines baked the
    global overrides dict — one quarantine click on any object re-keyed
    every mosaic's full-config consumers (place_image and downstream)."""
    ids = frozenset(object_ids)
    return frozendict({
        k: v for k, v in decision_overrides.items()
        if k.parent_stack_id in ids and k.decision_type not in OUTSIDE_THE_PIPELINE
    })
