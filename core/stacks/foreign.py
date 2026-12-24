"""Foreign stacks: another user's master, admitted as a Stack with no
subframes here.

A master found in a shared master folder (`metadata.shared_masters`) becomes
a `ForeignStack`: every attribute a Target or a mosaic reads (filter,
exposure, integration, dates, sensor, centre, scale, rotation, footprint)
comes from the master's own header and sidecar, and its `contents` are
empty. It joins target identification like any stack, so two users pushing
overlapping panels get the same mosaic on both machines without anyone
doing anything. The pipelines take its master from disk (`foreign_master`)
where they would stack and calibrate a local one.

MERGING. Every foreign stack merges — "people may wish to merge masters they
no longer have the raw subframes for". The pipeline stamp
(`hashing.pipeline_stamp`) only LABELS. The reference is the masters this
instance has built, per pipeline (`local_pipeline_stamps`): a foreign master
that names its pipeline (the publisher's `shared` sidecar section) is judged
against that pipeline's own masters here, so a master by "Siril + GraXpert
+ OSS Mosaic" is SAME when this instance's Siril + GraXpert masters carry
its stamp, OTHER when they carry a different one (another version of
AstroFlow, or an edited copy of the pipeline), and UNKNOWN (no label, no
concern) while that pipeline has built nothing here. A master naming a
pipeline not installed here is OTHER; one naming none is judged against
every master built here. OTHER, and no stamp at all (stacked outside
AstroFlow), merge with a CONCERN on the stack saying which, which the
target and mosaic pages bubble up. A master with no stamp is a raw
integration: it goes through this instance's own post-stack calibration
first (`foreign_post_processed_master`), so what the mosaic merges is on the
same flux scale and background as everything else.

IDENTITY. A master whose pipeline declared what it is (`stacks.master_identity`)
is the publisher's own stack here: the same content hash, sensor and
footprint, and the master and raw-master identities the publisher's later
steps key on, so this instance keys every later step of the panel as the
publisher does. Any other master is named by its own hash and the pipeline
label. `stable_hash` is the master's `STBLHASH` — its oldest subframe,
stamped by the AstroFlow that stacked it — so a foreign master of the very
subframes a local stack holds (the user's own published copy coming back;
a remote-observatory dataset two members both bought) collides with the local
stack's key and the local one wins (`combine_dicts`, local last). Two
foreign masters of one stable hash (a re-push whose predecessor the sync tool
has not yet deleted) keep the admitted one, then the smaller call hash.
"""
from __future__ import annotations

import dataclasses
import datetime
from dataclasses import dataclass
from pathlib import Path

import structlog
from beartype import beartype
from frozendict import frozendict

from attributes.astrometric_attributes import AstrometricAttributes
from cache.context_ref import ContextRef
from decorators import node
from hashing import hash_list
from metadata.classes import ImageMetadata, MetadataDict
from stacks.composite_stack import Stack, StacksDict
from stacks.run import RunsDict
from units import Celsius, Seconds

log = structlog.get_logger()

#: The sidecar section `stacks.publish_shared` writes beside a published
#: master: what the consumer cannot read from the master itself.
SHARED_SECTION = "shared"


@beartype
@dataclass(frozen=True)
class ForeignStack(Stack):
    """A Stack whose master was made elsewhere; `contents` is empty."""
    master_path: str = ""
    shared_dir: str = ""          # the shared master folder it was found in
    pipeline_stamp: str = ""      # the master's PIPEHASH; "" = stacked outside AstroFlow
    pipeline_name: str = ""       # the pipeline the publisher named; "" = not said
    # The stamp matches a master this instance built with that pipeline (True),
    # does not (False), or there is nothing here to compare with yet (None).
    same_pipeline: bool | None = None
    observer: str | None = None   # OBSERVER, for credit — never for merging
    # Set when the master's pipeline declared its identities
    # (`stacks.master_identity`): the master as that pipeline hands it on,
    # and the identity of the raw master its canvas is measured on.
    master: ImageMetadata | None = None
    raw_identity: str = ""

    @classmethod
    def from_master(cls, meta: ImageMetadata, *, same_pipeline: bool | None, shared_dir: str) -> "ForeignStack":
        from file_io.sidecar import get_section
        from hashing.pipeline_stamp import stamp_of
        from stacks.master_identity import declared, stack_attributes
        h = meta.header
        shared = get_section(meta.filename, SHARED_SECTION) or {}
        own = dict(
            state=frozendict(), contents=RunsDict(), master_path=str(meta.filename), shared_dir=shared_dir,
            pipeline_stamp=stamp_of(h) or "", pipeline_name=str(shared.get("pipeline") or ""),
            same_pipeline=same_pipeline,
            observer=(str(shared.get("observer") or h.get("OBSERVER") or "").strip() or None))
        identity = declared(meta.filename)
        if identity is not None:
            return cls(**stack_attributes(identity["stack"]), **own,
                       master=dataclasses.replace(meta, content_hash=identity["master"]),
                       raw_identity=identity["raw"])
        exposure = Seconds(float(h.get("EXPTIME") or h.get("EXPOSURE") or 0.0))
        integration = Seconds(float(shared.get("integration_s") or meta.master_integration_s or exposure))
        temperature = h.get("CCD-TEMP", h.get("SET-TEMP"))
        content_hash = meta.content_hash
        frames = MetadataDict({content_hash: meta})
        astrometric = AstrometricAttributes.from_frames([content_hash], frames)
        return cls(
            # No declared identity: the label is part of it, so a stamp that
            # starts matching re-keys the targets and mosaics the stack is
            # in and the concern is re-judged.
            content_hash=hash_list([content_hash, {True: "same", False: "other", None: "unknown"}[same_pipeline]]),
            # An AstroFlow master names its oldest subframe; any other master
            # is only its pixels.
            stable_hash=str(h.get("STBLHASH") or meta.stable_hash),
            oldest_date=_date(shared.get("oldest_date"), h["DATE-OBS"]),
            newest_date=_date(shared.get("newest_date"), _first(h, ("DATE-END", "DATE-OBS"))),
            image_type="light",
            camera=str(h.get("INSTRUME") or ""),
            filter=(str(h["FILTER"]) if h.get("FILTER") not in (None, "") else None),
            mean_temperature=Celsius(float(temperature) if temperature is not None else 0.0),
            exposure=exposure,
            integration=integration,
            width_pixels=meta.width_pixels,
            height_pixels=meta.height_pixels,
            camera_id_hash=None,
            **dataclasses.asdict(astrometric),
            **own,
        )


def _date(iso: str | None, fallback) -> datetime.datetime:
    """UTC-aware, like every local stack's dates (`clustering.quiesce._utc`):
    a naive date from another program's header cannot be compared with them."""
    from clustering.quiesce import _utc
    if iso:
        try:
            return _utc(datetime.datetime.fromisoformat(str(iso)))
        except ValueError:
            pass
    return _utc(fallback)


def _first(header, keys):
    return next((header[k] for k in keys if header.get(k) not in (None, "")), None)


#: The headers a foreign master is read by, and what stands in when one is
#: missing — said on the stack as a concern, so the user knows what was
#: assumed. (FILTER "none" is `normalize_header`'s stand-in for no FILTER.)
_IMPORTANT_HEADERS = (
    ("IMAGETYP", "read as a light master (it sits in a shared master folder)"),
    ("FILTER", "no filter: it cannot be flux-calibrated or joined to a channel"),
    ("EXPTIME", "exposure unknown (0 s)"),
    ("INSTRUME", "camera unknown"),
)


def missing_headers(header) -> list[str]:
    """One line per important header the master lacks, with what stands in."""
    return [f"{key}: {assumed}" for key, assumed in _IMPORTANT_HEADERS
            if header.get(key) in (None, "", "none")]


def is_foreign(stack) -> bool:
    return isinstance(stack, ForeignStack)


def shared_dir_of(path: str | Path, shared_dirs: tuple[str, ...]) -> str:
    """The configured shared folder `path` lies under ('' when none does)."""
    p = Path(path)
    for d in shared_dirs:
        if p.is_relative_to(Path(d)):
            return str(d)
    return ""


def same_pipeline_as_here(meta: ImageMetadata, local_stamps: tuple) -> bool | None:
    """Whether a shared master's pipeline made the same masters here: True,
    False, or None when there is nothing to compare with yet (see the module
    docstring). `local_stamps` are `(pipeline name, stamp)` pairs of the
    masters this instance built."""
    from file_io.sidecar import get_section
    from hashing.pipeline_stamp import stamp_of
    stamp = stamp_of(meta.header)
    if not stamp:
        return False
    by_pipeline: dict[str, set] = {}
    for pipeline, s in local_stamps:
        by_pipeline.setdefault(pipeline, set()).add(s)
    name = str((get_section(meta.filename, SHARED_SECTION) or {}).get("pipeline") or "")
    if name in by_pipeline:
        return stamp in by_pipeline[name]
    if name:
        from pipelines.registry import registered_pipeline_names
        return None if name in registered_pipeline_names() else False
    every = {s for stamps in by_pipeline.values() for s in stamps}
    return (stamp in every) if every else None


def choose_foreign_masters(masters: dict, hashes, local_stamps) -> list[tuple[ImageMetadata, bool | None]]:
    """One master per stable hash among `hashes` (keys into `masters`), with
    whether our pipeline made it (`same_pipeline_as_here`): that one wins,
    then the smaller hash."""
    chosen: dict[str, tuple] = {}
    for h in hashes:
        meta = masters[h]
        same = same_pipeline_as_here(meta, local_stamps)
        key = str(meta.header.get("STBLHASH") or meta.stable_hash)
        rank = (same is not True, meta.content_hash)
        if key not in chosen or rank < chosen[key][0]:
            chosen[key] = (rank, meta, same)
    return [(meta, same) for _key, (_rank, meta, same) in sorted(chosen.items())]


@node(resources={"diskcache": 0.001})
def identify_foreign_stacks(
    shared_ref: ContextRef, hashes: tuple, local_stamps: tuple, shared_dirs: tuple,
    local: StacksDict | None = None,
) -> StacksDict:
    """The foreign stacks for the shared masters `hashes` (keys into
    `shared_ref`), one per stable hash, labelled by whether the master's
    pipeline made the same masters here (`local_stamps`: the `(pipeline,
    stamp)` pairs of the masters this instance built). A master of subframes this
    library holds itself — the stable hash is one of `local`'s, the stacks
    identified for the same pointing — is skipped: it is our own published
    copy coming back, or a remote-observatory dataset two members both own,
    and the local stack IS that stack."""
    out = StacksDict()
    n_same = n_ours = 0
    for meta, same in choose_foreign_masters(shared_ref.get(), hashes, local_stamps):
        if local is not None and str(meta.header.get("STBLHASH") or meta.stable_hash) in local:
            n_ours += 1
            continue
        try:
            stack = ForeignStack.from_master(
                meta, same_pipeline=same,
                shared_dir=shared_dir_of(meta.filename, shared_dirs))
        except Exception as e:
            log.warning("shared master not admissible as a stack",
                        file=str(meta.filename), error=str(e))
            continue
        n_same += same is True
        # In the node body: the key hashes only this source (stable_center, 2026-10-27).
        assert stack.stable_center, "foreign stack without a stable centre"
        out[stack.stable_hash] = ContextRef.store(("stacks", stack.stable_hash), stack)
    log.info("identified foreign stacks", candidates=len(hashes), stacks=len(out),
             same_pipeline=n_same, ours=n_ours)
    return out


@node(resources={"diskcache": 0.001}, reports_concerns=True)
def foreign_master(stack: ForeignStack) -> ImageMetadata:
    """A foreign stack's master, as the pipelines expect one: the file on
    disk, re-identified under this op's call hash exactly as
    `pipelines.subframe.subframe_channel` does for a raw frame (the runtime
    stamps the blank `content_hash` with the call hash, keeping the
    pure-Merkle handle/value equality every trace prediction depends on).
    Files the concern that labels a master our pipeline did not make."""
    import concerns
    from metadata.image_metadata import compute_image_metadata
    if not stack.pipeline_stamp:
        concerns.warn(
            "Stacked outside AstroFlow",
            f"{Path(stack.master_path).name} carries no pipeline stamp, so it was integrated by "
            "another program. It is calibrated here (Gaia flux scale, background, pedestal) and "
            "merged; its integration and rejection are whatever that program did.",
            observer=stack.observer)
    elif stack.same_pipeline is False:
        from pipelines.registry import registered_pipeline_names
        who = Path(stack.master_path).name + (f" ({stack.observer})" if stack.observer else "")
        name = stack.pipeline_name
        if name and name in registered_pipeline_names():
            concerns.warn(
                f"Made by another version of {name}",
                f"{who} was made by a pipeline named {name!r}, as one here, but its stamp matches no "
                f"master that pipeline built on this instance: another version of AstroFlow, or an "
                f"edited copy of the pipeline. The same frames would not come out the same here. It is "
                f"merged as it is.",
                observer=stack.observer, pipeline_stamp=stack.pipeline_stamp, pipeline=name)
        elif name:
            concerns.warn(
                f"Made by {name}",
                f"{who} was made by the pipeline {name!r}, which is not installed on this instance. It is "
                f"merged as it is.",
                observer=stack.observer, pipeline_stamp=stack.pipeline_stamp, pipeline=name)
        else:
            concerns.warn(
                "Made by a different pipeline",
                f"{who} was post-processed by an AstroFlow pipeline whose stamp matches no master built "
                f"on this instance (another pipeline, or another version of the code), and its sidecar "
                f"does not name it. It is merged as it is.",
                observer=stack.observer, pipeline_stamp=stack.pipeline_stamp)
    # Before compute_image_metadata: its own log capture resets structlog on
    # the way out, so a concern filed after it is logged but never stored.
    from file_io.generic import read_header
    missing = missing_headers(read_header(Path(stack.master_path)))
    if missing:
        concerns.warn(
            "Missing headers",
            f"{Path(stack.master_path).name} lacks headers AstroFlow reads a master by:\n"
            + "\n".join(f"• {line}" for line in missing),
            missing=[line.split(":")[0] for line in missing], observer=stack.observer)
    meta = compute_image_metadata._function(Path(stack.master_path))
    return dataclasses.replace(meta, content_hash="")


def other_pipeline_concern(stack: ForeignStack) -> tuple[str, str, dict] | None:
    """`(title, text, fields)` for a declared master a pipeline other than
    ours here made; None when ours made it or there is nothing to compare."""
    if stack.same_pipeline is not False:
        return None
    from pipelines.registry import registered_pipeline_names
    who = Path(stack.master_path).name + (f" ({stack.observer})" if stack.observer else "")
    name = stack.pipeline_name
    fields = {"observer": stack.observer, "pipeline_stamp": stack.pipeline_stamp}
    if name and name in registered_pipeline_names():
        return (f"Made by another version of {name}",
                f"{who} was made by a pipeline named {name!r}, as one here, but its stamp matches no "
                f"master that pipeline built on this instance: another version of AstroFlow, or an "
                f"edited copy of the pipeline. The same frames would not come out the same here. It is "
                f"merged as it is.", fields | {"pipeline": name})
    if name:
        return (f"Made by {name}",
                f"{who} was made by the pipeline {name!r}, which is not installed on this instance. It is "
                f"merged as it is.", fields | {"pipeline": name})
    return ("Made by a different pipeline",
            f"{who} was post-processed by an AstroFlow pipeline whose stamp matches no master built "
            f"on this instance (another pipeline, or another version of the code), and its sidecar "
            f"does not name it. It is merged as it is.", fields)


@node(resources={"diskcache": 0.001}, reports_concerns=True, sidecar_witness=True)
def note_other_pipeline(stack: ForeignStack, master: ImageMetadata) -> None:
    """File the concern that labels a declared master our pipeline did not
    make. It reads the master: a re-published one is judged again."""
    import concerns
    concern = other_pipeline_concern(stack)
    if concern is not None:
        title, text, fields = concern
        concerns.warn(title, text, **fields)


def foreign_post_processed_master(stack: ForeignStack, config, post_process):
    """What a pipeline's per-stack recipe returns for a foreign stack: a
    master that declares its identity under that identity, so every later
    step is keyed as its publisher keys it; another AstroFlow master as it
    is; any other master through THIS pipeline's post-stack calibration
    `post_process(stack, config, master)` — a raw integration from another
    program has neither the Gaia flux scale nor the background treatment the
    merge assumes."""
    from metadata.solve_nodes import inherit_plate_solution
    if stack.master is not None:
        if stack.same_pipeline is False:
            note_other_pipeline(stack, stack.master)
        return stack.master
    master = foreign_master(stack)
    if stack.pipeline_stamp:
        return master
    return inherit_plate_solution(post_process(stack, config, master), master)


def foreign_geometry_master(stack: ForeignStack):
    """The master a foreign stack's place on the canvas is measured on: the
    post-processed master under its RAW master's identity when it declares
    one (it carries the raw master's plate solution, so the canvas is the
    publisher's, key and value), the master itself otherwise."""
    if stack.master is not None:
        return dataclasses.replace(stack.master, content_hash=stack.raw_identity)
    return foreign_master(stack)


def local_pipeline_stamps() -> tuple[tuple[str, str], ...]:
    """The `(pipeline name, stamp)` pairs of the post-processed masters THIS
    instance built — the reference a foreign master's stamp is judged
    against. Read from the product version log (every current master, every
    pipeline) and the masters' SIDECARS (the header there is the file's at
    landing, and it is what a consumer reads of a published copy); head-only
    (the durable store), like the orphan sweep."""
    from context.cache import get_durable_cache
    from hashing.pipeline_stamp import stamp_of
    from metadata.sidecar_io import read_image_metadata
    dc = get_durable_cache()
    stamps: set[tuple[str, str]] = set()
    for k in list(dc):
        if not (isinstance(k, tuple) and len(k) == 6 and k[0] == "product_versions"
                and k[1] == "Stack" and k[4] == "Post-Processed"):
            continue
        for entry in dc.get(k) or []:
            path = Path(str(entry.get("path", "")))
            if not path.is_file():
                continue
            try:
                meta = read_image_metadata(path)
            except Exception:
                continue
            stamp = stamp_of(meta.header) if meta is not None else None
            if stamp:
                stamps.add((str(k[3]), stamp))
    return tuple(sorted(stamps))


def assign_to_spatial_groups(
    masters: dict, metadata: MetadataDict, spatial_groups: list, overlap_fraction: float,
) -> tuple[dict[int, list[str]], list[list[str]]]:
    """Which spatial group of raw frames each shared master points at — by
    the pointing test `cluster_by_image_center` groups frames with
    (`clustering.spatial.pointing` / `same_pointing`) — so a foreign panel
    joins the local stacks of its pointing in ONE `identify_targets` call and
    lands in the same Target. Masters matching no local pointing are grouped
    among themselves by the same test, one group per pointing:
    `identify_targets` separates by sensor, scale and rotation, never by
    position, so two panes handed to it together would become one Target.
    Returns ({group index: [content hashes]}, [[content hashes], ...] of the
    pointings of their own)."""
    from clustering.spatial import find_groups, pointing, same_pointing

    group_pointings = [
        [pointing(metadata, h, overlap_fraction)
         for h in g if h in metadata and metadata[h].plate_solution is not None]
        for g in spatial_groups
    ]
    by_group: dict[int, list[str]] = {}
    own: dict[str, tuple] = {}
    for h, meta in sorted(masters.items()):
        if meta.plate_solution is None:
            continue
        mine = pointing(MetadataDict({h: meta}), h, overlap_fraction)
        matches = [i for i, frames in enumerate(group_pointings)
                   if any(same_pointing(mine, f) for f in frames)]
        if matches:
            by_group.setdefault(matches[0], []).append(h)
        else:
            own[h] = mine
    own_groups = find_groups(own, same_pointing, 1)
    return by_group, [sorted(g) for g in sorted(own_groups, key=lambda g: sorted(g)[0])]
