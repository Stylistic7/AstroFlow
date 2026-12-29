"""The masters this cluster stands behind in a sharing folder
(`shared_output.session`).

The masters of the objects carted into a sharing folder are copied into it
like every other product of theirs. What makes one of them a panel in
somebody else's mosaic is this cluster's LIST:
`<folder>/_shared/masters/<cluster>.json` is rewritten to name exactly
the post-stack-calibrated masters, made under the folder's recipe, that this
cluster currently has and would lend. That happens at the end of every full
pass and, for the masters already in the folder, every few seconds while a
pass runs: a panel is somebody else's to use as soon as it is stacked and
solved, not when its maker has finished everything else it was doing.
A master that is no longer named (stacked again under a new call hash, its
stack quarantined, its frames deleted) stops being read by the others
(`metadata.shared_masters`), and their mosaics form again without it. The
file itself stays where it is: nothing is deleted from a sharing folder.
The list is this cluster's alone to write, recomputed from its products
every pass, and nothing is remembered between passes.

WHICH MASTERS. Those of every local stack of the objects carted into the
folder, except a quarantined stack's and one
kept out of mosaics (`withheld_stacks`), and one the share gate holds back
(`metadata.share_gate`) unless its person lends it all the same
(`shared_output.session.lent_anyway`). Only local stacks are listed (another cluster's
master is theirs to list), and only masters that carry a pipeline stamp, a
plate solution and their identities (what a receiver needs to admit them).

WHAT IS WRITTEN. The list, and into each listed master's own sidecar a
`shared` section with what the master cannot say itself: the stack's first
and last night, its effective integration, the subframe count, the
pipeline's name, OBSERVER for credit, and under `despite` the share gate's
reasons it was lent in spite of.
"""
from __future__ import annotations

from pathlib import Path

import structlog

from stacks.foreign import SHARED_SECTION

log = structlog.get_logger()


def withheld_stacks(ui_mosaics: dict, ui_targets: dict, decision_overrides, stack_of) -> set[str]:
    """The ids of the stacks whose masters are not listed: a
    quarantined stack, every stack of a quarantined target or mosaic, and
    every stack of a target kept out of mosaics. A quarantine is local and
    ends at the master (`targets.target_channel.live_target`): withholding
    the master is how it reaches the group, whose mosaics re-form without
    it. A standalone target is in no mosaic here, so it is in nobody's."""
    from decisions.decisions import ObjectType
    from decisions.quarantine import Quarantine
    from mosaics.identification import standalone_targets
    quarantine = Quarantine(decision_overrides or {}, stack_of)
    targets = set(quarantine.explicit[ObjectType.TARGET]) | set(standalone_targets(decision_overrides or {}))
    for mid in quarantine.explicit[ObjectType.MOSAIC]:
        targets.update(ui_mosaics.get(mid, {}).get("target_ids", ()))
    out = {sid for tid in targets for sid in ui_targets.get(tid, {}).get("stack_ids", ())}
    out.update(sid for t in ui_targets.values() for sid in t.get("stack_ids", ()) if quarantine.stack(sid))
    return out


def current_masters(stack_ids: set[str]) -> list[tuple[str, str, Path]]:
    """`(stack_id, pipeline, path)` of every current post-processed master
    of the given local stacks, from the product version log (head-only)."""
    from context.cache import get_durable_cache
    dc = get_durable_cache()
    out = []
    for k in list(dc):
        if not (isinstance(k, tuple) and len(k) == 6 and k[0] == "product_versions"
                and k[1] == "Stack" and k[2] in stack_ids and k[4] == "Post-Processed"):
            continue
        entries = dc.get(k) or []
        if not entries:
            continue
        path = Path(str(entries[-1].get("path", "")))
        if path.is_file():
            out.append((str(k[2]), str(k[3]), path))
    return sorted(out, key=lambda e: (e[0], e[1], str(e[2])))


def _publishable(path: Path) -> bool:
    """A master a consumer can admit: its SIDECAR (what travels with the
    copy) carries the stamp, both hashes, a plate solution and what the
    master is (`stacks.master_identity`), which makes the consumer's work
    the same work as ours."""
    from file_io.sidecar import get_section
    from stacks.master_identity import declared
    from hashing.pipeline_stamp import stamp_of
    from metadata.sidecar_io import read_image_metadata
    try:
        meta = read_image_metadata(path)
    except Exception:
        return False
    if meta is None:
        return False
    header = meta.header
    solution = get_section(path, "plate_solution")
    return bool(stamp_of(header) and header.get("CALLHASH") and header.get("STBLHASH")
                and declared(path) is not None
                and isinstance(solution, dict) and solution.get("data") is not None)


def _shared_section(stack_id: str, pipeline: str, ui_stack: dict, header: dict) -> dict:
    return {
        "observer": str(header.get("OBSERVER") or "").strip() or None,
        "oldest_date": ui_stack.get("oldest_date"),
        "newest_date": ui_stack.get("newest_date"),
        "integration_s": ui_stack.get("integration"),
        "n_frames": len(ui_stack.get("filenames") or ()),
        "pipeline": pipeline,
    }


def _concerns_from_the_cache(stack_id: str) -> list[dict]:
    from context import get_cache
    from metadata.share_gate import concerns_from_cache
    return concerns_from_cache(get_cache(), stack_id)


def lendable(output_dir: Path, masters: list, ui_stacks: dict, concerns_of=_concerns_from_the_cache,
             anyway=frozenset()) -> list[str]:
    """The paths inside `output_dir` of the `masters` (`(stack_id, pipeline,
    path)`) a receiver can admit and the share gate lets go, each described
    in its sidecar. `concerns_of(stack_id)` feeds the gate: the cache by
    default, a test's own answer otherwise. The stacks in `anyway` are lent
    whatever the gate says, and their sidecars say what it said."""
    from file_io.sidecar import get_section, set_section
    from metadata.sidecar_io import read_image_metadata
    from metadata.share_gate import stacks_readiness

    # The share gate (metadata/share_gate.py): what would make the group's
    # map worse stays home, and the UI has already said why.
    verdicts = stacks_readiness(ui_stacks, masters, concerns_of)
    out: set[str] = set()
    for stack_id, pipeline, path in masters:
        if not path.is_relative_to(output_dir) or not _publishable(path):
            continue
        verdict = verdicts.get(stack_id)
        despite = [r["code"] for r in verdict["blocking"]] if verdict and not verdict["ready"] else []
        if despite and stack_id not in anyway:
            log.info("master held back by the share gate", file=path.name, stack=stack_id[:8], reasons=despite)
            continue
        section = _shared_section(stack_id, pipeline, ui_stacks.get(stack_id, {}), read_image_metadata(path).header)
        if despite:
            log.info("master lent in spite of the share gate", file=path.name, stack=stack_id[:8], reasons=despite)
            section["despite"] = despite
        if get_section(path, SHARED_SECTION) != section:
            set_section(path, SHARED_SECTION, section)
        out.add(path.relative_to(output_dir).as_posix())
    return sorted(out)


def stacks_carted(carted: list, ui_mosaics: dict, ui_targets: dict) -> set[str]:
    """The ids of the stacks of the objects (`(type, id)`) carted into a folder."""
    targets = {i for t, i in carted if t == "target"}
    for t, i in carted:
        if t == "mosaic":
            targets.update(ui_mosaics.get(i, {}).get("target_ids", ()))
    return ({i for t, i in carted if t == "stack"}
            | {sid for tid in targets for sid in ui_targets.get(tid, {}).get("stack_ids", ())})


def list_masters(ctx, send: bool = True) -> None:
    """Bring this cluster's list in each of its sharing folders up to date
    with its masters (see the module docstring), and the folder's copy of
    each listed master's sidecar up to date with what this cluster says of
    it. `send=False`, while a pass runs: only the masters the run has
    already copied into the folder are listed, and none is copied here, so
    this never writes a file the run's own copy is writing."""
    from file_io.sidecar import sidecar_path_for
    from metadata.shared_masters import lists_dir
    from shared_output import session
    from shared_output.folder import read_json, write_json
    from products.done_record import sign
    from shared_output.mirror import _here, carry

    folders = session.folders()
    if not folders:
        return
    output_dir = Path(ctx.output_dir).resolve()
    ui_mosaics = ctx.ui_mosaics or {}
    ui_targets = ctx.ui_targets or {}
    ui_stacks = ctx.ui_stacks or {}
    stacks = ctx.stacks or {}
    withheld = withheld_stacks(ui_mosaics, ui_targets, ctx.settings.decision_overrides,
                               lambda sid: stacks[sid].get() if sid in stacks else None)
    local = {sid for sid, stack in ui_stacks.items() if not stack.get("foreign")} - withheld
    folders_anyway, stacks_anyway = session.lent_anyway()
    for root, shared in folders.items():
        found = session.recipe(root)
        if found is None:
            continue
        wanted = stacks_carted(session.carted(root), ui_mosaics, ui_targets) & local
        masters = [(sid, pipeline, path.resolve()) for sid, pipeline, path in current_masters(wanted)
                   if pipeline == found[0]]
        listed = []
        for rel in lendable(output_dir, masters, ui_stacks,
                            anyway=wanted if str(root) in folders_anyway else stacks_anyway):
            sign(output_dir / rel, shared.cluster)
            if not (carry(output_dir / rel, output_dir, root) if send else _here(root / rel, output_dir / rel)):
                continue
            ours, theirs = sidecar_path_for(output_dir / rel), sidecar_path_for(root / rel)
            if theirs.read_bytes() != ours.read_bytes():
                theirs.write_bytes(ours.read_bytes())
            listed.append(rel)
        mine = {"masters": listed}
        path = lists_dir(root) / f"{shared.cluster}.json"
        if read_json(path) != mine:
            write_json(path, mine)
            log.info("listed this cluster's masters", folder=str(root), masters=len(listed))
