"""The dust-mote record a light master carries, for the audit: the mote
models its producer was handed (`stacks.calibration_selection.calibrate`:
one per run, the epoch's motes with that run's own shadows) and the model
each run was calibrated with, or why a run got none. The publish wrap
(`products.registry.makes_image_wrap`) writes it from the producer's
ARGUMENTS, so the stackers' bodies and their cache keys stay as they are:
the sidecar section lists everything, two header cards give the glance."""
from __future__ import annotations

SECTION = "dust"
MODELS_CARD = "DUSTMDLS"     # mote models the producer carried
RUNS_CARD = "DUSTRUNS"       # runs calibrated with a model / runs in the stack


def dust_audit(args: tuple) -> dict | None:
    """The record for one light stack's producer call: None when `args` hold
    no light stack with its processing config (every other producer)."""
    from stacks.dust_epochs import MoteModel
    from stacks.types import StackIdDependency
    stack = next((a for a in args if getattr(a, "image_type", None) == "light" and hasattr(a, "contents")), None)
    config = next((a for a in args if hasattr(a, "get_dust_epochs")), None)
    if stack is None or config is None:
        return None
    models = [a for a in args if isinstance(a, MoteModel)]
    refined = {m.run: m for m in models if m.run}
    table = config.get_dust_epochs()
    cal_stacks = config.get_calibration_stacks() or {}
    runs = {}
    for run_hash, run in stack.contents.items():
        dep = run.dependencies.get("flat")
        flat_id = str(dep.stack_id) if isinstance(dep, StackIdDependency) else None
        if flat_id is not None and flat_id in cal_stacks:
            flat_kind = getattr(cal_stacks[flat_id], "kind", "real")
        else:
            flat_kind = "external" if dep is not None else None
        model = table.model_for(run.frames) if table is not None else None
        mine = refined.get(run.content_hash)
        entry = {"flat": flat_id, "flat_kind": flat_kind, "model": None}
        # Only a night-sky flat has a variant with the shadows folded in
        # (`with_scaled_flats`); a run on any other flat takes it as is.
        if flat_kind == "sky" and mine is not None and mine.motes:
            entry["model"] = mine.content_hash
        else:
            entry["why"] = _why(flat_kind, model)
        runs[str(run_hash)] = entry
    return {"models": [m.summary() for m in models], "runs": runs,
            "runs_corrected": sum(1 for r in runs.values() if r["model"]), "runs_total": len(runs)}


def _why(flat_kind, model) -> str:
    if flat_kind is None:
        return "no flat"
    if flat_kind == "real":
        return "a real flat carries its own dust"
    if flat_kind == "external":
        return "an external master flat carries its own dust"
    if flat_kind == "star":
        return "a star flat already holds the lights' dust"
    if model is None:
        return "the run has no dust map"
    if not model.motes:
        return "the epoch has no motes"
    return "no model refined for the run among the stack's inputs (a star flat in its plan)"


def dust_cards(audit: dict) -> dict:
    return {MODELS_CARD: len(audit["models"]), RUNS_CARD: f"{audit['runs_corrected']}/{audit['runs_total']}"}
