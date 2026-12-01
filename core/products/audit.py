"""The dust-mote record a light master carries, for the audit: the mote
models its producer was handed (`stacks.calibration_selection.calibrate`:
one per run, the epoch's motes with that run's own shadows), the flat
masters it was handed, and the model each run was calibrated with, or why a
run got none. The publish wrap
(`products.registry.makes_image_wrap`) writes it from the producer's
ARGUMENTS, so the stackers' bodies and their cache keys stay as they are:
the sidecar section lists everything, two header cards give the glance."""
from __future__ import annotations

SECTION = "dust"
MODELS_CARD = "DUSTMDLS"     # mote models the producer carried
RUNS_CARD = "DUSTRUNS"       # runs calibrated with a model / runs in the stack


def dust_audit(args: tuple) -> dict | None:
    """The record for one light stack's producer call: None when `args` hold
    no light stack with its processing config (every other producer). The
    flats are read off the masters among `args` — what the stacker was
    handed, which is also all the wrap can see: the runs' own calibration is
    resolved inside the stackers, after this stack object was made."""
    from stacks.dust_epochs import MoteModel
    stack = next((a for a in args if getattr(a, "image_type", None) == "light" and hasattr(a, "contents")), None)
    config = next((a for a in args if hasattr(a, "get_dust_epochs")), None)
    if stack is None or config is None:
        return None
    models = [a for a in args if isinstance(a, MoteModel)]
    refined = {m.run: m for m in models if m.run}
    table = config.get_dust_epochs()
    flats = _flats(args, config.get_calibration_stacks() or {})
    kinds = {f["kind"] for f in flats}
    runs = {}
    for run_hash, run in stack.contents.items():
        model = table.model_for(run.frames) if table is not None else None
        mine = refined.get(run.content_hash)
        entry = {"content_hash": run.content_hash, "model": None}
        # Only a night-sky flat has a variant with the shadows folded in
        # (`with_scaled_flats`), and never beside a star flat (`carries_motes`);
        # a run on any other flat takes it as is.
        if "sky" in kinds and "star" not in kinds and mine is not None and mine.motes:
            entry["model"] = mine.content_hash
        else:
            entry["why"] = _why(kinds, model)
        runs[str(run_hash)] = entry
    return {"models": [m.summary() for m in models], "flats": flats, "runs": runs,
            "runs_corrected": sum(1 for r in runs.values() if r["model"]), "runs_total": len(runs)}


def _flats(args: tuple, cal_stacks) -> list:
    """The flat masters among the producer's inputs, each with its kind:
    "sky" or "star" from the calibration stack it was built for, else "real"."""
    out = []
    for a in args:
        header = getattr(a, "header", None)
        if not isinstance(header, dict) or "flat" not in str(header.get("IMAGETYP", "")).lower():
            continue
        sid = str(header.get("STBLHASH", ""))
        out.append({"id": sid, "kind": getattr(cal_stacks[sid], "kind", "real") if sid in cal_stacks else "real"})
    return out


def _why(kinds: set, model) -> str:
    if not kinds:
        return "no flat master among the stacking inputs"
    if "star" in kinds:
        return "a star flat already holds the lights' dust"
    if "sky" not in kinds:
        return "a real flat carries its own dust"
    if model is None:
        return "the run has no dust map"
    if not model.motes:
        return "the epoch has no motes"
    return "no model refined for the run among the stack's inputs"


def dust_cards(audit: dict) -> dict:
    return {MODELS_CARD: len(audit["models"]), RUNS_CARD: f"{audit['runs_corrected']}/{audit['runs_total']}"}
