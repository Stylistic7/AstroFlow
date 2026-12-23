"""A preset is a pipeline with some of its processing parameters changed:
"Siril + GraXpert + OSS Mosaic" with gentler noise reduction, say.

A preset is offered as a pipeline of its own, named after the pipeline it
changes: `Siril + GraXpert + OSS Mosaic [gentle NXT 3fa2c1]`. Carting an
object under it is an ordinary cart entry, so the two versions build side by
side, each with its own page, products and finishes: an A/B test. Each node
takes only the parameters it uses into its key, so the two share everything
up to the first node the change reaches.

The name ends in a digest of the changed parameters, so a name means one set
of values for good: a preset is made and deleted, never edited, and nothing
keyed by the pipeline's name can serve another preset's products. A pipeline
carted under its plain name runs with the defaults, exactly as before presets
existed.

Parameters are the fields of `ProcessingConfig` that say HOW to process:
`background_pedestal`, `bxt.sharpen_stars`, `nxt.iterations`, ... What to
process (the calibration library, the user's decisions about frames) is not
a parameter and no preset changes it.
"""
from __future__ import annotations

import dataclasses
import json

import xxhash

from decisions.settings import ProcessingConfig

_TOP_LEVEL = ("background_pedestal", "background_extraction", "edge_erosion_px")
_GROUPS = ("bxt", "sxt", "nxt", "tiling")


def parameters() -> dict:
    """Every parameter a preset may change, with its default: `{"bxt.overlap": 0.2, ...}`."""
    defaults = ProcessingConfig()
    out = {name: getattr(defaults, name) for name in _TOP_LEVEL}
    for group in _GROUPS:
        for f in dataclasses.fields(getattr(defaults, group)):
            out[f"{group}.{f.name}"] = getattr(getattr(defaults, group), f.name)
    return out


def changes(overrides: dict) -> dict:
    """`overrides` checked and reduced to what really differs from the
    defaults, each value in its parameter's own type. Raises `ValueError`
    naming the first thing wrong."""
    defaults, out = parameters(), {}
    for name, value in sorted(overrides.items()):
        if name not in defaults:
            raise ValueError(f"{name!r} is not a processing parameter")
        default = defaults[name]
        if isinstance(default, bool) or isinstance(default, str):
            ok = type(value) is type(default)
        elif isinstance(default, int):
            ok = type(value) is int
        else:
            ok = type(value) in (int, float)
            value = float(value) if ok else value
        if not ok:
            raise ValueError(f"{name} takes a {type(default).__name__}, not {value!r}")
        if value != default:
            out[name] = value
    return out


def with_parameters(config: ProcessingConfig, overrides: dict) -> ProcessingConfig:
    """`config` with a preset's changes applied; `config` itself when there are none."""
    if not overrides:
        return config
    top = {name: value for name, value in overrides.items() if "." not in name}
    for group in _GROUPS:
        inner = {name.split(".", 1)[1]: value for name, value in overrides.items()
                 if name.startswith(f"{group}.")}
        if inner:
            top[group] = dataclasses.replace(getattr(config, group), **inner)
    return dataclasses.replace(config, **top)


def name_of(pipeline: str, label: str, overrides: dict) -> str:
    """The pipeline name a preset is offered under."""
    digest = xxhash.xxh64(json.dumps(overrides, sort_keys=True)).hexdigest()[:6]
    return f"{pipeline} [{label} {digest}]"


def stored() -> dict:
    """`{preset's pipeline name: {"pipeline", "label", "parameters"}}`, read
    from wherever this process reads the durable store: a Ray task on any
    machine through the context, the web server straight from the disk."""
    import ray
    from context import context, local_context
    return (context if ray.is_initialized() else local_context).get("pipeline_presets") or {}


def create(pipeline: str, label: str, overrides: dict, known_pipelines: set) -> tuple[str, dict]:
    """The stored-presets entry for a new preset: its name and record."""
    if pipeline not in known_pipelines:
        raise ValueError(f"no pipeline named {pipeline!r}")
    label = " ".join(label.split())
    if not label or any(c in label for c in "[]/"):
        raise ValueError("a preset needs a label without [ ] or /")
    changed = changes(overrides)
    if not changed:
        raise ValueError(f"nothing differs from {pipeline}")
    return name_of(pipeline, label, changed), {"pipeline": pipeline, "label": label, "parameters": changed}
