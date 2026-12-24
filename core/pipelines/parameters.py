"""The parameters a user may change for one cart entry, and which of them a
pipeline offers.

Each tool owns its parameters: BlurXTerminator's are the fields of
`BxtSettings`, each declared with its default, a line of help and its range
(`decisions.settings.parameter`). The node that runs the tool names the
group it reads, `@node(parameters=("bxt",))`. A pipeline says nothing about
parameters: it offers those of every node it reaches, found by tracing it
(`groups_read`), so a pipeline that never denoises never offers the
denoiser's. Pipeline code only ever passes `config` along.

A parameter is named `bxt.sharpen_stars`: its group, then the field. The
values a cart entry changes travel as `{name: value}`.
"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from contextvars import ContextVar

from decisions.settings import ProcessingConfig

# group -> (what the panel calls it, where its fields live: an attribute of
# the config holding a settings class, or the config's own fields)
GROUPS = {
    "pedestal": ("Sky level", ("background_pedestal",)),
    "extraction": ("Background extraction", ("background_extraction",)),
    "bxt": ("BlurXTerminator", "bxt"),
    "sxt": ("StarXTerminator", "sxt"),
    "nxt": ("NoiseXTerminator", "nxt"),
    "placement": ("Placing panels", ("edge_erosion_px",)),
    "tiling": ("Joining panels", "tiling"),
}

_READ: ContextVar["set | None"] = ContextVar("parameter_groups_read", default=None)
_FIXED: ContextVar["set | None"] = ContextVar("parameter_groups_fixed", default=None)


def note(groups: tuple) -> None:
    """A node's key was just computed: remember the groups it reads, if anyone is asking."""
    read = _READ.get()
    if read is not None:
        read.update(groups)


def fix(groups: tuple) -> None:
    """A pipeline just set these groups' parameters itself (the pipeline
    with no background extraction switches it off): a change to them would
    be ignored, so they are not offered."""
    fixed = _FIXED.get()
    if fixed is not None:
        fixed.update(groups)


@contextmanager
def recording():
    read: set = set()
    token = _READ.set(read)
    try:
        yield read
    finally:
        _READ.reset(token)


def groups_read(recipe, entity, config: ProcessingConfig) -> list[str]:
    """The groups `recipe(entity, config)` reaches and leaves to the user,
    in the panel's order. A node inside a scope counts too: the trace
    computes its key to predict the scope's product."""
    from dependency_graph.tracing import trace
    fixed: set = set()
    token = _FIXED.set(fixed)
    try:
        with recording() as read:
            trace(recipe, entity, config)
    finally:
        _FIXED.reset(token)
    unknown = (read | fixed) - set(GROUPS)
    assert not unknown, f"parameter groups that do not exist: {sorted(unknown)}"
    return [g for g in GROUPS if g in read - fixed]


def _fields(group: str) -> list[tuple[str, dataclasses.Field]]:
    """`(parameter name, its field)` for every parameter of `group`."""
    _, where = GROUPS[group]
    if isinstance(where, str):
        cls = type(getattr(ProcessingConfig(), where))
        return [(f"{where}.{f.name}", f) for f in dataclasses.fields(cls)]
    own = {f.name: f for f in dataclasses.fields(ProcessingConfig)}
    return [(name, own[name]) for name in where]


def defaults(groups=None) -> dict:
    """`{parameter name: default}` for `groups` (all of them when None)."""
    return {name: f.default for g in (GROUPS if groups is None else groups) for name, f in _fields(g)}


def describe(groups) -> list[dict]:
    """What the parameter panel shows: each group with its parameters'
    defaults, help and ranges."""
    return [{"group": g, "title": GROUPS[g][0],
             "parameters": [{"name": name, "default": f.default, **f.metadata} for name, f in _fields(g)]}
            for g in groups]


def changes(overrides: dict) -> dict:
    """`overrides` checked and reduced to what really differs from the
    defaults, each value in its parameter's own type and within its range.
    Raises `ValueError` naming the first thing wrong."""
    known = {name: f for g in GROUPS for name, f in _fields(g)}
    out = {}
    for name, value in sorted(overrides.items()):
        if name not in known:
            raise ValueError(f"{name!r} is not a processing parameter")
        f = known[name]
        default = f.default
        if isinstance(default, (bool, str)):
            ok = type(value) is type(default)
        elif isinstance(default, int):
            ok = type(value) is int
        else:
            ok = type(value) in (int, float)
            value = float(value) if ok else value
        if not ok:
            raise ValueError(f"{name} takes a {type(default).__name__}, not {value!r}")
        low, high, choices = f.metadata["low"], f.metadata["high"], f.metadata["choices"]
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{name} must be between {low} and {high if high is not None else 'any value above'}, not {value!r}")
        if choices is not None and value not in choices:
            raise ValueError(f"{name} is one of {', '.join(choices)}, not {value!r}")
        if value != default:
            out[name] = value
    return out


def with_parameters(config: ProcessingConfig, overrides: dict) -> ProcessingConfig:
    """`config` with a cart entry's changes applied; `config` itself when there are none."""
    if not overrides:
        return config
    top = {name: value for name, value in overrides.items() if "." not in name}
    for attribute in {name.split(".", 1)[0] for name in overrides if "." in name}:
        inner = {name.split(".", 1)[1]: value for name, value in overrides.items()
                 if name.startswith(f"{attribute}.")}
        top[attribute] = dataclasses.replace(getattr(config, attribute), **inner)
    return dataclasses.replace(config, **top)
