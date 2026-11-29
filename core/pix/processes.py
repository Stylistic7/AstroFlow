"""Every PixInsight process as a function, from PixInsight's own inventory.

    from pix.processes import SCNR, CurvesTransformation

    image = SCNR(image, amount=0.8)                    # runs on the image
    image = ImageIntegration.globally(image, images=[[True, "/a.xisf", "", ""]])

`pixinsight_processes.json` beside this file is what PixInsight reported for
each of its processes (`pixinsight_dump.js`): the parameters and their
defaults, as the JavaScript PixInsight itself writes for a process icon.

A process takes an image and keyword arguments for the parameters it
changes, and returns the image with that step added; nothing runs yet.
Inside a node body the image is a `pix.Image` and the steps gather into
one script, saved by `save_to`. In a pipeline file the image is the master
a node will make, and the steps gather into one PixInsight session that
the framework records as a node when the result is needed
(`dependency_graph.deferred`). Enumerated values are their PixInsight
names, `SCNR.AverageNeutral`; table parameters are lists of rows.

The hand-written tasks in `pix.tasks` (BlurXTerminator, WBPP, the flux
calibration and the rest) keep AstroFlow's curated defaults and extra
behaviour; the process here with the same name is the plain one with
PixInsight's defaults.
"""
from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

from pix.image import Image
from pix.recipe import Step
from pix.tasks.js import Enum, execute_global, execute_on_views

INVENTORY = Path(__file__).with_name("pixinsight_processes.json")
_NUMBER = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")
_ENUM = re.compile(r"^[A-Za-z_]\w*\.[A-Za-z_]\w*$")


@lru_cache(maxsize=1)
def inventory() -> dict:
    """`{process id: record}` from the inventory file."""
    data = json.loads(INVENTORY.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data["processes"]}


def _statements(source: str):
    """The `P.name = value` statements of a toSource() listing, split on the
    semicolons that end them (not those inside strings or arrays)."""
    body = source.split("\n", 1)[1] if source.startswith("var P = new") else source
    depth, quote, start = 0, None, 0
    i = 0
    while i < len(body):
        c = body[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "[{(":
            depth += 1
        elif c in "]})":
            depth -= 1
        elif c == ";" and depth == 0:
            yield body[start:i]
            start = i + 1
        i += 1


def _value(text: str):
    """A JavaScript literal from toSource() as a Python value: numbers,
    booleans, strings, enumerations (kept as `Enum`, rendered unquoted) and
    arrays (lists; a table is a list of rows)."""
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    if _NUMBER.match(text):
        return int(text) if re.fullmatch(r"-?\d+", text) else float(text)
    if text.startswith('"') and text.endswith('"'):
        return json.loads(text)
    if _ENUM.match(text):
        return Enum(text)
    if text.startswith("["):
        cleaned = re.sub(r"//[^\n]*", "", text)                # `[ // enabled, path` comments
        cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)        # trailing commas
        cleaned = re.sub(r"\b0x([0-9A-Fa-f]+)\b", lambda m: str(int(m.group(1), 16)), cleaned)   # masks
        try:
            return json.loads(cleaned)
        except ValueError:
            return Enum(text)                                   # rendered as written
    return Enum(text)


def defaults_of(record: dict) -> dict:
    """The process's parameters with PixInsight's defaults."""
    out = {}
    for stmt in _statements(record.get("source") or ""):
        m = re.match(r"\s*P\.(\w+)\s*=\s*(.*)$", stmt, re.S)
        if m:
            out[m.group(1)] = _value(m.group(2))
    return out


class Process:
    """One PixInsight process as a callable: `process(image, **parameters)`
    adds it to the image's recipe, to run on that image;
    `process.globally(image, **parameters)` adds it to run globally in the
    same session (a process that makes a new image, or works on files)."""

    def __init__(self, record: dict):
        self.name = record["id"]
        self.defaults = defaults_of(record)
        self.parameters = tuple(self.defaults)
        self.can_execute_global = bool(record.get("canExecuteGlobal"))

    def _check(self, parameters: dict) -> dict:
        unknown = set(parameters) - set(self.defaults)
        if unknown:
            hints = {u: difflib.get_close_matches(u, self.parameters, n=1) for u in sorted(unknown)}
            raise TypeError(f"{self.name} has no parameter " + ", ".join(
                f"{u!r}" + (f" (did you mean {h[0]!r}?)" if h else "") for u, h in hints.items()))
        return {**self.defaults, **parameters}

    def __call__(self, image, **parameters):
        parameters = self._check(parameters)
        if not isinstance(image, Image):
            return self._defer(image, parameters, "on")
        js = execute_on_views(self.name, parameters, [image.view_id])
        image.recipe.add_step(Step(javascript=js, name=self.name))
        return Image(view_id=image.view_id, recipe=image.recipe, filter=image.filter)

    def globally(self, image, **parameters):
        parameters = self._check(parameters)
        if not isinstance(image, Image):
            return self._defer(image, parameters, "global")
        js = execute_global(self.name, parameters)
        image.recipe.add_step(Step(javascript=js, name=self.name))
        return image

    def _defer(self, image, parameters: dict, mode: str):
        """On a master in a pipeline file: the step waits for one session
        (`dependency_graph.deferred`). Only the parameters the author
        changed travel; the session applies the defaults of the PixInsight
        it runs."""
        from dependency_graph.deferred import defer
        changed = tuple(sorted((k, v) for k, v in parameters.items() if v != self.defaults.get(k)))
        return defer("pixinsight", image, ("pix.processes", self.name, changed, mode))

    def __repr__(self) -> str:
        return f"<PixInsight process {self.name}: {len(self.parameters)} parameters>"


@lru_cache(maxsize=None)
def get(name: str) -> Process:
    """The process called `name`, or a NameError naming the closest ones."""
    record = inventory().get(name)
    if record is None:
        close = difflib.get_close_matches(name, inventory(), n=3)
        raise NameError(f"PixInsight has no process {name!r}" + (f"; close: {', '.join(close)}" if close else ""))
    return Process(record)


def names() -> list[str]:
    return sorted(inventory())


def __getattr__(name: str) -> Process:
    if name.startswith("_"):
        raise AttributeError(name)
    try:
        return get(name)
    except NameError as e:
        raise AttributeError(str(e)) from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(inventory()))
