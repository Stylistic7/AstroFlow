"""Where the images inside a subgraph are written.

A subgraph ends in one image, its terminal. The nodes before it are
working values: nothing outside the subgraph can read them, and once the
terminal is on disk the subgraph is skipped whole, so they are never read
again. The graph executor has them write to the scratch folder instead of
the output folder (`GraphRuntime.writes_to_scratch`), and deletes them as
their subgraph concludes.

The one promise scratch makes: it can be emptied at the start of any run
and nothing goes wrong. A cached result whose file is gone is a miss, so a
subgraph that still needs its interior makes it again; one whose terminal
is in the output folder never asks.

The scratch folder is the user's choice (`context.scratch_dir`, the Folders
page), apart from the raw data and output folders, and seen at the same
path by every machine of a cluster. AstroFlow keeps to one folder of its
own inside it (`NAME`), so emptying scratch never touches anything else
the user keeps there.
"""
from __future__ import annotations

import shutil
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

NAME = "astroflow-subgraphs"

_WRITING: ContextVar[bool] = ContextVar("writing_to_scratch", default=False)


def scratch_root() -> Path:
    from context import local_context as context
    chosen = context.scratch_dir
    assert chosen is not None, "context.scratch_dir is unset: no graph runs before the folders are chosen"
    return Path(chosen) / NAME


def in_scratch(path) -> bool:
    """Whether `path` (a file a node wrote) lies in a scratch folder."""
    return NAME in Path(path).parts


def root_for(output_dir) -> Path:
    """The folder this call's image belongs under: scratch while the
    executor runs an interior node, the output folder otherwise (a trace,
    a probe, a terminal)."""
    return scratch_root() if _WRITING.get() else Path(output_dir)


@contextmanager
def writing(to_scratch: bool):
    token = _WRITING.set(to_scratch)
    try:
        yield
    finally:
        _WRITING.reset(token)


def writing_to_scratch() -> bool:
    return _WRITING.get()


def wipe() -> None:
    """Empty scratch. Safe whenever no graph is running."""
    shutil.rmtree(scratch_root(), ignore_errors=True)
