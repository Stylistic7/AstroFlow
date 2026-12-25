"""Where the images inside a subgraph are written.

A subgraph ends in one image, its terminal. The nodes before it are
working values: nothing outside the subgraph can read them, and once the
terminal is on disk the subgraph is skipped whole, so they are never read
again. The graph executor has them write to the scratch folder instead of
the output folder (`GraphRuntime.writes_to_scratch`).

The one promise scratch makes: any of it can be deleted at any time and
nothing goes wrong. A cached result whose file is gone is a miss, so a
subgraph that still needs its interior makes it again; one whose terminals
are in the output folder never asks. So nothing tracks what is still
wanted: each run starts by deleting what no run has used for a while
(`trim`), and emptying the folder by hand is always fine too. What is kept
in between is what lets a subgraph that runs again, because one of its
inputs or settings changed, pick up the parts that did not.

The scratch folder is the user's choice (`context.scratch_dir`, the Folders
page), apart from the raw data and output folders, and seen at the same
path by every machine of a cluster. AstroFlow keeps to one folder of its
own inside it (`NAME`), so emptying scratch never touches anything else
the user keeps there.
"""
from __future__ import annotations

import os
import shutil
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

NAME = "astroflow-subgraphs"

# How long a working image is kept after its last use.
KEEP_UNUSED_S = 7 * 24 * 3600.0

_WRITING: ContextVar[bool] = ContextVar("writing_to_scratch", default=False)


def scratch_root() -> Path:
    from context import local_context as context
    chosen = context.scratch_dir
    assert chosen is not None, "context.scratch_dir is unset: no graph runs before the folders are chosen"
    return Path(chosen) / NAME


def in_scratch(path) -> bool:
    """Whether `path` (a file a node wrote) lies in a scratch folder."""
    return NAME in Path(path).parts


def root_for(output_dir, private: bool = False) -> Path:
    """The folder this call's image belongs under: scratch while the
    executor runs an interior node; otherwise (a trace, a probe, a
    terminal) the private folder for a step before the master
    (`file_io.private`), the output folder for everything else."""
    if _WRITING.get():
        return scratch_root()
    if private:
        from file_io.private import private_root
        return private_root()
    return Path(output_dir)


@contextmanager
def writing(to_scratch: bool):
    token = _WRITING.set(to_scratch)
    try:
        yield
    finally:
        _WRITING.reset(token)


def writing_to_scratch() -> bool:
    return _WRITING.get()


def used(path) -> None:
    """Note that a run used the working image at `path` just now."""
    try:
        os.utime(path)
    except OSError:
        pass


def trim(keep_unused_s: float = KEEP_UNUSED_S, now: float | None = None) -> int:
    """Delete the working images no run has used for `keep_unused_s`, each
    with the files that go with it (its sidecar, its previews: the files
    whose names start with its stem). Returns the number of files deleted."""
    now = time.time() if now is None else now
    deleted = 0
    for folder, _, names in os.walk(scratch_root()):
        last_use: dict[str, float] = {}
        for name in names:
            stem = name.split(".")[0].removesuffix("_tiles")
            try:
                last_use[stem] = max(last_use.get(stem, 0.0), os.stat(os.path.join(folder, name)).st_mtime)
            except OSError:
                pass
        for name in names:
            if now - last_use.get(name.split(".")[0].removesuffix("_tiles"), now) > keep_unused_s:
                try:
                    os.unlink(os.path.join(folder, name))
                    deleted += 1
                except OSError:
                    pass
    return deleted


def wipe() -> None:
    """Empty scratch. Safe whenever no graph is running."""
    shutil.rmtree(scratch_root(), ignore_errors=True)
