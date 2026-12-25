"""Where the steps before a master keep what they make.

A master is what a library shares. Everything it is made from stays with
its owner: the raw frames, and what is worked out from them on the way
(the stack of each kind of frame before calibration, a rig's star flats,
night-sky flats and dust maps, the previews made from single subframes).
Those are shown on the owner's pages and are costly to make again, so
they are kept like any product; they are written to a folder of their own
so that an output folder holds only masters and what is made from them,
and can be handed to a sync service whole.

A step says so with `@node(private=True)`. The folder is
`context.private_dir` (the Folders page); a library that never chose one
uses `default()`. A cluster's machines must all reach it at the same path,
like the output folder: `mark` is how a worker tells the head's folder
from a folder of its own that happens to have the same path.
"""
from __future__ import annotations

import uuid
from pathlib import Path

MARK = ".astroflow-private"


def default() -> Path:
    return Path.home() / "Pictures" / "AstroFlow" / "private"


def private_root() -> Path:
    from context import local_context as context
    chosen = context.private_dir
    assert chosen is not None, "context.private_dir is unset: no graph runs before the folders are chosen"
    return Path(chosen)


def mark(folder, make: bool = False) -> str | None:
    """The folder's own name for itself: a random word kept in a file
    inside it. `make` writes one when the folder has none (the head)."""
    at = Path(folder) / MARK
    try:
        return at.read_text().strip() or None
    except OSError:
        if not make:
            return None
    word = uuid.uuid4().hex
    at.write_text(word)
    return word
