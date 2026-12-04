import ctypes
import os
import shutil
import sys
from pathlib import Path


def link_or_copy(src: Path, dst: Path) -> None:
    """`dst` reads as `src` without copying when the platform allows: a
    symlink, else a hard link (Windows refuses symlinks outside Developer
    Mode; a hard link needs the same volume), else a copy."""
    src = Path(src).absolute()      # a link made elsewhere must not be relative; the path stays as given
    for link in (os.symlink, os.link):
        try:
            link(src, dst)
            return
        except OSError:
            continue
    shutil.copyfile(src, dst)


def clone_or_copy(src: Path, dst: Path) -> None:
    """`dst` holds `src`'s bytes as a file of its own: an APFS clone where the
    volume offers one, a copy everywhere else. A clone shares its blocks with
    `src` until either is written, so it costs no space, yet it is its own
    inode: stamping its header, superseding it or deleting it never touches
    `src` (a hard link would)."""
    if not _clone(Path(src), Path(dst)):
        shutil.copyfile(src, dst)


def _clone(src: Path, dst: Path) -> bool:
    """`clonefile(2)`, Darwin only; False where the call is missing or the
    volume refuses (not APFS, another volume, a network share)."""
    if sys.platform != "darwin":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    return libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) == 0
