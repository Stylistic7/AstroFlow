"""A file-syncing service that knows nothing of AstroFlow, for app/two_macs.sh.

    two_macs_sync.py FOLDER_A FOLDER_B

Every few seconds the two folders are made alike: a file new or changed on
one side is copied to the other, and a file that was on both sides and is
gone from one is removed from the other, as Dropbox, iCloud Drive or
Syncthing would do it. A file arrives under a temporary name and is renamed
into place. Runs until it is killed. Standard library only.
"""
import os
import shutil
import sys
import time
from pathlib import Path

PART = ".~sync"


def tree(root: Path) -> dict:
    out = {}
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.name.endswith(PART):
                st = p.stat()
                out[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
        except OSError:
            pass   # gone while we looked
    return out


def copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + PART)
    shutil.copy2(src, part)
    os.replace(part, dest)


def once(a: Path, b: Path, both: set) -> set:
    """One round. `both` is what the two sides shared after the last one."""
    in_a, in_b = tree(a), tree(b)
    for rel in sorted(set(in_a) | set(in_b)):
        try:
            if rel in in_a and rel in in_b:
                if in_a[rel] != in_b[rel]:
                    newer_a = in_a[rel][1] >= in_b[rel][1]
                    copy((a if newer_a else b) / rel, (b if newer_a else a) / rel)
            elif rel in both:
                ((a if rel in in_a else b) / rel).unlink(missing_ok=True)
            else:
                copy((a if rel in in_a else b) / rel, (b if rel in in_a else a) / rel)
        except OSError:
            pass   # changed under us: the next round sees it
    return set(tree(a)) & set(tree(b))


if __name__ == "__main__":
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    both: set = set()
    while a.is_dir() and b.is_dir():
        both = once(a, b, both)
        time.sleep(3)
