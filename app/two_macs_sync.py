"""A file-syncing service that knows nothing of AstroFlow, for app/two_macs.sh.

    two_macs_sync.py SIDE_A SIDE_B

Every few seconds the two folders are made alike: a file new or changed on
one side is copied to the other, and a file that was on both sides and is
gone from one is removed from the other, as Dropbox, iCloud Drive or
Syncthing would do it. A file arrives under a temporary name and is renamed
into place, with the time its maker gave it. Runs until it is killed or a
side is gone. Standard library only.

A side is a folder here, or `user@host:/folder` on another machine, reached
over ssh (options in TWO_MACS_SSH) with this file as its helper there, run
by TWO_MACS_PYTHON. That is how a VM's sharing folder is kept on the VM's
own disk, as a sync client keeps one: a host folder mounted into a macOS VM
goes on showing a file the host has replaced as it was, or as gone, to a
guest that has read it before.
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PART = ".~sync"
HELPER = "/tmp/two_macs_sync.py"
PYTHON = os.environ.get("TWO_MACS_PYTHON", "/Applications/AstroFlow.app/Contents/Resources/python/bin/python3")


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


def land(part: Path, dest: Path, mtime_ns: int) -> None:
    """`part`, all written, becomes `dest`, dated as its maker dated it."""
    os.utime(part, ns=(mtime_ns, mtime_ns))
    os.replace(part, dest)


class Here:
    """A folder on this machine."""

    def __init__(self, root: str):
        self.root = Path(root)

    def there(self) -> bool:
        return self.root.is_dir()

    def tree(self) -> dict:
        return tree(self.root)

    def fetch(self, rel: str, to: Path) -> None:
        shutil.copyfile(self.root / rel, to)

    def put(self, rel: str, src: Path, mtime_ns: int) -> None:
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + PART)
        shutil.copyfile(src, part)
        land(part, dest, mtime_ns)

    def remove(self, rel: str) -> None:
        (self.root / rel).unlink(missing_ok=True)


class Elsewhere:
    """A folder on another machine: `user@host:/folder`."""

    def __init__(self, side: str):
        self.host, self.root = side.split(":", 1)
        self.ssh = ["ssh", *shlex.split(os.environ.get("TWO_MACS_SSH", "")),
                    "-o", "ControlMaster=auto", "-o", "ControlPersist=60",
                    "-o", "ControlPath=/tmp/two-macs-%C", self.host]
        subprocess.run([*self.ssh, f"cat > {HELPER}"], stdin=open(__file__, "rb"), check=True)

    def _run(self, *args, **kw) -> subprocess.CompletedProcess:
        command = " ".join(shlex.quote(str(a)) for a in (PYTHON, HELPER, "--side", *args))
        return subprocess.run([*self.ssh, command], check=True, **kw)

    def there(self) -> bool:
        for _ in range(6):      # a machine that does not answer for half a minute is gone
            try:
                return self._run("there", self.root, capture_output=True).stdout.strip() == b"yes"
            except subprocess.CalledProcessError:
                time.sleep(5)
        return False

    def tree(self) -> dict:
        return {rel: tuple(stat) for rel, stat in
                json.loads(self._run("tree", self.root, capture_output=True).stdout).items()}

    def fetch(self, rel: str, to: Path) -> None:
        with open(to, "wb") as f:
            self._run("fetch", self.root, rel, stdout=f)

    def put(self, rel: str, src: Path, mtime_ns: int) -> None:
        with open(src, "rb") as f:
            self._run("put", self.root, rel, mtime_ns, stdin=f)

    def remove(self, rel: str) -> None:
        self._run("remove", self.root, rel)


def side(spec: str):
    return Elsewhere(spec) if ":" in spec and not Path(spec).exists() else Here(spec)


def helper(what: str, root: str, rel: str = "", mtime_ns: str = "0") -> None:
    """What `Elsewhere` asks of the machine the folder is on."""
    here = Here(root)
    if what == "there":
        print("yes" if here.there() else "no")
    elif what == "tree":
        print(json.dumps(here.tree()))
    elif what == "fetch":
        with open(here.root / rel, "rb") as f:
            shutil.copyfileobj(f, sys.stdout.buffer)
    elif what == "put":
        dest = here.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + PART)
        with open(part, "wb") as f:
            shutil.copyfileobj(sys.stdin.buffer, f)
        land(part, dest, int(mtime_ns))
    elif what == "remove":
        here.remove(rel)


def copy(src, dest, rel: str, mtime_ns: int, staging: Path) -> None:
    if isinstance(src, Here):
        dest.put(rel, src.root / rel, mtime_ns)
    else:
        staged = staging / "arriving"
        src.fetch(rel, staged)
        dest.put(rel, staged, mtime_ns)


def once(a, b, both: set, staging: Path) -> set:
    """One round. `both` is what the two sides shared after the last one."""
    in_a, in_b = a.tree(), b.tree()
    for rel in sorted(set(in_a) | set(in_b)):
        try:
            if rel in in_a and rel in in_b:
                if in_a[rel] != in_b[rel]:
                    src, dest, stat = (a, b, in_a[rel]) if in_a[rel][1] >= in_b[rel][1] else (b, a, in_b[rel])
                    copy(src, dest, rel, stat[1], staging)
            elif rel in both:
                (a if rel in in_a else b).remove(rel)
            elif rel in in_a:
                copy(a, b, rel, in_a[rel][1], staging)
            else:
                copy(b, a, rel, in_b[rel][1], staging)
        except (OSError, subprocess.CalledProcessError):
            pass   # changed under us: the next round sees it
    return set(a.tree()) & set(b.tree())


if __name__ == "__main__":
    if sys.argv[1] == "--side":
        helper(*sys.argv[2:])
        sys.exit(0)
    a, b = side(sys.argv[1]), side(sys.argv[2])
    both: set = set()
    with tempfile.TemporaryDirectory() as staging:
        while a.there() and b.there():
            try:
                both = once(a, b, both, Path(staging))
            except (OSError, subprocess.CalledProcessError, ValueError):
                pass   # a side did not answer: the next round asks again
            time.sleep(3)
