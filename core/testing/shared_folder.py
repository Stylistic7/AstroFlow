"""A shared folder on one disk, for tests: every machine has its own copy of
the folder, and `Sync` carries each change to the other copies the way a
sync tool or a network drive would. Time is a number the test moves
(`Clock`), or the real time for installs that are processes of their own
(`Sync.run`).

What goes wrong in such a folder, each a thing `Sync` can be told to do:

* LATE. Every change takes `delay` to reach the other copies.
* SMALL FILES FIRST. With a `rate` (bytes a second) a file takes its size
  to carry, and each machine receives one file after another, the smallest
  first: a product's sidecar is there long before its image.
* HALF A FILE. With `shows="growing"` a file on its way shows under its own
  name from the start and grows (a network drive, a copy made in place);
  with `"sized"` it shows at its full size, and the bytes still to come are
  zeros (a copy that sets the size first). `"whole"`, the default, shows it
  only when all of it is there (Dropbox, Syncthing).
* TWO VERSIONS OF ONE FILE. When two machines changed a file before either
  saw the other's change, the later change keeps the name and the earlier
  is kept beside it under the name the tool gives such a copy (`named`:
  `dropbox`, `syncthing`, `icloud`).
* A DELETED FILE THAT COMES BACK. A file one machine deleted while another
  changed it stays, as changed.
* A MACHINE THAT WAS AWAY. Between `away` and `back` nothing leaves the
  machine and nothing reaches it; then all of it does, at once.
* THE TOOL'S OWN FILES in every folder (`litter`).
* TIMES OF CHANGE. A file arrives with the time its maker's clock gave it
  (`keeps_mtime`, as most tools do), or with the time it arrived.

An old version that comes back (restored from the tool's history, or by a
machine restored from a backup) needs nothing here: the test writes the old
bytes into one copy, and they are carried like any change.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import xxhash


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _split(rel: str) -> tuple[str, str]:
    """`("folder/name", ".ext")`: sync tools put what they add before the extension."""
    path = Path(rel)
    return str(path.with_suffix("")), path.suffix


def dropbox(rel: str, who: str, when: float) -> str:
    stem, ext = _split(rel)
    return f"{stem} ({who}'s conflicted copy {time.strftime('%Y-%m-%d', time.gmtime(when))}){ext}"


def syncthing(rel: str, who: str, when: float) -> str:
    stem, ext = _split(rel)
    device = xxhash.xxh64(who).hexdigest()[:7].upper()
    return f"{stem}.sync-conflict-{time.strftime('%Y%m%d-%H%M%S', time.gmtime(when))}-{device}{ext}"


def icloud(rel: str, who: str, when: float) -> str:
    stem, ext = _split(rel)
    return f"{stem} 2{ext}"


#: What a sync tool, a file browser or an operating system leaves in a folder.
LITTER = (".DS_Store", "desktop.ini", "Thumbs.db", "Icon\r", ".dropbox", ".stfolder/.keep",
          ".syncthing.manifest.json.tmp", "~$manifest.json", ".manifest.json.icloud")


def litter(root: Path) -> None:
    """Put the tools' own files into every folder under `root`, and under
    `.stversions` an old copy of every file, as Syncthing keeps them."""
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file()]
    for folder in {root, *(p.parent for p in files)}:
        for name in LITTER:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"\x00not ours\x00")
    for path in files:
        stem, ext = _split(str(path.relative_to(root)))
        old = root / ".stversions" / f"{stem}~20261230-101500{ext}"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_bytes(path.read_bytes())


def _digest(data: bytes) -> str:
    return xxhash.xxh64(data).hexdigest()


@dataclass
class _Carried:
    """One change on its way to one machine."""
    start: float                # when its first byte leaves
    due: float                  # when its last byte has arrived
    seq: int
    dest: Path
    rel: str
    data: bytes | None          # None: the file was deleted
    base: str | None            # what the file held where it was changed, before the change
    changed: float              # when it was changed
    by: Path                    # the machine that changed it
    mtime_ns: int = 0


class Sync:
    def __init__(self, clock: Clock, replicas: list[Path], delay: float = 0.0, *, rate: float | None = None,
                 shows: str = "whole", named=dropbox, keeps_mtime: bool = True):
        assert shows in ("whole", "growing", "sized"), shows
        self.clock, self.replicas, self.delay = clock, [Path(r) for r in replicas], delay
        self.rate, self.shows, self.named, self.keeps_mtime = rate, shows, named, keeps_mtime
        self.conflicts: list[str] = []                      # every second copy made, as its path in the folder
        self._known: dict[Path, dict[str, str]] = {r: {} for r in self.replicas}          # rel -> digest
        self._stat: dict[Path, dict[str, tuple]] = {r: {} for r in self.replicas}         # rel -> (size, mtime_ns)
        self._version: dict[Path, dict[str, tuple]] = {r: {} for r in self.replicas}      # rel -> (changed, by)
        self._showing: dict[Path, set[str]] = {r: set() for r in self.replicas}           # files this tool shows a part of
        self._queue: list[_Carried] = []
        self._free: dict[Path, float] = {}                  # when each machine's line is free again
        self._away: set[Path] = set()
        self._seq = 0

    # ── what a test does to the folder ────────────────────────────────────

    def away(self, replica: Path) -> None:
        """The machine is asleep, or off the network: nothing leaves it and nothing reaches it."""
        self._away.add(Path(replica))

    def back(self, replica: Path) -> None:
        self._away.discard(Path(replica))

    def run(self, until, every: float = 0.5) -> None:
        """Carry changes in real time until the event `until` is set."""
        while not until.is_set():
            self.clock.now = time.time()
            self.step()
            time.sleep(every)

    # ── the tool ──────────────────────────────────────────────────────────

    @staticmethod
    def _files(root: Path) -> dict[str, Path]:
        """The files a sync tool carries: not its own, and not a hidden one."""
        return {str(p.relative_to(root)): p for p in root.rglob("*")
                if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)}

    def _put(self, dest: Path, rel: str, data: bytes, mtime_ns: int = 0, whole: bool = True) -> None:
        """Put `data` at `rel` on `dest` as something that arrived there, not a change it made."""
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.sync")
        tmp.write_bytes(data)
        if mtime_ns and self.keeps_mtime:
            os.utime(tmp, ns=(mtime_ns, mtime_ns))
        os.replace(tmp, path)
        stat = path.stat()
        self._known[dest][rel], self._stat[dest][rel] = _digest(data), (stat.st_size, stat.st_mtime_ns)
        (self._showing[dest].discard if whole else self._showing[dest].add)(rel)

    def _notice(self, now: float) -> None:
        """What each machine changed since the last look, queued for the others."""
        for src in self.replicas:
            if src in self._away:
                continue
            known, stats, changes = self._known[src], self._stat[src], []
            try:
                files = self._files(src)
            except OSError:
                continue                    # a folder went while it was read: the next look
            for rel, path in files.items():
                try:
                    stat = path.stat()
                    if stats.get(rel) == (stat.st_size, stat.st_mtime_ns):
                        continue
                    data = path.read_bytes()
                except OSError:
                    continue                # gone again, or being written: the next look
                stats[rel] = (stat.st_size, stat.st_mtime_ns)
                if known.get(rel) != _digest(data):
                    changes.append((rel, data, known.get(rel), stat.st_mtime_ns))
                    known[rel] = _digest(data)
            for rel in [rel for rel in known if rel not in files]:
                changes.append((rel, None, known.pop(rel), 0))
                stats.pop(rel, None)
            for rel, data, base, mtime_ns in sorted(changes, key=lambda c: len(c[1] or b"")):
                self._version[src][rel] = (now, src)
                self._showing[src].discard(rel)
                for dest in self.replicas:
                    if dest is src:
                        continue
                    start = max(now + self.delay, self._free.get(dest, 0.0)) if self.rate else now + self.delay
                    due = start + (len(data or b"") / self.rate if self.rate else 0.0)
                    if self.rate:
                        self._free[dest] = due
                    self._seq += 1
                    self._queue.append(_Carried(start, due, self._seq, dest, rel, data, base, now, src, mtime_ns))

    def _arrive(self, c: _Carried) -> None:
        path = c.dest / c.rel
        try:
            here = _digest(path.read_bytes())
        except OSError:
            here = None
        if c.data is None:
            if here is not None and here == c.base:
                path.unlink(missing_ok=True)
                self._known[c.dest].pop(c.rel, None)
                self._stat[c.dest].pop(c.rel, None)
            return                          # changed here meanwhile: the file stays, and comes back there
        if here in (None, c.base, _digest(c.data)) or c.rel in self._showing[c.dest]:
            self._put(c.dest, c.rel, c.data, c.mtime_ns)
            self._version[c.dest][c.rel] = (c.changed, c.by)
            return
        # Two versions. The later change keeps the name, on every machine alike.
        mine = self._version[c.dest].get(c.rel, (float("-inf"), c.dest))
        order = lambda version: (version[0], self.replicas.index(version[1]))
        if order((c.changed, c.by)) > order(mine):
            beside, loser = path.read_bytes(), mine
            self._put(c.dest, c.rel, c.data, c.mtime_ns)
            self._version[c.dest][c.rel] = (c.changed, c.by)
        else:
            beside, loser = c.data, (c.changed, c.by)
        copy = self.named(c.rel, loser[1].name, loser[0])
        self._put(c.dest, copy, beside)
        if copy not in self.conflicts:
            self.conflicts.append(copy)

    def step(self) -> None:
        """Notice what each machine changed and deliver what is due."""
        now = self.clock.now
        self._notice(now)
        waiting = []
        for c in sorted(self._queue, key=lambda c: (c.due, c.seq)):
            if c.dest not in self._away and c.due <= now:
                try:
                    self._arrive(c)
                    continue
                except OSError:
                    pass                    # its folder went as it was written: tried again at the next look
            waiting.append(c)
            if c.dest not in self._away and c.data is not None and self.shows != "whole" and c.start <= now:
                # The part that has arrived, under the file's own name; not
                # over a version the machine made there itself meanwhile.
                if c.rel in self._showing[c.dest] or self._known[c.dest].get(c.rel) == c.base:
                    there = int(len(c.data) * (now - c.start) / (c.due - c.start))
                    part = c.data[:there] + (bytes(len(c.data) - there) if self.shows == "sized" else b"")
                    self._put(c.dest, c.rel, part, whole=False)
        self._queue = waiting
