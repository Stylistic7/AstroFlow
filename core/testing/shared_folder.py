"""A shared folder on one disk, for tests: every machine has its own copy of
the folder, and `Sync` carries each change to the other copies after a
delay, as Dropbox or Syncthing would. Time is a number the test moves.

What it models: late arrival, and deletes that propagate. What it does not:
two machines writing one path.
"""
from __future__ import annotations

from pathlib import Path


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class Sync:
    def __init__(self, clock: Clock, replicas: list[Path], delay: float = 0.0):
        self.clock, self.replicas, self.delay = clock, list(replicas), delay
        self._state: dict[Path, dict[str, bytes]] = {r: {} for r in self.replicas}
        self._queue: list[tuple[float, Path, str, bytes | None]] = []

    @staticmethod
    def _files(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*")
                if p.is_file() and not p.name.startswith(".")}

    def step(self) -> None:
        """Notice what each machine changed and deliver what is due."""
        now = self.clock.now
        for src in self.replicas:
            files, known = self._files(src), self._state[src]
            changed = {rel: data for rel, data in files.items() if known.get(rel) != data}
            removed = [rel for rel in known if rel not in files]
            for dest in self.replicas:
                if dest is src:
                    continue
                for rel, data in changed.items():
                    self._queue.append((now + self.delay, dest, rel, data))
                for rel in removed:
                    self._queue.append((now + self.delay, dest, rel, None))
            self._state[src] = files
        due = [d for d in self._queue if d[0] <= now]
        self._queue = [d for d in self._queue if d not in due]
        for _, dest, rel, data in sorted(due, key=lambda d: d[0]):
            path = dest / rel
            if data is None:
                path.unlink(missing_ok=True)
                self._state[dest].pop(rel, None)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                self._state[dest][rel] = data       # arrived, not a change this machine made
