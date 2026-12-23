"""A shared folder on one disk, for tests: every machine has its own copy of
the folder, and `Sync` carries each change to the other copies after a
delay, as Dropbox or Syncthing would. Time is a number the test moves.

What it models: late arrival, a large file that lands before it is whole,
a machine that stops, and deletes that propagate. What it does not: two
machines writing one path, which the folder's layout rules out.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from shared_output.claims import Claims
from shared_output.folder import Install, SharedFolder
from shared_output.worker import Product, Subgraph, Worker


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class Sync:
    def __init__(self, clock: Clock, replicas: list[Path], delay: float = 0.0, partial: bool = False):
        """`partial`: a file larger than a record arrives half first and
        whole one `delay` later."""
        self.clock, self.replicas, self.delay, self.partial = clock, list(replicas), delay, partial
        self.offline: set[Path] = set()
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
            if src in self.offline:
                continue
            files, known = self._files(src), self._state[src]
            changed = {rel: data for rel, data in files.items() if known.get(rel) != data}
            removed = [rel for rel in known if rel not in files]
            for dest in self.replicas:
                if dest is src:
                    continue
                for rel, data in changed.items():
                    if self.partial and len(data) > 4096:
                        self._queue.append((now + self.delay, dest, rel, data[: len(data) // 2]))
                        self._queue.append((now + 2 * self.delay, dest, rel, data))
                    else:
                        self._queue.append((now + self.delay, dest, rel, data))
                for rel in removed:
                    self._queue.append((now + self.delay, dest, rel, None))
            self._state[src] = files
        due = [d for d in self._queue if d[0] <= now and d[1] not in self.offline]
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


class FakeRunner:
    """Runs a subgraph in `ticks_per_node` ticks per node and writes each
    terminal as a file holding the machine's name, so a test can tell whose
    copy is in use. `tools` limits what it can run; `fails` names subgraphs
    that fail here."""

    def __init__(self, machine: str, scratch: Path, ticks_per_node: int = 1,
                 tools: set[str] | None = None, fails: set[str] = frozenset()):
        self.machine, self.scratch, self.ticks_per_node = machine, scratch, ticks_per_node
        self.tools, self.fails = tools, fails
        self.ticks: dict[str, int] = {}
        self.started: list[str] = []
        self.stopped: list[str] = []
        self.frozen = False             # a stuck machine: alive, no progress

    def can_run(self, subgraph: Subgraph) -> bool:
        return self.tools is None or subgraph.id.split(":")[0] in self.tools

    def start(self, subgraph: Subgraph, inputs: dict[Product, Path]) -> None:
        assert all(p is not None and p.exists() for p in inputs.values()), inputs
        self.ticks[subgraph.id] = 0
        self.started.append(subgraph.id)

    def poll(self, subgraph: Subgraph):
        if subgraph.id in self.fails:
            raise ValueError("too few calibratable stars")
        if not self.frozen:
            self.ticks[subgraph.id] += 1
        done = min(subgraph.total, self.ticks[subgraph.id] // self.ticks_per_node)
        if done < subgraph.total:
            return done, None
        out = {}
        for op, call_hash in subgraph.outputs:
            path = self.scratch / f"{op}-{call_hash}.fits"
            path.write_bytes(f"{op}/{call_hash} by {self.machine}".encode() * 400)
            out[(op, call_hash)] = path
        return done, out

    def stop(self, subgraph: Subgraph) -> None:
        self.stopped.append(subgraph.id)


class Machine:
    """One collaborator's computer: its copy of the folder, its worker."""

    def __init__(self, name: str, base: Path, clock: Clock, install: Install,
                 settle_s: float, stale_s: float, stuck_s: float, **runner):
        self.name = name
        self.root = base / name / "shared"
        self.root.mkdir(parents=True)
        scratch = base / name / "scratch"
        scratch.mkdir()
        self.folder = SharedFolder(self.root, name, install, clock)
        self.claims = Claims(self.folder, settle_s, stale_s, stuck_s)
        self.runner = FakeRunner(name, scratch, **runner)
        self.worker = Worker(self.folder, self.claims, self.runner)
        self.up = True


def run(clock: Clock, sync: Sync, machines: list[Machine], work: list[Subgraph],
        tick_s: float, until, limit: int = 5000) -> int:
    """Advance time tick by tick until `until()` holds; the ticks it took."""
    for n in range(limit):
        if until():
            return n
        for machine in machines:
            if machine.up:
                machine.worker.tick(work)
        clock.now += tick_s
        sync.step()
    raise AssertionError(f"not reached in {limit} ticks")


def chain_of_work(panels: int, mosaics: int = 1) -> list[Subgraph]:
    """Masters are in the folder already; each panel's layers come from its
    master, each mosaic from every panel's layers, and the colour image from
    the mosaic: the shape of the real graph, in miniature."""
    work = [Subgraph(f"layers:{p}", (("master", f"m{p}"),), (("starless", f"s{p}"), ("stars", f"t{p}")), 3)
            for p in range(panels)]
    for m in range(mosaics):
        layers = tuple(("starless", f"s{p}") for p in range(panels))
        work.append(Subgraph(f"merge:{m}", layers, (("mosaic", f"x{m}"),), 5))
        work.append(Subgraph(f"colour:{m}", (("mosaic", f"x{m}"),), (("final", f"f{m}"),), 2))
    return work
