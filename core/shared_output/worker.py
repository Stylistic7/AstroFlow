"""One machine's turn at the shared work: take a subgraph, run it, publish
its terminals. Called every so often; all it knows of the other machines is
what the folder shows.

The subgraph is the unit. Its interior runs wherever `Runner` runs it (the
local Ray cluster) and never enters the folder; only the terminal products
do. A machine takes a subgraph only if every input product is in the folder
and whole, so work a machine cannot do is work it never claims.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from shared_output.claims import Claims, rank
from shared_output.folder import ReadOnly, SharedFolder

Product = tuple[str, str]   # (op, call hash)


@dataclass(frozen=True)
class Subgraph:
    id: str
    inputs: tuple[Product, ...]
    outputs: tuple[Product, ...]
    total: int                      # nodes inside, for progress


class Runner(Protocol):
    def can_run(self, subgraph: Subgraph) -> bool:
        """Whether this machine has the tools the interior needs."""

    def start(self, subgraph: Subgraph, inputs: dict[Product, Path]) -> None: ...

    def poll(self, subgraph: Subgraph) -> tuple[int, dict[Product, Path] | None]:
        """(nodes done, the terminal files once finished). Raises if the subgraph failed."""

    def stop(self, subgraph: Subgraph) -> None: ...


class Worker:
    def __init__(self, folder: SharedFolder, claims: Claims, runner: Runner):
        self.folder, self.claims, self.runner = folder, claims, runner
        self.current: Subgraph | None = None
        self.claimed_at = 0.0
        self.running = False

    def tick(self, work: list[Subgraph]) -> None:
        try:
            self.claims.here()
        except ReadOnly:
            self._drop()        # the folder moved on (or was never joined): write nothing
            return
        if self.current is not None:
            self._continue()
        if self.current is None:
            self._take(work)

    def _made(self, subgraph: Subgraph) -> bool:
        return all(self.folder.find(*p) for p in subgraph.outputs)

    def _drop(self) -> None:
        if self.current is not None and self.running:
            self.runner.stop(self.current)
        self.current, self.running = None, False

    def _continue(self) -> None:
        subgraph = self.current
        if (self._made(subgraph) or self.claims.holder(subgraph.id) != self.folder.machine
                or (not self.running and self.claims.failure(subgraph.id))):
            # Someone published it, outranks this claim, or already saw it fail: step aside.
            self._drop()
            self.claims.release(subgraph.id)
            return
        if not self.running:
            if self.folder.clock() - self.claimed_at < self.claims.settle_s:
                self.claims.progress(subgraph.id, 0)    # waiting, and seen to be alive
                return
            self.runner.start(subgraph, {p: self.folder.find(*p) for p in subgraph.inputs})
            self.running = True
        try:
            done, finished = self.runner.poll(subgraph)
        except Exception as e:
            self.claims.fail(subgraph.id, f"{type(e).__name__}: {e}")
            self.current, self.running = None, False
            self.claims.release(subgraph.id)
            return
        self.claims.progress(subgraph.id, done)
        if finished is not None:
            for product, path in finished.items():
                self.folder.publish(*product, path)
            self.current, self.running = None, False
            self.claims.release(subgraph.id)

    def _take(self, work: list[Subgraph]) -> None:
        """Claim the subgraph this machine is best placed for: ready, not
        made, not failed, not held, and first among those where it ranks
        highest of the machines that are up."""
        alive = self.claims.alive()

        def place(subgraph: Subgraph) -> int:
            return sorted(alive, key=lambda m: rank(subgraph.id, m)).index(self.folder.machine)

        ready = [s for s in work
                 if self.runner.can_run(s) and not self._made(s)
                 and all(self.folder.find(*p) for p in s.inputs)
                 and self.claims.failure(s.id) is None
                 and self.claims.holder(s.id) is None]
        if not ready:
            return
        self.current = min(ready, key=lambda s: (place(s), s.id))
        self.claims.claim(self.current.id, self.current.total)
        self.claimed_at, self.running = self.folder.clock(), False
