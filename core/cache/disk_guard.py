"""The output volume's free-space floor: processing pauses below it.

A full output volume does not stop the graph, it wrecks the pass: every writer
fails on its own terms (tiffsave, Siril, a region's FITS), thousands of nodes
fail within the hour, partial files litter the tree, and the pass cannot
conclude — the one moment that would have reclaimed anything (2026-12-03:
2,974 nodes failed with 43 MB free). The guard holds a floor instead. Below
`FLOOR_GB` free, the run loop admits no new node; the ones in flight finish;
the readiness drawer says why; admission resumes when space returns. A floor
of 0 turns the guard off.
"""
from __future__ import annotations

import os
import shutil
import time

FLOOR_GB = float(os.environ.get("ASTROFLOW_FREE_FLOOR_GB", "100"))
POLL_S = 10.0           # how often a paused loop looks again; also the measurement's cache


def free_gb(path) -> float | None:
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return None


class Guard:
    """Answers `paused()` for one volume, measuring at most every `POLL_S`
    seconds and printing each change of state once."""

    def __init__(self, path, floor_gb: float = FLOOR_GB):
        self.path, self.floor_gb = path, floor_gb
        self._paused = False
        self._measured_at = 0.0

    def paused(self) -> bool:
        now = time.monotonic()
        if now - self._measured_at >= POLL_S:
            self._measured_at = now
            free = free_gb(self.path)
            below = self.floor_gb > 0 and free is not None and free < self.floor_gb
            if below != self._paused:
                self._paused = below
                state = "paused" if below else "resumed"
                print(f"### disk guard: dispatch {state}, {free:.1f} GB free on {self.path} (floor {self.floor_gb:.0f} GB)")
        return self._paused


def readiness(free: float | None, floor_gb: float = FLOOR_GB) -> tuple[str, str] | None:
    """The drawer's sentence for the output volume: `(level, sentence)`, None
    when there is nothing to say."""
    if free is None or floor_gb <= 0:
        return None
    if free < floor_gb:
        return ("blocker", f"{free:.0f} GB free, below the {floor_gb:.0f} GB floor: processing is paused until space is freed")
    if free < 2 * floor_gb:
        return ("warning", f"{free:.0f} GB free: processing pauses below {floor_gb:.0f} GB")
    return None
