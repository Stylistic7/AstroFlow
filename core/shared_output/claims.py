"""Who runs which subgraph, agreed through files alone.

A synced folder cannot give mutual exclusion, so nothing here depends on it:
products are named by hash and the first one published is the one used, so
two clusters running the same subgraph waste time and corrupt nothing. Claims
only keep that waste small.

* A CLAIM is one small file per cluster per subgraph: a generation, a beat
  that the cluster keeps counting up, and how far the work has got.
* WHO HOLDS a subgraph is computed, the same way by everyone, from the live
  claims: the highest generation, and among equals the cluster rendezvous
  hashing ranks first for that subgraph. A cluster claims, waits out the
  folder's delay, looks again, and starts only if it is the holder.
* ALIVE is judged by the observer's own clock. A cluster never compares
  another cluster's time with its own: it notes when it last SAW a claim's
  beat or progress change. A beat that stops is a dead cluster; a beat that
  goes on while progress stands still is a stuck one. Either way the claim
  stops counting.
* STEALING is claiming with a generation above every claim seen. The old
  holder, if it comes back, sees it is no longer the holder and stops.
* A FAILURE is published too, or every cluster would take the subgraph in
  turn and fail the same way. It is void under the next manifest.
"""
from __future__ import annotations

from dataclasses import dataclass

import xxhash

from shared_output.folder import SharedFolder, read_json, write_json


def rank(subgraph: str, cluster: str) -> int:
    """Rendezvous hashing: for each subgraph every cluster gets a place in a
    queue that all clusters compute alike, with no clock and no messages."""
    return xxhash.xxh64(f"{subgraph}|{cluster}").intdigest()


@dataclass
class _Seen:
    """What this cluster last saw of one claim, and when by its own clock."""
    generation: int
    beat: int
    done: int
    beat_changed: float
    done_changed: float


class Claims:
    def __init__(self, folder: SharedFolder, settle_s: float, stale_s: float, stuck_s: float):
        """`settle_s`: how long to wait after claiming before believing no one
        else did (longer than the folder's sync delay). `stale_s`: a claim
        whose beat has not moved for this long is dead. `stuck_s`: one whose
        progress has not moved for this long is stuck."""
        self.folder = folder
        self.settle_s, self.stale_s, self.stuck_s = settle_s, stale_s, stuck_s
        self._seen: dict[tuple[str, str], _Seen] = {}
        self._presence: dict[str, tuple[int, float]] = {}
        self._beat = 0

    # ── presence ──────────────────────────────────────────────────────────

    def here(self) -> None:
        """Say this cluster is running, so the others count it when they
        work out who should take what."""
        self.folder._writable()
        self._beat += 1
        write_json(self.folder.root / "clusters" / f"{self.folder.cluster}.json",
                   {"beat": self._beat, "email": self.folder.install.email})

    def alive(self) -> list[str]:
        """The clusters whose presence was seen to change lately, this one included."""
        now = self.folder.clock()
        for path in (self.folder.root / "clusters").glob("*.json"):
            record = read_json(path)
            if record and self._presence.get(path.stem, (None,))[0] != record["beat"]:
                self._presence[path.stem] = (record["beat"], now)
        return sorted({self.folder.cluster} |
                      {m for m, (_, at) in self._presence.items() if now - at < self.stale_s})

    # ── claims ────────────────────────────────────────────────────────────

    def _dir(self, subgraph: str):
        return self.folder.root / "claims" / subgraph

    def _records(self, subgraph: str) -> list[dict]:
        """Every claim on the subgraph made under the current manifest."""
        manifest = self.folder.manifest()
        digest = manifest.digest() if manifest else None
        now = self.folder.clock()
        records = []
        for path in sorted(self._dir(subgraph).glob("*.json")):
            record = read_json(path)
            if not record or record["manifest"] != digest:
                continue
            key, seen = (subgraph, record["cluster"]), self._seen.get((subgraph, record["cluster"]))
            if seen is None or seen.generation != record["generation"]:
                self._seen[key] = _Seen(record["generation"], record["beat"], record["done"], now, now)
            else:
                if seen.beat != record["beat"]:
                    seen.beat, seen.beat_changed = record["beat"], now
                if seen.done != record["done"]:
                    seen.done, seen.done_changed = record["done"], now
            records.append(record)
        gone = {m for (g, m) in self._seen if g == subgraph} - {r["cluster"] for r in records}
        for cluster in gone:        # a released claim; the next one from that cluster starts afresh
            del self._seen[(subgraph, cluster)]
        return records

    def _live(self, subgraph: str, record: dict) -> bool:
        if record["cluster"] == self.folder.cluster:
            return True
        seen, now = self._seen[(subgraph, record["cluster"])], self.folder.clock()
        return now - seen.beat_changed < self.stale_s and now - seen.done_changed < self.stuck_s

    def holder(self, subgraph: str) -> str | None:
        """The cluster whose claim counts, by the rule every cluster applies."""
        live = [r for r in self._records(subgraph) if self._live(subgraph, r)]
        if not live:
            return None
        top = max(r["generation"] for r in live)
        return min((r["cluster"] for r in live if r["generation"] == top), key=lambda m: rank(subgraph, m))

    def claim(self, subgraph: str, total: int) -> None:
        """Claim a subgraph nobody live holds. Taking over from a dead or
        stuck claim is the same act: the generation goes above everything seen."""
        manifest = self.folder._writable()
        others = [r for r in self._records(subgraph) if r["cluster"] != self.folder.cluster]
        generation = max((r["generation"] for r in others), default=-1) + 1
        self._write(subgraph, {"generation": generation, "beat": 0, "done": 0, "total": total,
                               "manifest": manifest.digest()})

    def progress(self, subgraph: str, done: int) -> None:
        """Count the beat up and record how far the work has got."""
        mine = read_json(self._dir(subgraph) / f"{self.folder.cluster}.json")
        self._write(subgraph, {**mine, "beat": mine["beat"] + 1, "done": done})

    def release(self, subgraph: str) -> None:
        (self._dir(subgraph) / f"{self.folder.cluster}.json").unlink(missing_ok=True)
        self._seen.pop((subgraph, self.folder.cluster), None)
        try:
            self._dir(subgraph).rmdir()     # the last claim gone, so is its folder
        except OSError:
            pass

    def _write(self, subgraph: str, record: dict) -> None:
        write_json(self._dir(subgraph) / f"{self.folder.cluster}.json",
                   {**record, "cluster": self.folder.cluster})

    # ── failures ──────────────────────────────────────────────────────────

    def fail(self, subgraph: str, error: str) -> None:
        manifest = self.folder._writable()
        write_json(self.folder.root / "failures" / subgraph / f"{self.folder.cluster}.json",
                   {"cluster": self.folder.cluster, "error": error, "manifest": manifest.digest()})

    def failure(self, subgraph: str) -> str | None:
        """Why the subgraph failed under this manifest, on whichever cluster tried it."""
        manifest = self.folder.manifest()
        for path in sorted((self.folder.root / "failures" / subgraph).glob("*.json")):
            record = read_json(path)
            if record and manifest and record["manifest"] == manifest.digest():
                return f"{record['cluster']}: {record['error']}"
        return None

    def forgive(self, subgraph: str) -> None:
        """Withdraw this cluster's own failure so the subgraph is tried again."""
        (self.folder.root / "failures" / subgraph / f"{self.folder.cluster}.json").unlink(missing_ok=True)
