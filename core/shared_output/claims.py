"""Who runs which unit of work, agreed through files alone.

A UNIT is what one cluster does on its own (`shared_output.turns`). A synced
folder cannot give mutual exclusion, so nothing here depends on it: a product
is named by the hash of the call that makes it, so two clusters running the
same unit write the same product under the same name. That wastes time and
corrupts nothing. Claims only keep that waste small.

* PRESENCE is one small file per cluster (`clusters/<cluster>.json`): a
  beat that the cluster keeps counting up while it runs, and its person's
  email address.
* A CLAIM is one small file per cluster per unit
  (`claims/<unit>/<cluster>.json`): a generation, a beat, and how far the
  cluster's work has got. It is void under the next manifest.
* WHO HOLDS a unit is computed, the same way by everyone, from the live
  claims: the highest generation, and among equals the cluster rendezvous
  hashing ranks first for that unit. A cluster claims, waits out the
  folder's delay, looks again, and starts only if it is the holder.
* ALIVE is judged by the observer's own clock. A cluster never compares
  another cluster's time with its own: it notes when it last SAW a claim's
  beat or progress change. A beat that stops is a dead cluster; a beat that
  goes on while progress stands still is a stuck one. Either way the claim
  stops counting. The observer's clock for this stands still while its
  computer sleeps (`SharedFolder.awake`): on waking it finds every claim as
  it was when the lid closed, the files that say otherwise have not reached
  it yet, and it did not see anything stand still.
* STEALING is claiming with a generation above every claim seen. The old
  holder, if it comes back, sees it is no longer the holder.
"""
from __future__ import annotations

from dataclasses import dataclass

import xxhash

from shared_output.folder import SharedFolder, by_cluster, read_json, write_json


def rank(unit: str, cluster: str) -> int:
    """Rendezvous hashing: for each unit every cluster gets a place in a
    queue that all clusters compute alike, with no clock and no messages."""
    return xxhash.xxh64(f"{unit}|{cluster}").intdigest()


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
        now = self.folder.awake()
        for cluster, path in by_cluster(self.folder.root / "clusters").items():
            record = read_json(path)
            if record and self._presence.get(cluster, (None,))[0] != record["beat"]:
                self._presence[cluster] = (record["beat"], now)
        return sorted({self.folder.cluster} |
                      {m for m, (_, at) in self._presence.items() if now - at < self.stale_s})

    # ── claims ────────────────────────────────────────────────────────────

    def _dir(self, unit: str):
        return self.folder.root / "claims" / unit

    def _records(self, unit: str) -> list[dict]:
        """Every claim on the unit made under the current manifest."""
        manifest = self.folder.manifest()
        digest = manifest.digest() if manifest else None
        now = self.folder.awake()
        records = []
        for cluster, path in by_cluster(self._dir(unit)).items():
            record = read_json(path)
            if not record or record["manifest"] != digest or record["cluster"] != cluster:
                continue
            key, seen = (unit, record["cluster"]), self._seen.get((unit, record["cluster"]))
            if seen is None or seen.generation != record["generation"]:
                self._seen[key] = _Seen(record["generation"], record["beat"], record["done"], now, now)
            else:
                if seen.beat != record["beat"]:
                    seen.beat, seen.beat_changed = record["beat"], now
                if seen.done != record["done"]:
                    seen.done, seen.done_changed = record["done"], now
            records.append(record)
        gone = {m for (g, m) in self._seen if g == unit} - {r["cluster"] for r in records}
        for cluster in gone:        # a released claim; the next one from that cluster starts afresh
            del self._seen[(unit, cluster)]
        return records

    def _live(self, unit: str, record: dict) -> bool:
        if record["cluster"] == self.folder.cluster:
            return True
        seen, now = self._seen[(unit, record["cluster"])], self.folder.awake()
        return now - seen.beat_changed < self.stale_s and now - seen.done_changed < self.stuck_s

    def holder(self, unit: str) -> str | None:
        """The cluster whose claim counts, by the rule every cluster applies."""
        live = [r for r in self._records(unit) if self._live(unit, r)]
        if not live:
            return None
        top = max(r["generation"] for r in live)
        return min((r["cluster"] for r in live if r["generation"] == top), key=lambda m: rank(unit, m))

    def claim(self, unit: str, total: int) -> None:
        """Claim a unit nobody live holds. Taking over from a dead or
        stuck claim is the same act: the generation goes above everything seen."""
        manifest = self.folder._writable()
        others = [r for r in self._records(unit) if r["cluster"] != self.folder.cluster]
        generation = max((r["generation"] for r in others), default=-1) + 1
        # The beat starts where this cluster's presence has got to, so a unit
        # claimed afresh by each of a cluster's runs is seen to move.
        self._write(unit, {"generation": generation, "beat": self._beat, "done": 0, "total": total,
                           "manifest": manifest.digest()})

    def progress(self, unit: str, done: int) -> None:
        """Count the beat up and record how far the work has got."""
        mine = read_json(self._dir(unit) / f"{self.folder.cluster}.json")
        self._write(unit, {**mine, "beat": mine["beat"] + 1, "done": done})

    def release(self, unit: str) -> None:
        (self._dir(unit) / f"{self.folder.cluster}.json").unlink(missing_ok=True)
        self._seen.pop((unit, self.folder.cluster), None)
        try:
            self._dir(unit).rmdir()     # the last claim gone, so is its folder
        except OSError:
            pass

    def _write(self, unit: str, record: dict) -> None:
        write_json(self._dir(unit) / f"{self.folder.cluster}.json",
                   {**record, "cluster": self.folder.cluster})
