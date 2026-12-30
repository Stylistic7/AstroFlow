"""Whose turn it is: what the graph executor asks before it starts a unit
of work in an output folder several clusters share.

A UNIT is what one cluster does on its own: a declared subgraph, or a step
outside any subgraph whose image goes to the output folder. Its name is the
same on every cluster, because it is made of the hashes the work is keyed
by.

The executor asks once per unit that is not already in the folder
(`ask`), and is told one of three things:

* RUN it here. This cluster holds the claim.
* WAIT until a given time and ask again. This cluster has just claimed the
  unit and other clusters are about; a claim counts only once it has had
  time to reach them and theirs to reach here (`Claims.settle_s`). Other
  work goes on meanwhile.
* It is being made ELSEWHERE, by the cluster named. What depends on it is
  left for a later run, which finds the finished product in the folder
  (`products.done_record`) or, if that cluster has stopped, takes the unit
  over.

The units of one object SPREAD over the clusters working on it. Every
cluster ranks the clusters that are up the same way for a unit
(`claims.rank`), and one that is not first leaves the unit unclaimed for
the folder's delay, so that the first can claim it. Without that, whoever
asks a moment earlier holds every unit there is, and the others wait. A
unit the first does not want (it is not making that object) is claimed
when the delay has passed.

Nothing here can stop two clusters doing the same unit now and then: a
claim that has not arrived yet is not seen. That costs time and nothing
else, since both write the same product under the same name.

A folder whose manifest cannot be read while a run goes on (it is being
written over, or the sync tool kept two) has no rule to take turns by. The
run goes on as if it were alone in the folder: it claims nothing, says
nothing, and makes what it was going to make.
"""
from __future__ import annotations

from shared_output.claims import Claims, rank
from shared_output.folder import ManifestConflict, ReadOnly, read_json


class Turns:
    def __init__(self, claims: Claims, beat_s: float, look_s: float = 30.0):
        """`beat_s`: how often this cluster writes that it is at work.
        `look_s`: how often it reads which others are, which costs the
        folder nothing."""
        self.claims, self.folder, self.beat_s, self.look_s = claims, claims.folder, beat_s, look_s
        self._claimed: dict[str, float] = {}        # unit -> when this cluster claimed it
        self._left_until: dict[str, float] = {}     # unit -> until when it is left to a cluster placed before this one
        self._running: set[str] = set()
        self._others: list[str] = []
        self._last_beat = self._last_look = float("-inf")
        self.elsewhere: dict[str, str] = {}         # unit -> the cluster making it

    def ask(self, unit: str) -> None | float | str:
        """None: run it. A float: ask again at that time. A str: the cluster
        that is making it."""
        if unit in self._running:
            return None
        try:
            return self._ask(unit)
        except (ReadOnly, ManifestConflict) as e:
            print(f"### shared: {self.folder.root.parent} has no manifest to take turns by ({e}); {unit} is made here")
            self._running.add(unit)
            return None

    def _ask(self, unit: str) -> None | float | str:
        me, now = self.folder.cluster, self.folder.clock()
        if unit not in self._claimed:
            holder = self.claims.holder(unit)
            if holder not in (None, me):
                self.elsewhere[unit] = holder
                return holder
            if min([me, *self._others], key=lambda cluster: rank(unit, cluster)) != me:
                until = self._left_until.setdefault(unit, now + self.claims.settle_s)
                if now < until:
                    return until
            self.claims.claim(unit, 1)
            self._claimed[unit] = now
        settled = self._claimed[unit] + (self.claims.settle_s if self._others else 0.0)
        if now < settled:
            return settled
        holder = self.claims.holder(unit)
        if holder == me:
            self._running.add(unit)
            self.elsewhere.pop(unit, None)
            return None
        self.done(unit)
        self.elsewhere[unit] = holder
        return holder

    def done(self, unit: str) -> None:
        """The unit finished, failed, or was given up: the claim is withdrawn."""
        if self._claimed.pop(unit, None) is not None:
            self.claims.release(unit)
        self._running.discard(unit)
        self._left_until.pop(unit, None)

    def close(self) -> None:
        for unit in list(self._claimed):
            self.done(unit)

    def tick(self, progress: int) -> None:
        """Called often while a run goes on. Every `beat_s` it tells the
        other clusters this one is alive and how far its run has got; every
        `look_s` it notes which of them are."""
        now = self.folder.clock()
        if now - self._last_beat >= self.beat_s:
            self._last_beat = now
            try:
                self.claims.here()
            except ReadOnly:
                pass                    # no manifest that can be read: nothing is written under none
            for unit in self._claimed:
                if read_json(self.claims._dir(unit) / f"{self.folder.cluster}.json") is not None:
                    self.claims.progress(unit, progress)
        if now - self._last_look >= self.look_s:
            self._last_look = now
            self._others = [c for c in self.claims.alive() if c != self.folder.cluster]
