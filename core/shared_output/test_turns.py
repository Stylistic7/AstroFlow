"""Whose turn it is (`shared_output.turns`), on a simulated synced folder:
each cluster has its own copy and changes reach the other one late."""
import dataclasses

from shared_output.claims import Claims, rank
from shared_output.folder import Install, SharedFolder
from shared_output.turns import Turns
from testing.shared_folder import Clock, Sync

ANA = Install("ana@example.org", "0.5")
BEN = dataclasses.replace(ANA, email="ben@example.org")
DELAY, SETTLE, STALE = 20.0, 60.0, 600.0


def two(tmp_path):
    clock = Clock()
    roots = [tmp_path / name for name in "ab"]
    turns = []
    for name, install, root in zip("ab", (ANA, BEN), roots):
        root.mkdir()
        folder = SharedFolder(root, name, install, clock)
        turns.append(Turns(Claims(folder, SETTLE, STALE, stuck_s=6 * 3600.0), beat_s=30.0))
    sync = Sync(clock, roots, DELAY)
    turns[0].folder.set_manifest({"pipeline": "P"})
    pass_time(clock, sync, turns, 2 * DELAY, up=[])     # the manifest reaches b
    return clock, sync, turns


def pass_time(clock, sync, turns, seconds, up=None, progress=0):
    """Time goes by in 10 s steps; the clusters that are `up` keep ticking."""
    for _ in range(int(seconds // 10)):
        for t in (turns if up is None else up):
            t.tick(progress)
        sync.step()
        clock.now += 10.0
    sync.step()


def first_for(unit):
    return min("ab", key=lambda c: rank(unit, c))


def units_of(cluster, count=1):
    """Names of units that `cluster` is placed first for."""
    names = (f"merge:{i}" for i in range(1000))
    return [next(n for n in names if first_for(n) == cluster) for _ in range(count)]


X = units_of("a")[0]            # a unit `a` is first for: `a` claims it as soon as it asks


def test_a_cluster_on_its_own_runs_at_once(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    a.tick(0)
    assert a.ask("merge:x") is None
    a.done("merge:x")
    assert not list((a.folder.root / "claims" / "merge:x").glob("*.json"))


def test_two_clusters_that_ask_together_agree_on_one(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)                  # each has seen the other
    assert a.ask("merge:x") == clock.now + SETTLE and b.ask("merge:x") == clock.now + SETTLE
    pass_time(clock, sync, (a, b), SETTLE)
    answers = {"a": a.ask("merge:x"), "b": b.ask("merge:x")}
    winner = first_for("merge:x")
    loser = "b" if winner == "a" else "a"
    assert answers[winner] is None and answers[loser] == winner
    assert {"a": a, "b": b}[loser].elsewhere == {"merge:x": winner}


def test_a_unit_already_claimed_is_left_to_its_holder(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    assert isinstance(a.ask(X), float)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None
    assert b.ask(X) == "a"                      # b never claims: no wait, no file
    assert not (b.folder.root / "claims" / X / "b.json").exists()


def test_a_unit_whose_holder_stopped_is_taken_over(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None and b.ask(X) == "a"
    pass_time(clock, sync, (a, b), STALE + 60, up=[b])  # a stops: its beat no longer moves
    assert b.ask(X) is None, "alone now, b takes it and does not wait"


def test_a_holder_that_keeps_working_keeps_its_unit(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None
    pass_time(clock, sync, (a, b), 3 * STALE)
    assert b.ask(X) == "a"


def test_a_finished_unit_leaves_no_claim_behind(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None
    a.done(X)
    pass_time(clock, sync, (a, b), 2 * DELAY)
    assert not list((b.folder.root / "claims" / X).glob("*.json"))
    a.ask("other:y"), a.ask("other:z")
    a.close()
    assert not list((a.folder.root / "claims").glob("*/*.json"))


def test_the_units_of_one_object_spread_over_the_clusters_that_are_up(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)                  # each has seen the other
    units = units_of("a", 3) + units_of("b", 3)
    # a asks for all six well before b does: it claims its own three, and
    # leaves b's three unclaimed for the folder's delay.
    asked = clock.now
    assert all(a.ask(u) == asked + SETTLE for u in units)
    assert {p.parent.name for p in (a.folder.root / "claims").glob("*/a.json")} == set(units_of("a", 3))
    pass_time(clock, sync, (a, b), 30)
    assert all(isinstance(b.ask(u), float) for u in units_of("b", 3))       # b claims the three it is first for
    assert [b.ask(u) for u in units_of("a", 3)] == ["a"] * 3
    pass_time(clock, sync, (a, b), SETTLE)
    assert [a.ask(u) for u in units] == [None] * 3 + ["b"] * 3
    assert [b.ask(u) for u in units_of("b", 3)] == [None] * 3


def test_a_unit_the_first_cluster_does_not_want_is_taken_after_the_delay(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)                  # b is up, and is not making this object
    (unit,) = units_of("b")
    asked = clock.now
    assert a.ask(unit) == asked + SETTLE                # left to b
    assert not (a.folder.root / "claims" / unit / "a.json").exists()
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(unit) == clock.now + SETTLE            # b did not claim it: a does, and the claim settles
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(unit) is None
