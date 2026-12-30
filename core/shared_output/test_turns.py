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


def two(tmp_path, delay=DELAY, stuck_s=6 * 3600.0, **faults):
    """Clusters `a` and `b`, each with its own copy of one folder, and the
    sync tool between them; `faults`: how it misbehaves (`testing.shared_folder`)."""
    clock = Clock()
    roots = [tmp_path / name for name in "ab"]
    turns = []
    for name, install, root in zip("ab", (ANA, BEN), roots):
        root.mkdir()
        folder = SharedFolder(root, name, install, clock)
        turns.append(Turns(Claims(folder, SETTLE, STALE, stuck_s), beat_s=30.0))
    sync = Sync(clock, roots, delay, **faults)
    turns[0].folder.set_manifest({"pipeline": "P"})
    pass_time(clock, sync, turns, 2 * delay, up=[])     # the manifest reaches b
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


def test_a_holder_that_is_up_and_finishes_nothing_more_has_its_unit_taken_over(tmp_path):
    stuck = 3 * STALE
    clock, sync, (a, b) = two(tmp_path, stuck_s=stuck)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None and b.ask(X) == "a"
    pass_time(clock, sync, (a, b), stuck - 60, progress=1)
    assert b.ask(X) == "a"
    pass_time(clock, sync, (a, b), stuck - 60, progress=2)
    assert b.ask(X) == "a", "held for longer than `stuck_s`, and its run got further meanwhile"
    pass_time(clock, sync, (a, b), stuck + 60, progress=2)      # a's beat goes on; its run gets no further
    assert b.ask(X) == clock.now + SETTLE               # a's claim counts no longer; a is up and first: left to it
    pass_time(clock, sync, (a, b), SETTLE, progress=2)
    assert b.ask(X) == clock.now + SETTLE               # a made no new claim: b claims, and the claim settles
    pass_time(clock, sync, (a, b), SETTLE, progress=2)
    assert b.ask(X) is None


def test_a_claim_that_has_not_arrived_is_not_seen_and_both_clusters_run_the_unit(tmp_path):
    slow = 3 * SETTLE                                   # the folder takes longer than a claim waits
    clock, sync, (a, b) = two(tmp_path, delay=slow)
    pass_time(clock, sync, (a, b), 2 * slow)            # each has seen the other
    a.ask(X), b.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None
    assert b.ask(X) == clock.now + SETTLE               # a did not claim it, as far as b can see: b does
    pass_time(clock, sync, (a, b), SETTLE)
    assert b.ask(X) is None, "the unit is made twice"
    a.done(X), b.done(X)
    pass_time(clock, sync, (a, b), 2 * slow)
    assert not [p for t in (a, b) for p in (t.folder.root / "claims").glob("*/*.json")]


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


def test_a_cluster_that_stopped_is_taken_over_by_a_later_run_that_saw_its_beat_stand_still(tmp_path):
    """A cluster's runs are short and far apart, each with a `Turns` of its
    own; what they have seen of the folder's claims is one `Claims`, kept
    between them. A run that met a leftover claim for the first time would
    find it as fresh as a live one, every time."""
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None                             # a runs X, and then stops: no beat, no release

    def a_run_of_b():
        run = Turns(b.claims, beat_s=30.0)
        run.tick(0)
        return run.ask(X)

    assert a_run_of_b() == "a"
    pass_time(clock, sync, (), STALE / 2)
    assert a_run_of_b() == "a"
    pass_time(clock, sync, (), STALE / 2 + 10)
    assert a_run_of_b() is None, "a's beat stood still for the whole time b has watched: b takes the unit"


def test_a_unit_claimed_afresh_by_each_of_a_clusters_runs_is_not_taken_from_it(tmp_path):
    """Runs that are cut short before they ever beat (a new master arrives,
    the cart changes) claim the unit again each time. Each claim starts at
    a beat of its own, so the cluster is seen to be at work."""
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    for _ in range(int(2 * STALE // 140)):
        run = Turns(a.claims, beat_s=600.0)             # slower than the run lasts
        run.tick(0)
        run.ask(X)
        pass_time(clock, sync, (), 120)
        watching = Turns(b.claims, beat_s=600.0)
        watching.tick(0)
        assert watching.ask(X) == "a"
        run.close()                                     # cut short: the claim is withdrawn
        pass_time(clock, sync, (), 20)


def test_a_run_that_raised_has_its_claims_withdrawn(tmp_path, monkeypatch):
    from shared_output import session
    clock, sync, (a, b) = two(tmp_path, delay=0.0)
    pass_time(clock, sync, (a, b), 60)
    mine, theirs = units_of("a", 2), units_of("b", 1)
    for unit in mine:
        a.ask(unit)
    b.ask(theirs[0])
    sync.step()
    monkeypatch.setattr(session, "folders", lambda: {tmp_path / "a": a.folder})
    session.withdraw()                                  # a's run died without closing its turns
    left = sorted(p.relative_to(a.folder.root / "claims").as_posix() for p in (a.folder.root / "claims").glob("*/*.json"))
    assert left == [f"{theirs[0]}/b.json"], "its own claims are gone; b's is b's"
