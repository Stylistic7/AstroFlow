"""The shared output folder, exercised on a simulated one: each machine has
its own copy of the folder in a temp directory and `testing.shared_folder.Sync`
carries changes between the copies late, as a sync tool does."""
import dataclasses
import re

import pytest

from shared_output.claims import rank
from shared_output.folder import Install, ManifestConflict, ReadOnly, SharedFolder, same_person
from testing.shared_folder import Clock, Machine, Sync, chain_of_work, run

TOOLS = {"siril": "1.4.5", "bxt": "2.6.11"}
PIPELINES = {"Siril + OSS Mosaic": "9f2c"}
ANA = Install("ana@example.org", "0.5", TOOLS, PIPELINES)
BEN = dataclasses.replace(ANA, email="ben@example.org")
RECIPE = {"pipeline": "Siril + OSS Mosaic", "parameters": {}}
TICK = 60.0


def world(tmp_path, installs, delay=30.0, settle=180.0, stale=900.0, stuck=3600.0, partial=False,
          panels=0, runners=None):
    """Machines a, b, c... with their installs; `a` owns the folder and has
    put `panels` masters in it. Everything has reached everyone."""
    clock = Clock()
    machines = [Machine("abcdefgh"[i], tmp_path, clock, install, settle, stale, stuck,
                        **((runners or {}).get("abcdefgh"[i], {})))
                for i, install in enumerate(installs)]
    sync = Sync(clock, [m.root for m in machines], delay, partial)
    owner = machines[0].folder
    owner.set_manifest(RECIPE)
    for p in range(panels):
        master = tmp_path / f"m{p}.fits"
        master.write_bytes(f"master {p}".encode() * 600)
        owner.publish("master", f"m{p}", master)
    settle_sync(clock, sync, delay)
    return clock, sync, machines


def settle_sync(clock, sync, delay):
    for _ in range(4):
        sync.step()
        clock.now += delay + 1
    sync.step()


def all_made(machines, work):
    return lambda: all(m.folder.find(*p) for m in machines if m.up for s in work for p in s.outputs)


def started(machines, subgraph_id):
    return sum(m.runner.started.count(subgraph_id) for m in machines)


# ── the folder itself ────────────────────────────────────────────────────

def test_people_are_their_email_addresses():
    assert same_person(" Ana@Example.org", "ana@example.org ")
    assert not same_person("ana@example.org", "ben@example.org")


def test_a_product_is_not_there_until_its_record_matches_it(tmp_path):
    folder = SharedFolder(tmp_path / "shared", "a", ANA)
    folder.set_manifest(RECIPE)
    src = tmp_path / "x.fits"
    src.write_bytes(b"pixels" * 1000)
    assert folder.find("mosaic", "abc") is None
    published = folder.publish("mosaic", "abc", src)
    assert folder.find("mosaic", "abc") == published
    assert published.read_bytes() == src.read_bytes()

    published.write_bytes(b"pixels" * 500)                      # half arrived
    assert folder.find("mosaic", "abc") is None
    published.write_bytes(b"pixelz" * 1000)                     # right size, wrong bytes
    assert folder.find("mosaic", "abc") is None
    published.write_bytes(src.read_bytes())
    assert folder.find("mosaic", "abc") == published
    published.with_suffix(".json").unlink()                     # the file without its record
    assert folder.find("mosaic", "abc") is None


def test_two_copies_of_a_product_resolve_to_the_same_one_for_everyone(tmp_path):
    clock = Clock()
    a = SharedFolder(tmp_path / "shared", "a", ANA, clock)
    b = SharedFolder(tmp_path / "shared", "b", BEN, clock)
    a.set_manifest(RECIPE)
    src = tmp_path / "x.fits"
    src.write_bytes(b"pixels" * 1000)
    later = b.publish("mosaic", "abc", src)
    clock.now -= 100
    earlier = a.publish("mosaic", "abc", src)
    assert a.find("mosaic", "abc") == b.find("mosaic", "abc") == earlier
    assert a.redundancy() == (1, 1)

    assert not a.retire_duplicate("mosaic", "abc")              # its copy is the one in use
    assert b.retire_duplicate("mosaic", "abc")
    assert not later.exists() and earlier.exists()
    assert a.redundancy() == (1, 1)                             # the count of work done twice stays
    assert b.find("mosaic", "abc") == earlier


def test_anyone_sets_the_next_manifest(tmp_path):
    clock = Clock()
    ana = SharedFolder(tmp_path / "shared", "a", ANA, clock)
    ben = SharedFolder(tmp_path / "shared", "b", BEN, clock)
    first = ana.set_manifest(RECIPE)
    assert ben.manifest() == first and first.by == "ana@example.org"

    ben.install = dataclasses.replace(BEN, astroflow="0.6")
    second = ben.set_manifest({**RECIPE, "parameters": {"nxt.iterations": 1}})
    assert ana.manifest() == second and second.by == "ben@example.org"
    assert ana.read_only() == ["AstroFlow 0.5 here, 0.6 in the folder"]
    assert [p.name for p in (tmp_path / "shared").glob("manifest*")] == ["manifest.json"], "one file, written over"


def test_a_manifest_that_is_still_arriving_is_not_the_folders_yet(tmp_path):
    ana = SharedFolder(tmp_path / "shared", "a", ANA)
    first = ana.set_manifest(RECIPE)
    path = tmp_path / "shared" / "manifest.json"
    whole = path.read_text()
    path.write_text(whole[:40])
    assert ana.manifest() is None
    path.write_text(whole)
    assert ana.manifest() == first


@pytest.mark.parametrize("install, reason", [
    (dataclasses.replace(BEN, astroflow="0.4.2"), "AstroFlow 0.4.2 here, 0.5 in the folder"),
    (dataclasses.replace(BEN, tools={**TOOLS, "bxt": "2.6.7"}), "bxt 2.6.7 here, 2.6.11 in the folder"),
    (dataclasses.replace(BEN, tools={"siril": "1.4.5"}), "bxt not installed here, 2.6.11 in the folder"),
    (dataclasses.replace(BEN, pipelines={"Siril + OSS Mosaic": "0000"}), "pipeline 'Siril + OSS Mosaic' here differs"),
    (dataclasses.replace(BEN, pipelines={}), "pipeline 'Siril + OSS Mosaic' is not loaded here"),
])
def test_an_install_that_differs_on_any_axis_reads_the_folder_and_writes_nothing(tmp_path, install, reason):
    ana = SharedFolder(tmp_path / "shared", "a", ANA)
    ana.set_manifest(RECIPE)
    src = tmp_path / "x.fits"
    src.write_bytes(b"pixels")
    published = ana.publish("mosaic", "abc", src)
    other = SharedFolder(tmp_path / "shared", "b", install)
    assert any(reason in r for r in other.read_only()), other.read_only()
    assert other.find("mosaic", "abc") == published             # reading is always allowed
    with pytest.raises(ReadOnly, match=re.escape(reason)):
        other.publish("mosaic", "abc", src)
    assert ana.redundancy() == (0, 1)                           # no second copy appeared


def test_an_extra_tool_the_folder_does_not_name_is_no_mismatch(tmp_path):
    ana = SharedFolder(tmp_path / "shared", "a", ANA)
    ana.set_manifest(RECIPE)
    extra = dataclasses.replace(BEN, tools={**TOOLS, "pixinsight": "1.9.4"})
    assert SharedFolder(tmp_path / "shared", "b", extra).read_only() == []


def test_two_manifests_set_at_once_stop_every_machine_until_a_person_keeps_one(tmp_path):
    clock = Clock()
    ana = SharedFolder(tmp_path / "shared", "a", ANA, clock)
    ben = SharedFolder(tmp_path / "shared", "b", BEN, clock)
    hers = ana.set_manifest({**RECIPE, "parameters": {"nxt.iterations": 1}})
    his = dataclasses.replace(hers, by=BEN.email, recipe={**RECIPE, "parameters": {"nxt.iterations": 2}})
    from shared_output.folder import write_json     # the sync tool kept his beside hers
    copy = tmp_path / "shared" / "manifest (conflicted copy).json"
    write_json(copy, dataclasses.asdict(his))
    assert {m.digest() for m in ana.manifests()} == {hers.digest(), his.digest()}
    with pytest.raises(ManifestConflict):
        ana.manifest()
    assert "two manifests" in ana.read_only()[0] and "two manifests" in ben.read_only()[0]
    src = tmp_path / "x.fits"
    src.write_bytes(b"pixels")
    with pytest.raises(ReadOnly):
        ana.publish("mosaic", "abc", src)

    kept = ben.set_manifest(his.recipe, his.pipelines)
    assert ana.manifest() == kept and kept.recipe == his.recipe and not copy.exists()
    ana.publish("mosaic", "abc", src)


def test_a_folder_without_a_manifest_takes_no_products(tmp_path):
    folder = SharedFolder(tmp_path / "shared", "a", ANA)
    assert folder.read_only() == ["the folder has no manifest"]


def test_every_machine_ranks_the_machines_alike_and_the_work_spreads():
    machines = ["studio", "laptop", "tower"]
    first = [min(machines, key=lambda m: rank(f"merge:{i}", m)) for i in range(600)]
    assert first == [min(reversed(machines), key=lambda m: rank(f"merge:{i}", m)) for i in range(600)]
    assert all(150 < first.count(m) < 250 for m in machines), {m: first.count(m) for m in machines}


# ── machines working through the folder ──────────────────────────────────

def test_two_machines_finish_the_graph_and_do_nothing_twice(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=6)
    work = chain_of_work(6)
    run(clock, sync, machines, work, TICK, all_made(machines, work))
    assert machines[0].folder.redundancy() == (0, 6 + 2 * 6 + 2)        # masters, layers, mosaic, final
    assert all(started(machines, s.id) == 1 for s in work)
    assert all(m.runner.started for m in machines)                      # both did some of it
    for s in work:                                                      # and both use the same files
        for p in s.outputs:
            assert machines[0].folder.find(*p).read_bytes() == machines[1].folder.find(*p).read_bytes()


def test_work_waits_for_its_inputs(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=1)       # panel 1's master never arrives
    work = chain_of_work(2)
    with pytest.raises(AssertionError, match="not reached"):
        run(clock, sync, machines, work, TICK, all_made(machines, work), limit=60)
    assert sorted(s for m in machines for s in m.runner.started) == ["layers:0"]


def test_a_slow_folder_costs_repeated_work_and_never_a_wrong_result(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], delay=900.0, stale=7200.0, stuck=14400.0, panels=1)
    work = chain_of_work(1)
    run(clock, sync, machines, work, TICK, all_made(machines, work))
    settle_sync(clock, sync, 900.0)
    twice, products = machines[0].folder.redundancy()
    assert twice >= 1                                   # the claims crossed in the mail
    assert products == 1 + 2 + 2
    for s in work:
        for op, call_hash in s.outputs:
            assert machines[0].folder.find(op, call_hash).name == machines[1].folder.find(op, call_hash).name
    # Each machine then removes its own copy where the other's is in use.
    for m in machines:
        for s in work:
            for p in s.outputs:
                m.folder.retire_duplicate(*p)
    settle_sync(clock, sync, 900.0)
    for s in work:
        for p in s.outputs:
            copies = [f for f in (machines[0].root / "products" / p[0] / p[1]).glob("*.fits")]
            assert len(copies) == 1 and machines[1].folder.find(*p) is not None


def test_a_machine_that_dies_has_its_work_taken_over(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=1, runners={"a": {"ticks_per_node": 10},
                                                                         "b": {"ticks_per_node": 10}})
    a, b = machines
    work = [s for s in chain_of_work(1) if s.id == "layers:0"]
    run(clock, sync, machines, work, TICK, lambda: any(m.worker.running for m in machines))
    dead, other = (a, b) if a.worker.running else (b, a)
    dead.up = False
    died_at = clock.now
    run(clock, sync, machines, work, TICK, lambda: other.folder.find("starless", "s0") is not None)
    assert other.runner.started == ["layers:0"]
    assert clock.now - died_at >= 900.0                 # not before the claim went stale
    assert other.folder.redundancy() == (0, 3)

    dead.up = True                                      # it wakes up mid-subgraph
    run(clock, sync, machines, work, TICK, lambda: dead.worker.current is None)
    assert dead.runner.stopped == ["layers:0"]
    assert dead.folder.redundancy() == (0, 3)           # and publishes nothing


def test_a_machine_that_is_alive_but_stuck_is_noticed_by_its_progress(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=1, stuck=1800.0)
    a, b = machines
    work = [s for s in chain_of_work(1) if s.id == "layers:0"]
    run(clock, sync, machines, work, TICK, lambda: any(m.worker.running for m in machines))
    stuck, other = (a, b) if a.worker.running else (b, a)
    stuck.runner.frozen = True
    froze_at = clock.now
    run(clock, sync, machines, work, TICK, lambda: other.folder.find("starless", "s0") is not None)
    assert clock.now - froze_at >= 1800.0
    run(clock, sync, machines, work, TICK, lambda: stuck.worker.current is None)
    assert stuck.runner.stopped == ["layers:0"]         # it saw the newer claim and stood down
    assert other.runner.started == ["layers:0"]


def test_a_half_arrived_product_is_not_used(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], partial=True)
    a, b = machines
    src = tmp_path / "big.fits"
    src.write_bytes(b"pixels" * 5000)
    a.folder.publish("master", "m0", src)
    sync.step()
    clock.now += 30
    sync.step()
    arriving = b.root / "products" / "master" / "m0" / "a.fits"
    assert arriving.exists() and arriving.with_suffix(".json").exists()
    assert arriving.stat().st_size == src.stat().st_size // 2
    assert b.folder.find("master", "m0") is None
    clock.now += 30
    sync.step()
    assert b.folder.find("master", "m0") == arriving


def test_the_graph_completes_over_a_folder_that_delivers_files_in_halves(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], partial=True, panels=3)
    work = chain_of_work(3)
    run(clock, sync, machines, work, TICK, all_made(machines, work))
    assert machines[0].folder.redundancy()[0] == 0


def test_a_subgraph_that_fails_is_not_tried_by_every_machine_in_turn(tmp_path):
    fails = {"fails": {"merge:0"}}
    clock, sync, machines = world(tmp_path, [ANA, BEN, BEN], panels=2, runners={"a": fails, "b": fails, "c": fails})
    work = chain_of_work(2)
    run(clock, sync, machines, work, TICK,
        lambda: all(m.claims.failure("merge:0") and m.worker.current is None for m in machines))
    assert started(machines, "merge:0") == 1
    assert "too few calibratable stars" in machines[1].claims.failure("merge:0")
    assert started(machines, "colour:0") == 0           # nothing downstream of a failure runs

    # The next manifest voids the failure: it is tried once more.
    machines[0].folder.set_manifest(RECIPE)
    settle_sync(clock, sync, 30.0)
    assert machines[1].claims.failure("merge:0") is None
    run(clock, sync, machines, work, TICK,
        lambda: all(m.claims.failure("merge:0") and m.worker.current is None for m in machines))
    assert started(machines, "merge:0") == 2


def test_a_machine_withdraws_its_own_failure_to_have_the_subgraph_tried_again(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=1, runners={"a": {"fails": {"layers:0"}},
                                                                         "b": {"fails": {"layers:0"}}})
    work = [s for s in chain_of_work(1) if s.id == "layers:0"]
    run(clock, sync, machines, work, TICK,
        lambda: all(m.claims.failure("layers:0") and m.worker.current is None for m in machines))
    failed = next(m for m in machines if m.runner.started)
    failed.runner.fails = set()                         # say the cause was fixed on that machine
    failed.claims.forgive("layers:0")
    run(clock, sync, machines, work, TICK, all_made(machines, work))


def test_a_machine_without_a_tool_never_takes_the_work_that_needs_it(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=4, runners={"b": {"tools": {"merge", "colour"}}})
    work = chain_of_work(4)
    run(clock, sync, machines, work, TICK, all_made(machines, work))
    assert not any(s.startswith("layers") for s in machines[1].runner.started)
    assert sum(s.startswith("layers") for s in machines[0].runner.started) == 4


def test_after_an_upgrade_the_machines_left_behind_read_and_write_nothing(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=2)
    a, b = machines
    work = chain_of_work(2)
    run(clock, sync, machines, work, TICK, all_made(machines, work))
    did_before = list(b.runner.started)

    a.folder.install = dataclasses.replace(ANA, astroflow="0.6")
    a.worker.folder.set_manifest(RECIPE)
    settle_sync(clock, sync, 30.0)
    assert b.folder.read_only() == ["AstroFlow 0.5 here, 0.6 in the folder"]

    more = [dataclasses.replace(s, id=s.id + "'", outputs=tuple((op, h + "'") for op, h in s.outputs),
                                inputs=tuple((op, h + "'") if op != "master" else (op, h) for op, h in s.inputs))
            for s in work]
    run(clock, sync, machines, more, TICK, all_made([a], more))
    settle_sync(clock, sync, 30.0)
    assert b.runner.started == did_before               # the old install took none of the new work
    assert all(b.folder.find(*p) for s in more for p in s.outputs)      # and can still read it
    assert a.folder.redundancy()[0] == 0


def test_a_machine_working_offline_comes_back_with_copies_and_the_folder_converges(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN], panels=2)
    a, b = machines
    work = chain_of_work(2)
    sync.offline.add(b.root)
    run(clock, sync, machines, work, TICK, lambda: all_made([a], work)() and all_made([b], work)())
    sync.offline.clear()
    settle_sync(clock, sync, 30.0)
    twice, products = a.folder.redundancy()
    assert twice == 2 * 2 + 2                           # everything but the masters was made twice
    for s in work:
        for p in s.outputs:
            assert a.folder.find(*p).name == b.folder.find(*p).name


def test_redundant_work_stays_within_a_tenth_with_a_folder_slower_than_a_tick(tmp_path):
    clock, sync, machines = world(tmp_path, [ANA, BEN, BEN, BEN], delay=90.0, settle=300.0, panels=24)
    work = chain_of_work(24, mosaics=2)
    run(clock, sync, machines, work, TICK, all_made(machines, work))
    settle_sync(clock, sync, 90.0)
    twice, products = machines[0].folder.redundancy()
    made = products - 24                                # the masters were given
    assert made == 24 * 2 + 2 * 2
    assert twice / made <= 0.10, (twice, made)
    assert all(m.runner.started for m in machines)
