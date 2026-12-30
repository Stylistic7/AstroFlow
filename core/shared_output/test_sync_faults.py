"""What a sync tool or a network drive does to a sharing folder, and what
the clusters in it make of that. Each cluster has its own copy of the
folder; `testing.shared_folder.Sync` carries the changes between the copies
and misbehaves as the tools do: late, small files first, half a file, two
versions of one file, a computer that was away, the tools' own files.

Not played here: a file that is in the folder in name only until it is read
(Dropbox and iCloud keep old files "online only"). Reading one waits for
its bytes, or fails without a network; nothing is ever wrong in it.
"""
import shutil
from pathlib import Path

import pytest

from file_io.sidecar import set_section, sidecar_path_for
from metadata.shared_masters import lists_dir
from products.done_record import SECTION, arrived, made_by, record_of, sign, whole
from shared_output import sweep
from shared_output.folder import MANIFEST, Install, ManifestConflict, SharedFolder, read_json, write_json
from shared_output.mirror import (bring_in, bring_in_masters, carry, finished_products, masters_waiting, settle,
                                  take, wanted)
from shared_output.session import ROOT
from shared_output.test_turns import SETTLE, STALE, X, pass_time, two, units_of
from shared_output.turns import Turns
from testing.shared_folder import Clock, Sync, dropbox, icloud, litter, syncthing

TOOLS = [dropbox, syncthing, icloud]
BEN = Install("ben@example.org", "0.5")


def product(root: Path, call: str, by: str, step: str = "merge", size: int = 40_000) -> str:
    """A finished image in `root` that cluster `by` made, with bytes no
    other cluster's would be; its path inside `root`."""
    path = root / step / f"{call}.fits"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((by.encode() * size)[:size])
    set_section(path, SECTION, record_of(path, call))
    sign(path, by)
    return path.relative_to(root).as_posix()


def copies(tmp_path, **faults):
    """Two computers' copies of one folder, each computer's own output
    folder, and the sync tool between the copies."""
    a, b = tmp_path / "ana", tmp_path / "ben"
    a.mkdir(), b.mkdir()
    clock = Clock()
    return clock, Sync(clock, [a, b], **faults), a, b, tmp_path / "out-ana", tmp_path / "out-ben"


def go(clock, sync, seconds, each=lambda: None) -> None:
    for _ in range(int(seconds // 5)):
        sync.step()
        each()
        clock.now += 5.0
    sync.step()


# ── products ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("shows", ["whole", "growing", "sized"])
def test_a_product_on_its_way_is_never_taken_for_a_finished_one(tmp_path, shows):
    """The image takes forty seconds to carry and its sidecar none. However
    the folder shows the image meanwhile (not at all, growing, or at its
    full size with the bytes to come), nobody takes it before it is whole."""
    clock, sync, a, b, _, out = copies(tmp_path, delay=10.0, rate=1000.0, shows=shows)
    rel = product(a, "abc", "a")
    early = []

    def look():
        there = b / rel
        if sidecar_path_for(there).exists() and not whole(there):
            assert not bring_in([b], out, out / rel) and not (out / rel).exists()
            assert not carry(there, b, out)
            early.append((there.exists(), arrived(there)))
    go(clock, sync, 45, look)
    assert early, "its sidecar was there first"
    assert ((True, True) in early) == (shows == "sized"), "only a file at its full size looks arrived"
    assert ((True, False) in early) == (shows == "growing")
    go(clock, sync, 30)
    assert whole(b / rel) and finished_products([b]) == {str(b / rel)}
    assert bring_in([b], out, out / rel) and (out / rel).read_bytes() == (a / rel).read_bytes()


def test_a_list_that_arrives_before_the_masters_it_names_waits_for_them(tmp_path):
    clock, sync, a, b, _, out = copies(tmp_path, delay=10.0, rate=1000.0, shows="sized")
    rel = product(a, "abc", "a", step="integrate")
    write_json(lists_dir(a) / "a.json", {"masters": [rel]})
    folders = {b: SharedFolder(b / ROOT, "b", BEN)}
    go(clock, sync, 25)
    assert read_json(lists_dir(b) / "a.json") == {"masters": [rel]} and not whole(b / rel)
    bring_in_masters(folders, out)
    assert not (out / rel).exists(), "listed, and its bytes are not all there"
    (brought,) = lists_dir(out).glob("*.json")
    assert read_json(brought) == {"masters": []}
    early = masters_waiting(folders, out)
    assert {w[1] for w in early} == {rel}, "at its full size it looks arrived"
    go(clock, sync, 60)
    assert masters_waiting(folders, out) != early, "and waits anew as its file changes: it is asked for again"
    bring_in_masters(folders, out)
    assert (out / rel).read_bytes() == (a / rel).read_bytes() and not masters_waiting(folders, out)


def a_run(out: Path, folder: Path, rel: str) -> None:
    """What a cluster's run does about a product it has, in a sharing folder."""
    for lacking in wanted([folder], out, out / rel):
        if settle(out / rel, out, lacking):
            take(lacking, out, out / rel)


@pytest.mark.parametrize("named", TOOLS)
def test_a_product_two_clusters_both_made_ends_as_one_of_the_two_on_every_computer(tmp_path, named):
    """Both made the unit before either saw the other's claim, and their
    bytes differ (a star tool on another graphics card). The sync tool keeps
    one image and one sidecar under the product's name and the others
    beside them; the second copies are nobody's product. The cluster whose
    product did not stay takes the one that did."""
    clock, sync, a, b, out_a, out_b = copies(tmp_path, delay=20.0, named=named)
    rel = product(out_a, "abc", "a")
    assert product(out_b, "abc", "b") == rel
    a_run(out_a, a, rel), a_run(out_b, b, rel)
    go(clock, sync, 60)
    assert len(sync.conflicts) == 2
    for folder in (a, b):
        assert sorted(p.name for p in (folder / "merge").iterdir()) == sorted(
            ["abc.fits", "abc.fits.json", *(Path(c).name for c in sync.conflicts)])
        assert whole(folder / rel) and made_by(folder / rel) == "b", "the later change, image and sidecar alike"
        assert finished_products([folder]) == {str(folder / rel)}
    theirs = (out_b / rel).read_bytes()
    assert (a / rel).read_bytes() == (b / rel).read_bytes() == theirs != (out_a / rel).read_bytes()
    a_run(out_a, a, rel), a_run(out_b, b, rel)
    assert (out_a / rel).read_bytes() == theirs and made_by(out_a / rel) == "b" and whole(out_a / rel)
    go(clock, sync, 60)
    assert len(sync.conflicts) == 2 and (a / rel).read_bytes() == theirs, "taking it wrote nothing to the folder"
    # A new recipe's sweep takes the second copies with the product.
    assert sweep.sweep(a, keep=set()) and not list((a / "merge").glob("*.json"))


@pytest.mark.parametrize("named", TOOLS)
def test_an_image_from_one_cluster_under_a_sidecar_from_the_other_is_put_right_by_the_one_whose_image_it_is(
        tmp_path, named):
    """The sync tool settles each file on its own: of two clusters' copies
    of one product it can keep the image of one and the sidecar of the
    other. The record in the sidecar is then not the image's, and the
    product is taken by nobody. The cluster whose image it is puts its own
    sidecar back; the other then takes that product in place of its own."""
    clock, sync, a, b, out_a, out_b = copies(tmp_path, delay=20.0, named=named)
    carla = tmp_path / "out-carla"
    rel = product(out_a, "abc", "a")
    product(out_b, "abc", "b")

    def send(out: Path, folder: Path, name: str) -> None:
        (folder / "merge").mkdir(exist_ok=True)
        shutil.copyfile(out / "merge" / name, folder / "merge" / name)
    send(out_a, a, "abc.fits")                  # ana's image leaves first, and her sidecar last
    go(clock, sync, 5)
    send(out_b, b, "abc.fits"), send(out_b, b, "abc.fits.json")
    go(clock, sync, 5)
    send(out_a, a, "abc.fits.json")
    go(clock, sync, 60)
    bens = (out_b / rel).read_bytes()
    for folder in (a, b):
        assert (folder / rel).read_bytes() == bens and made_by(folder / rel) == "a"
        assert arrived(folder / rel) and not whole(folder / rel)
        assert not bring_in([folder], carla, carla / rel)

    a_run(out_a, a, rel)                        # the sidecar there is hers, the image is not: nothing she can do
    go(clock, sync, 60)
    assert not whole(a / rel) and (out_a / rel).read_bytes() != bens
    a_run(out_b, b, rel)                        # his image under her sidecar: he puts his sidecar back
    go(clock, sync, 60)
    a_run(out_a, a, rel)                        # and she takes his product in place of hers
    go(clock, sync, 60)
    for folder, out in ((a, out_a), (b, out_b)):
        assert whole(folder / rel) and made_by(folder / rel) == "b" and (folder / rel).read_bytes() == bens
        assert (out / rel).read_bytes() == bens and whole(out / rel)
        assert not wanted([folder], out, out / rel)
    assert bring_in([a], carla, carla / rel) and (carla / rel).read_bytes() == bens


def test_another_clusters_sidecar_that_came_before_its_image_is_left_alone(tmp_path):
    """Ben finished the same product a little earlier, and his copy is on
    its way: the sidecar is there, the image takes a minute more. Ana, who
    has her own, writes nothing over it, and takes his when it is whole."""
    clock, sync, a, b, out_a, out_b = copies(tmp_path, delay=10.0, rate=1000.0)
    rel = product(out_b, "abc", "b")
    a_run(out_b, b, rel)
    go(clock, sync, 25)
    assert sidecar_path_for(a / rel).exists() and not (a / rel).exists()
    product(out_a, "abc", "a")
    hers = (out_a / rel).read_bytes()
    a_run(out_a, a, rel)
    assert not (a / rel).exists() and made_by(a / rel) == "b" and (out_a / rel).read_bytes() == hers
    go(clock, sync, 60)
    assert whole(a / rel) and sync.conflicts == []
    a_run(out_a, a, rel)
    assert (out_a / rel).read_bytes() == (out_b / rel).read_bytes() != hers


# ── claims ───────────────────────────────────────────────────────────────

def test_the_tools_own_files_are_read_by_nothing(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    for turns in (a, b):
        litter(turns.folder.root)
    assert a.ask(X) is None and b.ask(X) == "a"
    assert a.claims.alive() == b.claims.alive() == ["a", "b"]
    assert a.folder.manifest() == b.folder.manifest() and a.folder.read_only() == []
    a.done(X)
    pass_time(clock, sync, (a, b), 60)
    (unit,) = units_of("b")
    assert isinstance(b.ask(unit), float)
    pass_time(clock, sync, (a, b), SETTLE)
    assert b.ask(unit) is None and a.ask(unit) == "b"


def test_the_tools_own_files_are_no_products_and_no_lists(tmp_path):
    share, out = tmp_path / "share", tmp_path / "out"
    image, master = product(share, "abc", "a"), product(share, "def", "a", "integrate")
    write_json(lists_dir(share) / "a.json", {"masters": [master]})
    litter(share)
    folders = {share: SharedFolder(share / ROOT, "b", BEN)}
    assert finished_products([share]) == {str(share / image), str(share / master)}
    assert sweep.products(share) == sorted([image, master]) and sweep.listed(share) == {master}
    assert {w[1] for w in masters_waiting(folders, out)} == {master}
    bring_in_masters(folders, out)
    assert [p.name for p in (out / "integrate").glob("*.fits")] == ["def.fits"]


@pytest.mark.parametrize("named", TOOLS)
def test_a_second_copy_of_a_clusters_own_file_is_not_that_cluster(tmp_path, named):
    """No two clusters write one of these files, and still a sync tool can
    leave a second copy of one: a file written twice in quick succession, or
    one install copied to a second computer. The copy says something old."""
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None and b.ask(X) == "a"
    shared = b.folder.root
    for rel in (f"claims/{X}/a.json", "clusters/a.json"):
        old = read_json(shared / rel)
        write_json(shared / named(rel, "a", clock.now), {**old, "beat": old["beat"] - 1})
    assert b.claims.alive() == ["a", "b"], "a copy of a's presence is not one more cluster"
    pass_time(clock, sync, (a, b), STALE + 60, up=[b])      # a stops
    assert b.claims.alive() == ["b"]
    assert b.ask(X) is None, "a's claim stood still, with a copy of it beside it or without"


@pytest.mark.parametrize("named", TOOLS)
def test_a_second_copy_of_a_clusters_list_of_masters_lends_nothing(tmp_path, named):
    """A master its maker lists no longer is read no longer, whatever an
    older copy of the list says."""
    share, out = tmp_path / "share", tmp_path / "out"
    kept, withdrawn = product(share, "abc", "a", "integrate"), product(share, "def", "a", "integrate")
    write_json(lists_dir(share) / "a.json", {"masters": [kept]})
    write_json(share / named(f"{ROOT}/masters/a.json", "a", 1_000_000.0), {"masters": [kept, withdrawn]})
    folders = {share: SharedFolder(share / ROOT, "b", BEN)}
    assert {w[1] for w in masters_waiting(folders, out)} == {kept}
    bring_in_masters(folders, out)
    assert (out / kept).exists() and not (out / withdrawn).exists()
    assert sweep.listed(share) == {kept}


def test_a_computer_that_slept_does_not_take_the_others_work_on_waking(tmp_path):
    """Ben's cluster holds a unit and works on. Ana's computer sleeps for
    longer than a claim may stand still, and on waking finds Ben's claim as
    it was when she closed the lid: the sync tool has carried nothing yet.
    The claim did not stand still for all that time as far as she saw: her
    clock for that stood still too (`SharedFolder.awake`)."""
    clock, sync, (a, b) = two(tmp_path)
    slept = [0.0]
    a.folder.awake = lambda: clock.now - slept[0]
    pass_time(clock, sync, (a, b), 60)
    (unit,) = units_of("b")
    b.ask(unit)
    pass_time(clock, sync, (a, b), SETTLE)
    assert b.ask(unit) is None and a.ask(unit) == "b"
    sync.away(a.folder.root)
    pass_time(clock, sync, (a, b), 2 * STALE, up=[b])
    slept[0] += 2 * STALE

    def a_run_of_a():
        run = Turns(a.claims, beat_s=30.0)
        run.tick(0)
        return run.ask(unit)
    assert a_run_of_a() == "b", "woken, and the folder not yet caught up"
    sync.back(a.folder.root)
    pass_time(clock, sync, (), 60)
    assert a_run_of_a() == "b"
    # Ben stops for good. Ana is awake: his beat stands still while she looks, and she takes the unit.
    pass_time(clock, sync, (), STALE + 10)
    assert a_run_of_a() is None


def test_what_a_computer_that_was_away_held_is_taken_over_and_it_gives_way_when_it_is_back(tmp_path):
    clock, sync, (a, b) = two(tmp_path)
    pass_time(clock, sync, (a, b), 60)
    a.ask(X)
    pass_time(clock, sync, (a, b), SETTLE)
    assert a.ask(X) is None and b.ask(X) == "a"
    sync.away(a.folder.root)                                # off the network, and working on
    pass_time(clock, sync, (a, b), STALE + 60)
    assert b.ask(X) is None, "to b, a stopped: b takes the unit, and nobody else is about to wait for"
    sync.back(a.folder.root)
    pass_time(clock, sync, (a, b), 60)
    assert a.ask(X) is None, "what it is in the middle of, it finishes: the unit is made twice"
    a.done(X)
    assert a.ask(X) == "b", "and it does not start the unit again while b holds it"
    b.done(X)
    pass_time(clock, sync, (a, b), 60)
    assert not [p for t in (a, b) for p in (t.folder.root / "claims").glob("*/*.json")]


# ── the manifest ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("named", TOOLS)
def test_two_recipes_set_at_once_are_two_manifests_on_every_computer_until_one_is_set_again(tmp_path, named):
    clock, sync, (a, b) = two(tmp_path, named=named)
    a.folder.set_manifest({"pipeline": "P", "parameters": {"x": 1}})
    b.folder.set_manifest({"pipeline": "P", "parameters": {"x": 2}})
    pass_time(clock, sync, (), 60)
    for turns in (a, b):
        with pytest.raises(ManifestConflict):
            turns.folder.manifest()
        assert len(list(turns.folder.root.glob("manifest*.json"))) == 2
        turns.tick(0)
        assert turns.ask("merge:x") is None, "a run that is going on makes what it was making"
    chosen = a.folder.set_manifest({"pipeline": "P", "parameters": {"x": 3}})
    pass_time(clock, sync, (), 60)
    for turns in (a, b):
        assert turns.folder.manifest() == chosen
        assert [p.name for p in turns.folder.root.glob("manifest*.json")] == [MANIFEST]


def test_a_manifest_on_its_way_is_no_manifest_and_a_run_goes_on_without_one(tmp_path):
    """A copy made in place shows a file while it is being written."""
    clock, sync, (a, b) = two(tmp_path, delay=5.0, rate=10.0, shows="growing")
    pass_time(clock, sync, (a, b), 120)
    assert b.folder.manifest() == a.folder.manifest()
    new = a.folder.set_manifest({"pipeline": "P", "parameters": {"edge": 7}})
    pass_time(clock, sync, (), 10)                          # a third of it is there
    assert b.folder.manifest() is None and b.folder.read_only() == ["the folder has no manifest"]
    (unit,) = units_of("b")
    b.tick(0)
    assert b.ask(unit) is None
    assert not list((b.folder.root / "claims").glob("*/b.json")), "it wrote nothing under no manifest"
    b.done(unit)
    pass_time(clock, sync, (), 120)
    assert b.folder.manifest() == new
