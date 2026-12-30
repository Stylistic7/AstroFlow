"""`mirror.masters_waiting`: what a look at the sharing folders finds of
other people's masters, without bringing anything in."""
from file_io.sidecar import set_section
from metadata.shared_masters import lists_dir
from products.done_record import SECTION, record_of
from shared_output.folder import Install, SharedFolder, write_json
from shared_output.mirror import bring_in_masters, finished_products, masters_waiting
from shared_output.session import ROOT

ANA = Install("ana@example.org", "0.5")


def master(root, call: str) -> str:
    """A finished master in `root`; its path inside it."""
    path = root / "integrate" / f"{call}.fits"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(call.encode() * 1000)
    set_section(path, SECTION, record_of(path, call))
    return path.relative_to(root).as_posix()


def test_another_clusters_master_waits_from_its_arrival_until_it_is_brought_in(tmp_path):
    share, out = tmp_path / "share", tmp_path / "out"
    folders = {share: SharedFolder(share / ROOT, "a", ANA)}
    assert masters_waiting(folders, out) == frozenset()

    rel = master(share, "abc")
    write_json(lists_dir(share) / "a.json", {"masters": [master(share, "own")]})   # this cluster's own list
    assert masters_waiting(folders, out) == frozenset()
    write_json(lists_dir(share) / "b.json", {"masters": [rel]})
    ((name, waiting, _),) = masters_waiting(folders, out)
    assert waiting == rel

    data = share / rel
    all_of_it = data.read_bytes()
    data.write_bytes(all_of_it[:100])                           # listed, and still arriving
    assert masters_waiting(folders, out) == frozenset()
    data.write_bytes(all_of_it)
    assert {w[:2] for w in masters_waiting(folders, out)} == {(name, rel)}

    bring_in_masters(folders, out)
    assert (out / rel).read_bytes() == all_of_it
    assert masters_waiting(folders, out) == frozenset()


def test_a_master_listed_no_longer_and_a_list_that_is_gone_wait_too(tmp_path):
    share, out = tmp_path / "share", tmp_path / "out"
    folders = {share: SharedFolder(share / ROOT, "a", ANA)}
    kept, dropped = master(share, "abc"), master(share, "def")
    theirs = lists_dir(share) / "b.json"
    write_json(theirs, {"masters": [kept, dropped]})
    bring_in_masters(folders, out)
    assert masters_waiting(folders, out) == frozenset()

    write_json(theirs, {"masters": [kept]})
    ((name, waiting, _),) = masters_waiting(folders, out)
    assert waiting == dropped
    bring_in_masters(folders, out)
    assert masters_waiting(folders, out) == frozenset()

    theirs.unlink()
    assert masters_waiting(folders, out) == {(name, "", None)}
    bring_in_masters(folders, out)
    assert masters_waiting(folders, out) == frozenset()


def test_the_finished_products_in_a_folder_are_the_ones_that_have_arrived(tmp_path):
    share = tmp_path / "share"
    first, second = share / master(share, "abc"), share / master(share, "def")
    all_of_it = second.read_bytes()
    second.write_bytes(all_of_it[:100])                         # still arriving
    (share / ROOT / "claims").mkdir(parents=True)
    (share / "integrate" / "abc_tiles.tiff").write_bytes(b"a pyramid has no record of its own")
    assert finished_products([share]) == {str(first)}
    second.write_bytes(all_of_it)
    assert finished_products([share], frozenset({str(first)})) == {str(first), str(second)}


def test_a_product_says_who_made_it_once_it_is_signed(tmp_path):
    from products.done_record import made_by, sign, whole
    path = tmp_path / master(tmp_path, "abc")
    assert made_by(path) is None
    sign(path, "a")
    sign(path, "b")                                             # whoever signed first made it
    assert made_by(path) == "a" and whole(path)
    assert made_by(tmp_path / "integrate" / "absent.fits") is None


def test_a_cluster_at_work_in_a_folder_leaves_its_persons_address(tmp_path, monkeypatch):
    from shared_output import session
    from shared_output.claims import Claims
    share = tmp_path / "share"
    folder = SharedFolder(share / ROOT, "a", ANA)
    folder.set_manifest({"pipeline": "P"})
    Claims(folder, 60.0, 600.0, 3600.0).here()
    monkeypatch.setattr(session, "roots", lambda: [share])
    assert session.people() == {"a": "ana@example.org"}
