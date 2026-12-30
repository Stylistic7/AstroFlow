"""Carrying finished products between this cluster's output folder and its
sharing folders (`shared_output.session`).

A product lies at the same place in both, `<step>/<call hash>.<ext>`, with
its sidecar beside it. The sidecar holds the record that makes the file a
finished product (`products.done_record`), so it is copied last: a product
half way across is, to everyone, not there yet.

Both directions run on the head, the one computer of a cluster that is sure
to see the sharing folder. A cluster writes a product into a sharing folder
only where the folder has none, so two clusters do not write one path
except when both made it before either's copy arrived.

When both did, their bytes need not be the same (a star tool on another
graphics card), and a sync tool settles each file on its own: the folder
can end with the image of one under the sidecar of the other, which is
nobody's finished product. Each cluster that made the product puts that
right from its side (`settle`), until the folder holds one cluster's image
under that cluster's sidecar and every cluster has that one.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import ray


def _parts(final: Path) -> list[Path]:
    """The files that make up the product at `final`, the sidecar last."""
    from file_io.sidecar import sidecar_path_for
    from previews.create_tile_pyramid import pyramid_path_for
    return [final, pyramid_path_for(final), sidecar_path_for(final)]


def _cloned(src: Path, dest: Path) -> bool:
    """Make `dest` a clone of `src`: a second file that shares its bytes on
    disk. Only APFS does this, and only within one volume; False anywhere
    else, and the bytes are then copied."""
    if sys.platform != "darwin":
        return False
    import ctypes
    return ctypes.CDLL(None).clonefile(os.fsencode(src), os.fsencode(dest), 0) == 0


def _copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    tmp.unlink(missing_ok=True)
    if not _cloned(src, tmp):
        shutil.copyfile(src, tmp)
    os.replace(tmp, dest)


def _here(final: Path, like: Path) -> bool:
    """Whether the product at `final` is in place: the file with the size
    of `like`, and its sidecar."""
    from file_io.sidecar import sidecar_path_for
    try:
        return final.stat().st_size == like.stat().st_size and sidecar_path_for(final).exists()
    except OSError:
        return False


def _within(final: Path | str, root: Path | str) -> Path | None:
    """Where `final` lies inside `root`, or None when it does not. Compared
    as the disk has them: one folder can be spelled two ways."""
    final, root = Path(final).resolve(), Path(root).resolve()
    return final.relative_to(root) if final.is_relative_to(root) else None


def carry(final: Path, src_root: Path, dest_root: Path, over: bool = False) -> bool:
    """Copy the finished product `final` (under `src_root`) to the same
    place under `dest_root`. Whether it is there afterwards. `over`: also
    when a product of that size is there already (another cluster's)."""
    from products.done_record import whole
    final = Path(final)
    there = Path(dest_root) / _within(final, src_root)
    if not over and _here(there, final):
        return True
    if not whole(final):
        return False
    for src, dest in zip(_parts(final), _parts(there)):
        if src.exists():
            _copy(src, dest)
    return True


def bring_in(folders: list, output_dir: Path, final: Path) -> bool:
    """Before a step is run: if this cluster has not made `final` and a
    sharing folder holds it, finished, copy it here. Whether it was."""
    final, rel = Path(final), _within(final, output_dir)
    if final.exists() or rel is None:
        return False
    for folder in folders:
        there = Path(folder) / rel
        if there.exists() and carry(there, Path(folder), Path(output_dir)):
            print(f"### shared: took {final.parent.name}/{final.name} from {folder}")
            return True
    return False


def wanted(folders: list, output_dir: Path, final: Path) -> list:
    """The sharing folders whose copy of the product at `final` is not the
    one this cluster has: they have none, or one under another cluster's
    record (`settle`). Reads sidecars and nothing else."""
    from file_io.sidecar import sidecar_path_for
    from products.done_record import recorded_checksum
    rel = _within(final, output_dir)
    if rel is None:
        return []
    mine, lacking = recorded_checksum(final), []
    for folder in folders:
        there = Path(folder) / rel
        if not sidecar_path_for(there).exists() or (mine and recorded_checksum(there) not in (None, mine)):
            lacking.append(folder)
    return lacking


def settle(final: Path, output_dir: Path, folder: Path) -> bool:
    """Make this cluster's product at `final` and the copy of it in
    `folder` one product. A folder without a copy gets this cluster's. One
    that holds a copy under another cluster's record holds one of three
    things, told apart by reading the image there once:

    * the other cluster's product, whole. This cluster takes it in place of
      its own when its run is over (`take`); the answer says so.
    * this cluster's image under the other's sidecar. The sidecar there is
      replaced with this cluster's: the product is whole again, and the
      other cluster takes it.
    * anything else (the other's image still on its way, or a third
      cluster's): left as it is, for whoever's image it turns out to be."""
    from file_io.sidecar import sidecar_path_for
    from products.done_record import arrived, checksum, recorded_checksum
    final, there = Path(final), Path(folder) / _within(final, output_dir)
    mine, theirs = recorded_checksum(final), recorded_checksum(there)
    if mine is None or theirs in (None, mine):
        carry(final, output_dir, folder)
        return False
    try:
        found = checksum(there)
    except OSError:
        return False
    if found == theirs:
        return arrived(there)
    if found == mine:
        _copy(sidecar_path_for(final), sidecar_path_for(there))
        print(f"### shared: {there.parent.name}/{there.name} in {folder} lay under another cluster's record; "
              f"this cluster's is put back")
    return False


def take(folder: Path, output_dir: Path, final: Path) -> bool:
    """In place of this cluster's own product at `final`: the one another
    cluster made of the same call, which `folder` holds whole. Whether it
    was taken. Done when a run is over, so that no step reads the product
    while it changes."""
    final = Path(final)
    there = Path(folder) / _within(final, output_dir)
    if not carry(there, Path(folder), Path(output_dir), over=True):
        return False
    print(f"### shared: took {final.parent.name}/{final.name} from {folder} in place of this cluster's own")
    return True


@ray.remote(num_cpus=0.1, resources={"diskcache": 0.001})
def send_out(folders: list, output_dir: str, final: str) -> list:
    """Copy a product this cluster finished into each of `folders`, or
    settle it with the copy that is there. The folders whose copy is to be
    taken in place of this cluster's own. Never fails the run: a folder
    that cannot be written is tried again by the next run that reaches the
    product."""
    take_from = []
    for folder in folders:
        try:
            if settle(Path(final), Path(output_dir), Path(folder)):
                take_from.append(folder)
        except OSError as e:
            print(f"### shared: {final} was not copied into {folder}: {e!r}")
    return take_from


def _others_lists(folders: dict):
    """`(its name here, its folder, the masters it names)` for each list
    another cluster keeps in `folders` (`{folder: this cluster's view of it}`)."""
    import xxhash
    from metadata.shared_masters import lists_dir
    from shared_output.folder import by_cluster, read_json
    for root, shared in folders.items():
        root = Path(root)
        tag = xxhash.xxh64(str(root)).hexdigest()[:8]
        for cluster, path in by_cluster(lists_dir(root)).items():
            if cluster == shared.cluster:
                continue
            rels = [str(rel) for rel in (read_json(path) or {}).get("masters") or ()
                    if (root / str(rel)).resolve().is_relative_to(root.resolve())]
            yield f"{tag}-{path.stem}.json", root, rels


def bring_in_masters(folders: dict, output_dir: Path) -> None:
    """Copy here the masters the other clusters stand behind in each of
    `folders` (`{folder: this cluster's view of it}`), and their lists
    with them, so that `metadata.shared_masters` reads other people's
    masters from this cluster's own output folder, which every computer of
    the cluster sees. A list that is gone from its folder goes from here;
    the masters it named stay, unread."""
    from file_io.sidecar import sidecar_path_for
    from metadata.shared_masters import lists_dir
    from shared_output.folder import read_json, write_json
    output_dir = Path(output_dir)
    current: dict[str, dict] = {}
    for name, root, rels in _others_lists(folders):
        here = []
        for rel in rels:
            master = root / rel
            try:
                if not carry(master, root, output_dir):
                    continue
                theirs, ours = sidecar_path_for(master), sidecar_path_for(output_dir / rel)
                if theirs.stat().st_mtime_ns > ours.stat().st_mtime_ns:
                    _copy(theirs, ours)     # its maker said more about it since
            except OSError:
                continue                    # still arriving: the next look finds it
            here.append(rel)
        current[name] = {"masters": here}
    lists = lists_dir(output_dir)
    for name, listed in current.items():
        if read_json(lists / name) != listed:
            write_json(lists / name, listed)
    for stale in lists.glob("*.json") if lists.is_dir() else ():
        if stale.name not in current:
            stale.unlink(missing_ok=True)


def masters_waiting(folders: dict, output_dir: Path) -> frozenset:
    """What `bring_in_masters` would change here, without changing it: each
    master another cluster lists that has arrived in its folder and was not
    brought in, and each one brought in that its list names no longer
    (`(list, master, as it stands)`; a list that is gone, `(list, "",
    None)`). A master waits as its file stands, its size and time of
    change: one that showed at its full size before its bytes were there is
    not brought in by the first run that tries, and waits anew when its
    file has changed. Reads the lists and, for a master not here yet, its
    sidecar: nothing else."""
    from metadata.shared_masters import lists_dir
    from products.done_record import arrived
    from shared_output.folder import read_json

    def stands(path: Path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns
    lists = lists_dir(output_dir)
    waiting, named = set(), set()
    for name, root, rels in _others_lists(folders):
        named.add(name)
        here = set((read_json(lists / name) or {}).get("masters") or ())
        for rel in rels:
            try:
                if rel not in here and arrived(root / rel):
                    waiting.add((name, rel, stands(root / rel)))
            except OSError:
                pass                    # gone again: the next look
        waiting.update((name, rel, None) for rel in here - set(rels))
    for stale in lists.glob("*.json") if lists.is_dir() else ():
        if stale.name not in named:
            waiting.add((stale.name, "", None))
    return frozenset(waiting)


def finished_products(folders, known: frozenset = frozenset()) -> set[str]:
    """The finished images in `folders`, whoever made them: each one that
    has arrived (`done_record.arrived`), as its path. `known`: the ones
    found before, which are not read again."""
    from metadata.shared_masters import _IMAGE_SUFFIXES
    from products.done_record import arrived
    from shared_output.session import ROOT
    found = set()
    for root in folders:
        for path in Path(root).rglob("*"):
            if (path.suffix.lower() in _IMAGE_SUFFIXES and not path.name.startswith(".")
                    and path.relative_to(root).parts[0] != ROOT
                    and (str(path) in known or arrived(path))):
                found.add(str(path))
    return found
