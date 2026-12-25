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


def carry(final: Path, src_root: Path, dest_root: Path) -> bool:
    """Copy the finished product `final` (under `src_root`) to the same
    place under `dest_root`. Whether it is there afterwards."""
    from products.done_record import whole
    final = Path(final)
    there = Path(dest_root) / _within(final, src_root)
    if _here(there, final):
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
    """The sharing folders that do not have the product at `final` yet."""
    from file_io.sidecar import sidecar_path_for
    rel = _within(final, output_dir)
    return [] if rel is None else [f for f in folders if not sidecar_path_for(Path(f) / rel).exists()]


@ray.remote(num_cpus=0.1, resources={"diskcache": 0.001})
def send_out(folders: list, output_dir: str, final: str) -> None:
    """Copy a product this cluster finished into each of `folders`. Never
    fails the run: a folder that cannot be written is tried again by the
    next run that reaches the product."""
    for folder in folders:
        try:
            carry(Path(final), Path(output_dir), Path(folder))
        except OSError as e:
            print(f"### shared: {final} was not copied into {folder}: {e!r}")


def bring_in_masters(folders: dict, output_dir: Path) -> None:
    """Copy here the masters the other clusters stand behind in each of
    `folders` (`{folder: this cluster's view of it}`), and their lists
    with them, so that `metadata.shared_masters` reads other people's
    masters from this cluster's own output folder, which every computer of
    the cluster sees. A list that is gone from its folder goes from here;
    the masters it named stay, unread."""
    import xxhash
    from file_io.sidecar import sidecar_path_for
    from metadata.shared_masters import lists_dir
    from shared_output.folder import read_json, write_json
    output_dir = Path(output_dir)
    current: dict[str, dict] = {}
    for root, shared in folders.items():
        root = Path(root)
        tag = xxhash.xxh64(str(root)).hexdigest()[:8]
        for path in sorted(lists_dir(root).glob("*.json")):
            if path.name.startswith(".") or path.stem == shared.cluster:
                continue
            here = []
            for rel in (read_json(path) or {}).get("masters") or ():
                master = root / str(rel)
                if not master.resolve().is_relative_to(root.resolve()):
                    continue
                try:
                    if not carry(master, root, output_dir):
                        continue
                    theirs, ours = sidecar_path_for(master), sidecar_path_for(output_dir / str(rel))
                    if theirs.stat().st_mtime_ns > ours.stat().st_mtime_ns:
                        _copy(theirs, ours)     # its maker said more about it since
                except OSError:
                    continue                    # still arriving: the next look finds it
                here.append(str(rel))
            current[f"{tag}-{path.stem}.json"] = {"masters": here}
    lists = lists_dir(output_dir)
    for name, listed in current.items():
        if read_json(lists / name) != listed:
            write_json(lists / name, listed)
    for stale in lists.glob("*.json") if lists.is_dir() else ():
        if stale.name not in current:
            stale.unlink(missing_ok=True)
