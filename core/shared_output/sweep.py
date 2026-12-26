"""What a new recipe leaves behind in a sharing folder.

A folder's recipe may be set anew by anyone in it (`shared_output.session`).
The products the old recipe made and the new one does not are then nobody's.
The cluster that set the recipe removes them, whoever made them, once: at
the end of its next run, when everything it carted into the folder is traced
under the new recipe. It keeps every product those traces reach and removes
every other product in the folder.

Two things it cannot trace it treats differently.

* The masters the other clusters list (`stacks.publish_shared`) are inputs
  to this cluster's traces, not products of them, and their makers alone
  know whether the new recipe makes them the same way. Every listed master
  stays. One the new recipe makes differently is listed no longer once its
  maker takes the recipe up, and then lies in the folder unread.
* Any other product another cluster reaches under the new recipe and this
  one does not (an object only they carted) goes. Everything in a sharing
  folder is a copy of a product in some cluster's own output folder, so
  the cluster that has it sends it again on its next run.

Only AstroFlow's products are ever removed: a file with an AstroFlow sidecar
beside it, with its sidecar and its tile pyramid. Nothing under `_shared`,
nothing whose name starts with a dot, and nothing else a person or their
sync tool put in the folder.
"""
from __future__ import annotations

from pathlib import Path

from shared_output.folder import read_json


def reached(root: Path, output_dir: Path) -> set[str] | None:
    """Where in the folder at `root` everything lies that this cluster's
    cart reaches there; None when an entry has no trace, and the list would
    fall short."""
    from dependency_graph.trace_paths import _read_tap_snapshot
    from shared_output import session
    from shared_output.mirror import _within
    name = session._accepted()[str(root)]["carted_as"]
    out: set[str] = set()
    for object_type, object_id in session.carted(root):
        traced = _read_tap_snapshot((object_type, object_id, name))
        if traced is None:
            return None
        for entry in traced:
            rel = _within(entry["path"], output_dir) if entry.get("path") else None
            if rel is not None:
                out.add(rel.as_posix())
    return out


def products(root: Path) -> list[str]:
    """Where every AstroFlow product in the folder at `root` lies."""
    from shared_output.session import ROOT
    root, out = Path(root), []
    for sidecar in root.rglob("*.json"):
        rel = sidecar.relative_to(root)
        if rel.parts[0] == ROOT or any(part.startswith(".") for part in rel.parts):
            continue
        if "astroflow" in (read_json(sidecar) or {}):
            out.append(rel.with_suffix("").as_posix())
    return sorted(out)


def listed(root: Path) -> set[str]:
    """Where every master lies that a cluster lists in the folder at `root`."""
    from metadata.shared_masters import lists_dir
    return {str(rel) for path in lists_dir(Path(root)).glob("*.json") if not path.name.startswith(".")
            for rel in (read_json(path) or {}).get("masters") or ()}


def sweep(root: Path, keep: set[str]) -> list[str]:
    """Remove every product in the folder at `root` that is not in `keep`.
    What was removed."""
    from shared_output.mirror import _parts
    removed = []
    for rel in products(root):
        if rel in keep:
            continue
        final = Path(root) / rel
        for part in _parts(final):
            part.unlink(missing_ok=True)
        try:
            final.parent.rmdir()        # a step nothing is left of
        except OSError:
            pass
        removed.append(rel)
    return removed


def sweep_sharing_folders() -> None:
    """At the end of a run, on the head: sweep each folder whose recipe this
    cluster set and has not swept for yet. Never fails the run: a folder
    that cannot be read is swept by a later one."""
    from context import local_context
    from shared_output import session
    for root, shared in session.folders().items():
        if not session.sweep_owed(root):
            continue
        try:
            keep = reached(root, Path(local_context.output_dir))
            if keep is None:
                continue                # not everything is traced yet: the next run
            removed = sweep(root, keep | listed(root))
            session.swept(root)
        except Exception as e:
            print(f"### shared: {root} was not swept: {e!r}")
            continue
        print(f"### shared: the new recipe of {root} no longer makes {len(removed)} products; they were removed")
