"""This cluster's part in a shared output folder.

An output folder is shared once it holds a manifest (`shared_output.folder`),
kept with the claims in one folder of its own inside it (`ROOT`). The
person who shares the folder writes the manifest and owns it; everyone else
who points an AstroFlow at the folder joins by giving their email address.

A folder that is not shared costs nothing: `turns()` is None and the graph
executor asks no one.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from shared_output.claims import Claims
from shared_output.folder import Install, Manifest, SharedFolder, same_person
from shared_output.turns import Turns

ROOT = "_shared"

# How long a claim waits before it counts: longer than the folder takes to
# carry a small file to the other clusters.
SETTLE_S = 60.0
# A cluster whose beat has not moved for this long has stopped.
STALE_S = 600.0
# A cluster that finishes nothing at all for this long is stuck.
STUCK_S = 6 * 3600.0
# How long after a run that left work to other clusters the next run starts,
# to pick up what they finished and take over what they dropped.
LOOK_AGAIN_S = 300.0


@lru_cache(maxsize=1)
def _tools_now() -> tuple:
    import third_party_tools
    found = {}
    for key in ("siril", "rc-astro"):
        try:
            trial = third_party_tools.check(key)
        except KeyError:
            continue
        if trial["ok"]:
            found[key] = trial["detail"].split(";")[0]
    return tuple(sorted(found.items()))


def _tools() -> dict:
    """The tools whose version shapes the pixels and is in no key, as this
    process found them when it first looked."""
    return dict(_tools_now())


def install() -> Install:
    from base_path import get_base_path
    from context import local_context as context
    from state.code_version import head_cluster_version
    return Install(email=context.sharing_email or "",
                   astroflow=head_cluster_version(Path(get_base_path()), False),
                   tools=_tools())


def folder() -> SharedFolder | None:
    """This cluster's view of the shared folder, or None when the output
    folder is not shared."""
    from context import local_context as context
    from state.network_settings import cluster_id
    if context.output_dir is None:
        return None
    root = Path(context.output_dir) / ROOT
    if not any(root.glob("manifest*.json")):
        return None
    return SharedFolder(root, cluster_id(), install())


def refusal() -> list[str]:
    """Why this cluster must not write to its output folder; empty when it
    may (always, for a folder that is not shared)."""
    shared = folder()
    if shared is None:
        return []
    if not shared.install.email:
        return ["this output folder is shared: give your email address to join it"]
    return shared.read_only()


def turns() -> Turns | None:
    shared = folder()
    return None if shared is None else Turns(Claims(shared, SETTLE_S, STALE_S, STUCK_S))


def share(email: str) -> Manifest:
    """Take part in the output folder as `email`. The first to do so makes
    the folder a shared one and owns it. Anyone after joins what the owner
    set. The owner asking again brings the manifest up to this install,
    which voids the claims made under the old one."""
    from context import local_context as context
    from state.network_settings import cluster_id
    context.sharing_email = email.strip()
    here = install()
    shared = SharedFolder(Path(context.output_dir) / ROOT, cluster_id(), here)
    current = shared.manifest()
    if current is not None and (not same_person(current.owner, here.email) or not current.mismatches(here)):
        return current
    manifest = Manifest(owner=here.email, astroflow=here.astroflow, tools=here.tools,
                        serial=1 if current is None else current.serial + 1)
    shared.write_manifest(manifest)
    return manifest


def status() -> dict:
    """What the Folders page shows about sharing the output folder."""
    from context import local_context as context
    shared = folder()
    manifest = shared.manifest() if shared is not None and len(list(shared.root.glob("manifest*.json"))) == 1 else None
    return {
        "email": context.sharing_email or "",
        "shared": shared is not None,
        "owner": manifest.owner if manifest else None,
        "refusal": refusal(),
        "clusters": sorted(p.stem for p in (shared.root / "clusters").glob("*.json")) if shared else [],
    }
