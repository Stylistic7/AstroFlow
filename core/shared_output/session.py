"""This cluster's part in its sharing folders.

A SHARING FOLDER is a folder several people keep in step with a sync tool
(Dropbox, Syncthing, a NAS share) and point their AstroFlow at. It is made
with ONE RECIPE: a pipeline and its parameters, written into the folder's
manifest (`shared_output.folder`) by the person who made the folder, who
owns it. Everyone else joins by giving their email address, and works with
the owner's recipe and versions.

A person carts an object INTO a sharing folder. It is then built under the
folder's recipe like anything else in the cart, in this cluster's own output
folder, where it shares every step it can with the other pipelines the
object is carted under. What the folder adds:

* what this cluster finishes for the object is copied into the folder, and
  what another cluster finished is copied out of it instead of being made
  again (`shared_output.mirror`);
* the clusters take turns at what nobody has made yet (`shared_output.turns`);
* each cluster lists the masters it stands behind, and reads the others'
  (`stacks.publish_shared`, `metadata.shared_masters`).

The folder need only be reachable from the head: the head alone reads and
writes it. With no sharing folders none of this costs anything.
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


def roots() -> list[Path]:
    """The sharing folders this cluster takes part in, as the user gave them."""
    from context import local_context as context
    return [Path(p) for p in (context.sharing_folders or [])]


def view(root: Path | str) -> SharedFolder:
    """This cluster's view of the sharing folder at `root`."""
    from state.network_settings import cluster_id
    return SharedFolder(Path(root) / ROOT, cluster_id(), install())


def refusal(root: Path | str) -> list[str]:
    """Why this cluster neither reads nor writes the sharing folder at
    `root`; empty when it does both."""
    shared = view(root)
    if not shared.install.email:
        return ["give your email address to join this folder"]
    return shared.read_only()


def folders() -> dict[Path, SharedFolder]:
    """The sharing folders this cluster works in: joined, and made with the
    versions this install has."""
    return {root: view(root) for root in roots() if not refusal(root)}


def recipe(root: Path | str) -> tuple[str, dict] | None:
    """`(the name the folder's recipe is carted under, its record)`: the
    pipeline's own name and None for a recipe that changes no parameter, a
    variant's otherwise (`pipelines.presets`). None when the folder has no
    manifest to read."""
    from pipelines import presets
    try:
        manifest = view(root).manifest()
    except Exception:
        return None
    if manifest is None or not manifest.recipe:
        return None
    pipeline, changed = manifest.recipe["pipeline"], manifest.recipe.get("parameters") or {}
    return presets.name_of(pipeline, changed), ({"pipeline": pipeline, "parameters": changed} if changed else None)


def turns() -> dict[Path, Turns]:
    return {root: Turns(Claims(shared, SETTLE_S, STALE_S, STUCK_S)) for root, shared in folders().items()}


def add(root: Path | str, email: str, pipeline: str | None = None, parameters: dict | None = None) -> None:
    """Take part in the sharing folder at `root` as `email`. A folder that
    has a manifest is joined as it is. One that has none is made, with
    `pipeline` and its changed `parameters` as its recipe, and is this
    person's. Its owner adding it again brings its versions up to this
    install, which voids the claims made under the old ones."""
    from context import local_context as context
    root = Path(root)
    context.sharing_email = email.strip()
    shared = view(root)
    current = shared.manifest()
    here = shared.install
    if current is None:
        if not pipeline:
            raise ValueError("this folder is new: choose the pipeline everything in it is made with")
        root.mkdir(parents=True, exist_ok=True)
        shared.write_manifest(Manifest(owner=here.email, astroflow=here.astroflow, tools=here.tools,
                                       recipe={"pipeline": pipeline, "parameters": dict(parameters or {})}))
    elif same_person(current.owner, here.email) and current.mismatches(here):
        shared.write_manifest(Manifest(owner=here.email, astroflow=here.astroflow, tools=here.tools,
                                       recipe=current.recipe, serial=current.serial + 1))
    if root not in roots():
        context.sharing_folders = [*(str(r) for r in roots()), str(root)]


def leave(root: Path | str) -> None:
    """Stop taking part in the folder at `root`. The folder and everything in
    it stay; what was carted into it leaves the cart."""
    from context import local_context as context
    root = Path(root)
    for object_type, object_id in carted(root):
        uncart(root, object_type, object_id)
    context.sharing_folders = [str(r) for r in roots() if r != root]


# ── what is carted into which folder ─────────────────────────────────────

def carted(root: Path | str) -> list[tuple[str, str]]:
    from context import local_context as context
    return [tuple(e) for e in (context.shared_cart or {}).get(str(root), [])]


def cart(root: Path | str, object_type: str, object_id: str) -> bool:
    """Cart an object into the folder at `root`: it is built under the
    folder's recipe. Whether the cart changed."""
    from context import local_context as context
    from pipelines import presets
    found = recipe(root)
    if found is None:
        raise ValueError("this folder's recipe has not arrived yet")
    name, record = found
    if record is not None:
        context.pipeline_presets = {**presets.stored(), name: record}
    held = carted(root)
    if (object_type, object_id) not in held:
        context.shared_cart = {**(context.shared_cart or {}), str(root): [*held, (object_type, object_id)]}
    entry = (object_type, object_id, name)
    basket = [tuple(e) for e in (context.shopping_cart or [])]
    if entry in basket:
        return False
    context.shopping_cart = basket + [entry]
    return True


def uncart(root: Path | str, object_type: str, object_id: str) -> bool:
    """Take an object out of the folder at `root`, and out of the cart under
    the folder's recipe unless another folder with that recipe still holds
    it. Whether the cart changed."""
    from context import local_context as context
    from pipelines import presets
    root = Path(root)
    kept = {**(context.shared_cart or {}),
            str(root): [e for e in carted(root) if e != (object_type, object_id)]}
    context.shared_cart = {folder: entries for folder, entries in kept.items() if entries}
    found = recipe(root)
    if found is None:
        return False
    entry = (object_type, object_id, found[0])
    if entry in membership():
        return False
    basket = [tuple(e) for e in (context.shopping_cart or [])]
    if entry not in basket:
        return False
    context.shopping_cart = [e for e in basket if e != entry]
    context.pipeline_presets = presets.in_use(presets.stored(), context.shopping_cart)
    return True


def forget(entries) -> None:
    """Cart entries were removed by their pipeline: the folders that held
    them under that recipe hold them no longer."""
    from context import local_context as context
    gone = {tuple(e) for e in entries}
    kept = {}
    for folder, held in (context.shared_cart or {}).items():
        found = recipe(folder)
        held = [tuple(e) for e in held if found is None or (*e, found[0]) not in gone]
        if held:
            kept[folder] = held
    if kept != {f: [tuple(e) for e in h] for f, h in (context.shared_cart or {}).items()}:
        context.shared_cart = kept


def membership() -> dict[tuple, list[Path]]:
    """`{cart entry: the sharing folders it is carted into}`, over the
    folders this cluster works in."""
    out: dict[tuple, list[Path]] = {}
    for root in folders():
        found = recipe(root)
        for object_type, object_id in carted(root) if found else ():
            out.setdefault((object_type, object_id, found[0]), []).append(root)
    return out


def status() -> dict:
    """What the Folders page and the cart show about the sharing folders."""
    from context import local_context as context
    rows = []
    for root in roots():
        shared = view(root)
        try:
            manifest = shared.manifest()
        except Exception:
            manifest = None
        found = recipe(root)
        rows.append({
            "path": str(root),
            "owner": manifest.owner if manifest else None,
            "recipe": manifest.recipe if manifest else None,
            "carted_as": found[0] if found else None,
            "refusal": refusal(root),
            "clusters": sorted(p.stem for p in (shared.root / "clusters").glob("*.json")),
            "cart": [list(e) for e in carted(root)],
        })
    return {"email": context.sharing_email or "", "folders": rows}
