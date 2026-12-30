"""This cluster's part in its sharing folders.

A SHARING FOLDER is a folder several people keep in step with a sync tool
(Dropbox, Syncthing, a NAS share) and point their AstroFlow at. It is made
with ONE RECIPE: a pipeline and its parameters, and the finishes published
with it, written into the folder's manifest (`shared_output.folder`). The
folder carries the code of a pipeline or finish AstroFlow does not ship.
Whoever makes the folder sets its first recipe; anyone in it may set the
next (`change`), and their cluster then removes from the folder what the
new recipe no longer makes (`shared_output.sweep`). Nobody's AstroFlow runs
code its person has not looked at: a folder is joined by accepting its
recipe (`accept`), which installs the code it carries as pasted code is
installed (`extension_safety`). A new recipe is taken up without asking by
an install that already has all of its code (`adopt`), and waits to be
accepted on every other.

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
from shared_output.folder import Install, Manifest, SharedFolder, by_cluster
from shared_output.turns import Turns

ROOT = "_shared"

# How long a claim waits before it counts: longer than the folder takes to
# carry a small file to the other clusters.
SETTLE_S = 60.0
# How often a cluster at work says it is, in its presence file and in each of
# its claims. Every beat is a small file for the folder's sync tool to carry.
BEAT_S = 600.0
# A cluster whose beat has not moved for this long has stopped: two beats
# missed, and time for the folder to have carried one.
STALE_S = 1500.0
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


@lru_cache(maxsize=1)
def _installed_now() -> tuple:
    from pipelines.registry import pipeline_listing
    return tuple(sorted((row["name"], row["hash"]) for row in pipeline_listing()
                        if row["loaded"] and row["origin"] != "built-in"))


def install() -> Install:
    """`pipelines`: the code of each pipeline AstroFlow does not ship, as
    this process loaded it when it started."""
    from context import local_context as context
    from state.code_version import cluster_version
    return Install(email=context.sharing_email or "",
                   astroflow=cluster_version(),
                   tools=_tools(),
                   pipelines=dict(_installed_now()))


def roots() -> list[Path]:
    """The sharing folders this cluster takes part in, as the user gave them."""
    from context import local_context as context
    return [Path(p) for p in (context.sharing_folders or [])]


def view(root: Path | str) -> SharedFolder:
    """This cluster's view of the sharing folder at `root`."""
    from state.network_settings import cluster_id
    return SharedFolder(Path(root) / ROOT, cluster_id(), install())


def _accepted() -> dict:
    """`{folder: {"digest", "carted_as", "sweep"}}`: the manifest this
    install took up in each folder, the name its recipe is carted under,
    and whether this install set that recipe and still owes the folder its
    sweep (`shared_output.sweep`)."""
    from context import local_context as context
    return dict(context.sharing_accepted or {})


def refusal(root: Path | str) -> list[str]:
    """Why this cluster neither reads nor writes the sharing folder at
    `root`; empty when it does both."""
    shared = view(root)
    if not shared.install.email:
        return ["give your email address to join this folder"]
    reasons = shared.read_only()
    if not reasons:
        manifest = shared.manifest()
        if _accepted().get(str(root), {}).get("digest") != manifest.digest():
            if str(root) in _accepted() and _all_here(manifest):
                return [f"{manifest.by} set a new recipe for it: this AstroFlow takes it up when it next looks"]
            return [f"{manifest.by} set a new recipe for it: look at it and accept it"]
    return reasons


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


def withdraw() -> None:
    """Remove every claim this cluster holds in its sharing folders. A run
    withdraws its own as it ends; one that ended by raising did not, and the
    others would wait out `STALE_S` for work nobody is doing."""
    for shared in folders().values():
        for claim in (shared.root / "claims").glob(f"*/{shared.cluster}.json"):
            claim.unlink(missing_ok=True)
            try:
                claim.parent.rmdir()        # the last claim gone, so is its folder
            except OSError:
                pass


#: What this process has seen of each sharing folder's claims, kept from run
#: to run. A cluster that stopped is known by its beat standing still, and
#: only something that outlives a run can have seen it stand still: a run
#: that looks at a leftover claim for the first time finds it as fresh as a
#: live one.
_claims: dict[Path, Claims] = {}


def turns() -> dict[Path, Turns]:
    """A run's `Turns` in each sharing folder, over the folder's `Claims`
    as this process has watched them since it first looked."""
    out = {}
    for root, shared in folders().items():
        seen = _claims.get(root)
        if seen is None or (seen.folder.cluster, seen.folder.install) != (shared.cluster, shared.install):
            seen = _claims[root] = Claims(shared, SETTLE_S, STALE_S, STUCK_S)
        seen.settle_s, seen.stale_s, seen.stuck_s = SETTLE_S, STALE_S, STUCK_S
        out[root] = Turns(seen, BEAT_S)
    return out


# ── the recipe: set, looked at, accepted ─────────────────────────────────

KINDS = {"pipelines": "pipeline", "finishes": "finish"}


def _listing(kind: str) -> list[dict]:
    if kind == "pipelines":
        from pipelines.registry import pipeline_listing
        return pipeline_listing()
    from finishes.registry import discover_finishes, finish_listing
    discover_finishes()
    return finish_listing()


def _carried(kind: str, name: str) -> dict:
    """What a manifest says of the pipeline or finish `name`: its name, and
    for one AstroFlow does not ship, its file."""
    row = next((r for r in _listing(kind) if r["name"] == name and r["loaded"]), None)
    if row is None:
        raise ValueError(f"no {KINDS[kind]} named {name!r} is loaded here")
    if row["origin"] == "built-in":
        return {"name": name}
    head, _, tail = row["location"].rpartition(":")
    path = Path(head if tail.isdigit() else row["location"])
    return {"name": name, "filename": path.name, "source": path.read_text(encoding="utf-8")}


def _recipe(pipeline: str, parameters: dict | None, finishes) -> dict:
    code = _carried("pipelines", pipeline)
    return {"pipeline": pipeline, "parameters": dict(parameters or {}),
            **({"code": {"filename": code["filename"], "source": code["source"]}} if "source" in code else {}),
            "finishes": [_carried("finishes", name) for name in finishes or ()]}


def _files(manifest: Manifest) -> list[tuple[str, dict]]:
    """`(kind, {"name", "filename", "source"})` for each file the manifest carries."""
    recipe = manifest.recipe
    code = [("pipelines", {"name": recipe["pipeline"], **recipe["code"]})] if recipe.get("code") else []
    return code + [("finishes", f) for f in recipe.get("finishes") or () if "source" in f]


def _home(kind: str, filename: str) -> Path:
    """Where a carried file is installed. Its name came out of a shared
    folder: it is taken as a bare file name, and one the registries would
    not load is refused."""
    name = Path(str(filename)).name
    if not name.endswith(".py") or name.startswith(("_", ".", "test_")) or not name[:-3].replace("_", "a").isalnum():
        raise ValueError(f"{filename!r} is not a name a {KINDS[kind]} file can have")
    return Path.home() / "AstroFlow" / kind / name


def look(root: Path | str) -> dict:
    """The manifest of the folder at `root`, joined or not, for a person to
    read before accepting it: who set it, the recipe, and every file it
    carries with what that file reaches for beyond AstroFlow and whether it
    would replace a file of theirs. `choices` instead, when two manifests
    stand and someone has to keep one."""
    import extension_safety
    shared = view(root)
    heads = shared.manifests()

    def shown(manifest: Manifest) -> dict:
        recipe, files = manifest.recipe, []
        for kind, item in _files(manifest):
            verdict, path = extension_safety.classify(item["source"]), _home(kind, item["filename"])
            mine = path.read_text(encoding="utf-8", errors="replace") if path.exists() else None
            files.append({"kind": KINDS[kind], "name": item["name"], "filename": path.name, "source": item["source"],
                          "reaches": list(verdict.reaches), "parse_error": verdict.error,
                          "yours": "absent" if mine is None else "same" if mine == item["source"] else "differs"})
        return {"digest": manifest.digest(), "by": manifest.by, "made": manifest.made,
                "astroflow": manifest.astroflow, "tools": manifest.tools,
                "pipeline": recipe["pipeline"], "parameters": recipe.get("parameters") or {},
                "finishes": [f["name"] for f in recipe.get("finishes") or ()],
                "files": files, "differs_here": manifest.mismatches(shared.install)}

    if len(heads) > 1:
        return {"path": str(root), "choices": [shown(m) for m in heads]}
    if not heads:
        return {"path": str(root), "new": True}
    return {"path": str(root), **shown(heads[0]),
            "accepted": _accepted().get(str(root), {}).get("digest") == heads[0].digest()}


def _take_up(root: Path, manifest: Manifest, sweep: bool = False) -> None:
    """This install takes `manifest` up: install the files it carries,
    allow what they reach for, and move what is carted into the folder from
    the recipe it was built under to this one. `sweep`: this install set
    it, and owes the folder its sweep."""
    import extension_safety
    from context import local_context as context
    from pipelines import presets
    for kind, item in _files(manifest):
        path = _home(kind, item["filename"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="replace") != item["source"]:
            path.write_text(item["source"], encoding="utf-8")
        verdict = extension_safety.classify(item["source"])
        if verdict.reaches:
            extension_safety.set_allowed(verdict.hash, True)
    pipeline, changed = manifest.recipe["pipeline"], manifest.recipe.get("parameters") or {}
    name = presets.name_of(pipeline, changed)
    accepted = _accepted()
    before = accepted.get(str(root), {}).get("carted_as")
    accepted[str(root)] = {"digest": manifest.digest(), "carted_as": name, **({"sweep": True} if sweep else {})}
    context.sharing_accepted = accepted
    if before in (None, name):
        return
    elsewhere = {(*entry, before) for folder, record in accepted.items() if folder != str(root)
                 and record["carted_as"] == before for entry in carted(folder)}
    moved = [(*entry, before) for entry in carted(root)]
    basket = [tuple(e) for e in (context.shopping_cart or []) if tuple(e) not in moved or tuple(e) in elsewhere]
    basket += [(*entry, name) for entry in carted(root) if (*entry, name) not in basket]
    context.shopping_cart = basket
    record = {name: {"pipeline": pipeline, "parameters": changed}} if changed else {}
    context.pipeline_presets = presets.in_use({**presets.stored(), **record}, basket)


def add(root: Path | str, email: str, pipeline: str | None = None, parameters: dict | None = None,
        finishes=(), accept: str | None = None) -> None:
    """Take part in the sharing folder at `root` as `email`. A folder that
    has a manifest is joined by accepting it: `accept` is the digest of the
    manifest the person looked at (`look`). One that has none is made, with
    `pipeline`, its changed `parameters` and `finishes` as its recipe."""
    from context import local_context as context
    root = Path(root)
    context.sharing_email = email.strip()
    shared = view(root)
    current = shared.manifest()
    if current is None:
        if not pipeline:
            raise ValueError("this folder is new: choose the pipeline everything in it is made with")
        root.mkdir(parents=True, exist_ok=True)
        current = shared.set_manifest(_recipe(pipeline, parameters, finishes))
    elif accept != current.digest():
        raise ValueError("this folder has a recipe: look at it and accept it to join")
    _take_up(root, current)
    if root not in roots():
        context.sharing_folders = [*(str(r) for r in roots()), str(root)]


def change(root: Path | str, pipeline: str | None = None, parameters: dict | None = None, finishes=None,
           keep: str | None = None) -> None:
    """Set the recipe of the folder at `root`, which anyone in it may do:
    `pipeline`, its changed `parameters` and `finishes`, with this install's
    versions. With no pipeline the recipe stays and only the versions move
    to this install's. `keep`: the digest of one of two standing manifests,
    whose recipe is set again as it is, which settles the two. At the end
    of its next run this cluster removes from the folder what the recipe
    no longer makes."""
    root = Path(root)
    shared = view(root)
    if root not in roots() or not shared.install.email:
        raise ValueError("join the folder first")
    heads = shared.manifests()
    if keep is not None:
        kept = next((m for m in heads if m.digest() == keep), None)
        if kept is None:
            raise ValueError("that recipe is no longer one of the folder's")
        manifest = shared.set_manifest(kept.recipe, kept.pipelines)
    elif pipeline:
        manifest = shared.set_manifest(_recipe(pipeline, parameters, finishes))
    elif len(heads) == 1:
        manifest = shared.set_manifest(heads[0].recipe, heads[0].pipelines)
    else:
        raise ValueError("choose the recipe to set")
    _take_up(root, manifest, sweep=True)


def accept(root: Path | str, digest: str) -> None:
    """Take up the recipe of a folder this install is in, as its person
    looked at it (`look`): `digest` names the manifest they saw."""
    root = Path(root)
    manifest = view(root).manifest()
    if manifest is None or manifest.digest() != digest:
        raise ValueError("the folder's recipe changed while you were looking: look at it once more")
    _take_up(root, manifest)


def _all_here(manifest: Manifest) -> bool:
    """Whether this install has nothing to show its person about
    `manifest`: every file it carries is installed here as it is there, and
    allowed to load."""
    import extension_safety
    for kind, item in _files(manifest):
        path = _home(kind, item["filename"])
        if not (path.exists() and path.read_text(encoding="utf-8", errors="replace") == item["source"]
                and extension_safety.may_load(path)[1]):
            return False
    return True


def adopt() -> list[Path]:
    """Take up, without asking, the new recipe of each folder this install
    is in when it already has all of the recipe's code (`_all_here`) and
    the versions the folder is made with. The folders that were."""
    out = []
    for root in roots():
        shared = view(root)
        try:
            manifest = shared.manifest()
        except Exception:
            continue
        mine = _accepted().get(str(root))
        if (manifest is None or mine is None or mine["digest"] == manifest.digest() or not shared.install.email
                or shared.read_only() or not _all_here(manifest)):
            continue
        _take_up(root, manifest)
        out.append(root)
        print(f"### shared: took up the new recipe {manifest.by} set for {root}")
    return out


def sweep_owed(root: Path | str) -> bool:
    return bool(_accepted().get(str(root), {}).get("sweep"))


def swept(root: Path | str) -> None:
    from context import local_context as context
    accepted = _accepted()
    accepted[str(root)] = {k: v for k, v in accepted[str(root)].items() if k != "sweep"}
    context.sharing_accepted = accepted


def leave(root: Path | str) -> None:
    """Stop taking part in the folder at `root`. The folder and everything in
    it stay; what was carted into it leaves the cart."""
    from context import local_context as context
    root = Path(root)
    for object_type, object_id in carted(root):
        uncart(root, object_type, object_id)
    context.sharing_folders = [str(r) for r in roots() if r != root]
    lend_anyway(False, folder=root)
    context.sharing_accepted = {folder: record for folder, record in _accepted().items() if folder != str(root)}


# ── what is carted into which folder ─────────────────────────────────────

def lent_anyway() -> tuple[set[str], set[str]]:
    """What this person lends whatever the share check says
    (`metadata.share_gate`), as `(folders, stacks)`: everything carted into
    one of those folders, and those stacks' masters wherever they are
    carted. The check is a verdict with its reasons, shown on the Folders
    page; whether a master it holds back goes out all the same is the
    person's to decide."""
    from context import local_context as context
    chosen = context.sharing_lent_anyway or {}
    return set(chosen.get("folders") or ()), set(chosen.get("stacks") or ())


def lend_anyway(lend: bool, *, folder: Path | str | None = None, stack: str | None = None) -> None:
    """Start or stop lending, whatever the share check says, everything
    carted into `folder` or the master of `stack`."""
    from context import local_context as context
    folders, stacks = lent_anyway()
    for chosen, name in ((folders, str(folder) if folder is not None else None), (stacks, stack)):
        if name is not None:
            (chosen.add if lend else chosen.discard)(name)
    context.sharing_lent_anyway = {"folders": sorted(folders), "stacks": sorted(stacks)}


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
    reasons = refusal(root)
    if reasons:
        raise ValueError(f"this folder is not in use: {reasons[0]}")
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
    name = _accepted().get(str(root), {}).get("carted_as")
    if name is None:
        return False
    entry = (object_type, object_id, name)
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
        name = _accepted().get(folder, {}).get("carted_as")
        held = [tuple(e) for e in held if (*e, name) not in gone]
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


def people() -> dict[str, str]:
    """`{cluster: the email address of its person}` for the clusters that
    have been at work in this cluster's sharing folders (`Claims.here`)."""
    from shared_output.folder import read_json
    out = {}
    for root in roots():
        for cluster, path in by_cluster(root / ROOT / "clusters").items():
            email = (read_json(path) or {}).get("email")
            if email:
                out[cluster] = email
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
            "by": manifest.by if manifest else None,
            "made": manifest.made if manifest else None,
            "digest": manifest.digest() if manifest else None,
            "recipe": ({"pipeline": manifest.recipe["pipeline"], "parameters": manifest.recipe.get("parameters") or {},
                        "finishes": [f["name"] for f in manifest.recipe.get("finishes") or ()]}
                       if manifest else None),
            "carted_as": found[0] if found else None,
            "accepted": bool(manifest) and _accepted().get(str(root), {}).get("digest") == manifest.digest(),
            "choices": len(shared.manifests()) if manifest is None else 0,
            "refusal": refusal(root),
            "clusters": sorted(by_cluster(shared.root / "clusters")),
            "cart": [list(e) for e in carted(root)],
        })
    return {"email": context.sharing_email or "", "folders": rows}
