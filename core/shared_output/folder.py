"""What the clusters of a sharing folder agree on: its manifest, and who may
write.

A sharing folder is a plain synced directory (Dropbox, Syncthing, a NAS
share): no locks, no atomic create, and every cluster sees the others'
changes late. `SharedFolder` is one cluster's view of the folder's
`_shared` directory (`shared_output.session.ROOT`), where the clusters keep
what they tell each other. The products lie beside it, each where it lies
in a cluster's own output folder (`shared_output.mirror`).

* THE MANIFEST IS THE LAW. It names the versions this folder is made with
  and its RECIPE: the one pipeline, with its parameters, that everything in
  the folder is made by, the pipeline's code when it is not one AstroFlow
  ships, and the finishes published with it. An install that differs on a
  version writes nothing to the folder (`read_only`), so a mismatch cannot
  fill it with products made another way.
* ANYONE MAY SET A NEW MANIFEST. It is one file, which whoever sets the
  folder's recipe writes over. Two people who write it at the same moment
  leave what their sync tool makes of that: one of the two, or the file and
  a second copy beside it under another name. With a second copy the folder
  is used by nobody until someone sets the manifest once more, which
  removes the copies.
* ONE WRITER FOR EVERY OTHER FILE IN `_shared`. What a cluster says for
  itself lies in files named after it, so two clusters never write the same
  path and the sync tool never has a conflict to resolve (Maildir,
  git-annex). What a thing is, is read from all the files about it. A sync
  tool that all the same met two versions of such a file keeps the second
  beside it under a name of its own making, which is no cluster's name and
  is not read (`by_cluster`).

    _shared/manifest.json                   whoever set it last
    _shared/clusters/<cluster>.json         "I am here" (shared_output.claims)
    _shared/claims/<unit>/<cluster>.json    shared_output.claims
    _shared/masters/<cluster>.json          the masters it lends (stacks.publish_shared)
    <step>/<call hash>.<ext>                a product; the sidecar beside it holds
                                            its record (products.done_record)
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import xxhash

MANIFEST = "manifest.json"


class ReadOnly(Exception):
    """This install may read the folder and not write to it; `reasons` say why."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class ManifestConflict(Exception):
    """The sync tool kept two manifests. A person chooses; the app never does."""


@dataclass(frozen=True)
class Install:
    """What this cluster would make products with."""
    email: str
    astroflow: str
    tools: dict = field(default_factory=dict)       # {"siril": "1.4.5", "bxt": "2.6.11", ...}
    pipelines: dict = field(default_factory=dict)   # {pipeline name: code hash}


@dataclass(frozen=True)
class Manifest:
    """What the folder is made with, as `by` set it at `made` (their clock:
    shown to people, compared with nothing)."""
    by: str
    astroflow: str
    tools: dict = field(default_factory=dict)
    pipelines: dict = field(default_factory=dict)   # {the recipe's pipeline: code hash}, when AstroFlow does not ship it
    # {"pipeline": name, "parameters": {changed parameter: value},
    #  "code": {"filename", "source"} for a pipeline AstroFlow does not ship,
    #  "finishes": [{"name", and "filename", "source" for one AstroFlow does not ship}]}
    recipe: dict = field(default_factory=dict)
    made: float = 0.0

    def digest(self) -> str:
        """Names this exact manifest; claims made under another are void."""
        return xxhash.xxh64(json.dumps(asdict(self), sort_keys=True)).hexdigest()

    def mismatches(self, install: Install) -> list[str]:
        """Every way `install` would make different products than the folder holds."""
        out = []
        if install.astroflow != self.astroflow:
            out.append(f"AstroFlow {install.astroflow} here, {self.astroflow} in the folder")
        for tool, version in sorted(self.tools.items()):
            have = install.tools.get(tool)
            if have != version:
                out.append(f"{tool} {have or 'not installed'} here, {version} in the folder")
        for name, code in sorted(self.pipelines.items()):
            have = install.pipelines.get(name)
            if have is None:
                out.append(f"pipeline {name!r} is not loaded here: accept the folder's recipe, then restart AstroFlow")
            elif have != code:
                out.append(f"pipeline {name!r} here differs from the folder's")
        return out


def write_json(path: Path, data: dict) -> None:
    """Whole or not at all on this cluster; the sync tool carries it from there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, sort_keys=True))
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    """None for a file that is absent or still arriving."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def by_cluster(folder: Path) -> dict[str, Path]:
    """`{cluster: its file}` for the files the clusters keep in `folder`,
    one each, under their own names. A cluster's name is letters and digits
    (`SharedFolder`); a second copy a sync tool left ("a (conflicted
    copy).json", "a.sync-conflict-20261230-101500-ABCDEFG.json", "a 2.json")
    is nobody's, and what it says is old."""
    return {path.stem: path for path in sorted(Path(folder).glob("*.json")) if path.stem.isalnum()}


class SharedFolder:
    """One cluster's view of the `_shared` directory at `root`. `cluster` is
    the head's id (`state.network_settings.cluster_id`): a home's computers
    work as one under Ray and write here as one. `clock` is this cluster's
    own; nothing here compares it with another cluster's. `awake` is the
    same clock less the time this computer slept, where the operating system
    keeps one (macOS, Linux): what `shared_output.claims` judges by whether
    another cluster is still at work."""

    def __init__(self, root: Path | str, cluster: str, install: Install,
                 clock: Callable[[], float] = time.time, awake: Callable[[], float] | None = None):
        assert cluster.isalnum(), cluster
        self.root = Path(root)
        self.cluster = cluster
        self.install = install
        self.clock = clock
        self.awake = awake or (time.monotonic if clock is time.time else clock)

    def manifests(self) -> list[Manifest]:
        """The folder's manifest and the copies of it the sync tool kept
        beside it: none in a new folder, one in a folder in use. A file
        that is still arriving does not read and is not counted yet."""
        found = {}
        for path in sorted(self.root.glob("manifest*.json")):
            try:
                manifest = Manifest(**read_json(path))
            except TypeError:
                continue
            found[manifest.digest()] = manifest
        return list(found.values())

    def manifest(self) -> Manifest | None:
        heads = self.manifests()
        if len(heads) > 1:
            raise ManifestConflict(" and ".join(f"one set by {m.by}" for m in heads))
        return heads[0] if heads else None

    def set_manifest(self, recipe: dict, pipelines: dict | None = None) -> Manifest:
        """Make the folder's manifest this install's versions and `recipe`,
        and remove the copies the sync tool kept beside the last one.
        `pipelines`: the code hash of the recipe's pipeline when it is not
        this install's to give (a recipe kept from another manifest)."""
        if pipelines is None:
            pipelines = {name: code for name, code in self.install.pipelines.items() if name == recipe["pipeline"]}
        manifest = Manifest(by=self.install.email, astroflow=self.install.astroflow, tools=self.install.tools,
                            pipelines=pipelines, recipe=recipe, made=self.clock())
        write_json(self.root / MANIFEST, asdict(manifest))
        for copy in self.root.glob("manifest*.json"):
            if copy.name != MANIFEST:
                copy.unlink(missing_ok=True)
        return manifest

    def read_only(self) -> list[str]:
        """Why this install writes nothing here; empty when it may."""
        try:
            manifest = self.manifest()
        except ManifestConflict as e:
            return [f"two manifests: {e}"]
        if manifest is None:
            return ["the folder has no manifest"]
        return manifest.mismatches(self.install)

    def _writable(self) -> Manifest:
        reasons = self.read_only()
        if reasons:
            raise ReadOnly(reasons)
        return self.manifest()
