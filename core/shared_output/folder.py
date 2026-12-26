"""A sharing folder: what collaborators exchange, and nothing else.

The folder is a plain synced directory (Dropbox, Syncthing, a NAS share): no
locks, no atomic create, and every cluster sees the others' changes late.
Three rules make that safe.

* ONE WRITER PER FILE. Every path carries the cluster that wrote it, so two
  clusters never write the same path and the sync tool never has a conflict
  to resolve (Maildir, git-annex). What a thing is, is read from all the
  files about it.
* A PRODUCT COUNTS ONLY WITH ITS RECORD. The record is written after the
  product and names its size and checksum; a half-synced file does not match
  and is simply not there yet.
* THE MANIFEST IS THE LAW. It names the versions this folder is made with
  and its RECIPE: the one pipeline, with its parameters, that everything in
  the folder is made by, the pipeline's code when it is not one AstroFlow
  ships, and the finishes published with it. An install that differs on a
  version reads the folder and writes nothing, so a mismatch cannot fill
  the folder with a second copy.
* ANYONE MAY SET A NEW MANIFEST. It is one file, which whoever sets the
  folder's recipe writes over. Two people who write it at the same moment
  leave what their sync tool makes of that: one of the two, or the file and
  a second copy beside it under another name. With a second copy the folder
  is used by nobody until someone sets the manifest once more, which
  removes the copies.

    manifest.json                           whoever set it last
    clusters/<cluster>.json                 "I am here" (shared_output.claims)
    products/<op>/<hash>/<cluster><ext>     a product, and beside it
    products/<op>/<hash>/<cluster>.json     its record
    claims/<subgraph>/<cluster>.json        shared_output.claims
    failures/<subgraph>/<cluster>.json
"""
from __future__ import annotations

import json
import os
import shutil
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


def same_person(a: str, b: str) -> bool:
    """People are their email addresses, compared the way mail is delivered."""
    return a.strip().lower() == b.strip().lower()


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
        """Names this exact manifest; claims and failures made under another are void."""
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


def checksum(path: Path) -> str:
    h = xxhash.xxh64()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


class SharedFolder:
    """One cluster's view of the folder at `root`. `cluster` is the head's id
    (`state.network_settings.cluster_id`): a home's computers work as one
    under Ray and write here as one. `clock` is this cluster's own; nothing
    here compares it with another cluster's."""

    def __init__(self, root: Path | str, cluster: str, install: Install,
                 clock: Callable[[], float] = time.time):
        assert cluster and "/" not in cluster and not cluster.startswith("."), cluster
        self.root = Path(root)
        self.cluster = cluster
        self.install = install
        self.clock = clock
        self._verified: dict[Path, tuple] = {}

    # ── the manifest ──────────────────────────────────────────────────────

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

    # ── products ──────────────────────────────────────────────────────────

    def _copies(self, op: str, call_hash: str) -> Path:
        return self.root / "products" / op / call_hash

    def publish(self, op: str, call_hash: str, src: Path | str) -> Path:
        """This cluster's copy of a product, then its record."""
        manifest = self._writable()
        src = Path(src)
        dest = self._copies(op, call_hash) / f"{self.cluster}{src.suffix}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
        write_json(dest.with_suffix(".json"), {
            "file": dest.name, "size": dest.stat().st_size, "checksum": checksum(dest),
            "cluster": self.cluster, "by": self.install.email,
            "published": self.clock(), "manifest": manifest.digest()})
        return dest

    def records(self, op: str, call_hash: str) -> list[dict]:
        """Every record of this product whose file is here and whole,
        the copy everyone uses first."""
        found = []
        for record_path in sorted(self._copies(op, call_hash).glob("*.json")):
            record = read_json(record_path)
            if record and self._whole(record_path.with_name(record["file"]), record):
                found.append(record)
        return sorted(found, key=lambda r: (r["published"], r["cluster"]))

    def find(self, op: str, call_hash: str) -> Path | None:
        """The copy everyone uses: the earliest published, which every
        cluster agrees on once it has seen the same records."""
        records = self.records(op, call_hash)
        return self._copies(op, call_hash) / records[0]["file"] if records else None

    def _whole(self, path: Path, record: dict) -> bool:
        try:
            stat = path.stat()
        except OSError:
            return False
        if stat.st_size != record["size"]:
            return False
        seen = (stat.st_size, stat.st_mtime_ns, record["checksum"])
        if self._verified.get(path) != seen:
            if checksum(path) != record["checksum"]:
                return False
            self._verified[path] = seen
        return True

    def retire_duplicate(self, op: str, call_hash: str) -> bool:
        """Remove this cluster's copy when another cluster's is the one in
        use. Each cluster deletes only what it wrote."""
        records = self.records(op, call_hash)
        if len(records) < 2 or records[0]["cluster"] == self.cluster:
            return False
        mine = [r for r in records if r["cluster"] == self.cluster]
        for record in mine:     # the record stays: it is the count of work done twice
            (self._copies(op, call_hash) / record["file"]).unlink(missing_ok=True)
        return bool(mine)

    def redundancy(self) -> tuple[int, int]:
        """(products made more than once, products): the share of work that
        was done twice, counted from the records."""
        made = [len({r["cluster"] for r in (read_json(p) for p in d.glob("*.json")) if r})
                for d in (self.root / "products").glob("*/*") if d.is_dir()]
        return sum(n > 1 for n in made), sum(n > 0 for n in made)
