"""A product is finished when its record says so.

The output folder may be one that several people share through a sync tool
or a network drive, and such a folder shows files while they are still
arriving. So the step that publishes a product writes, into the product's
sidecar, the size and checksum of the file it published. A file counts as a
finished product only when that record is there and matches.

That record is also what lets a cluster use work it did not do. A step whose
product is already in the folder, whole, is not run: the product is adopted
(`cache.cached_decorator`), whoever made it. The file is named by the hash
of the call that makes it, so a whole file under that name is that call's
result.

Files made before records existed carry none and are never adopted; the
cluster that made them knows them through its own cache, as before.
"""
from __future__ import annotations

from pathlib import Path

import xxhash

SECTION = "product"


def checksum(path: Path) -> str:
    h = xxhash.xxh64()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def record_of(payload: Path, call_hash: str, beside: Path | None = None) -> dict:
    """The record for the file at `payload`, about to be published as the
    product of `call_hash`. `beside`: a second file published with it (the
    tile pyramid of a product that is not its own pyramid)."""
    record = {"call": call_hash, "size": payload.stat().st_size, "checksum": checksum(payload)}
    if beside is not None and beside.exists():
        record["beside"] = {"name": beside.name, "size": beside.stat().st_size}
    return record


def _recorded(path: Path) -> dict | None:
    """The record of the product at `path`, when the file and what was
    published beside it are here at their recorded sizes."""
    from file_io.sidecar import get_section
    try:
        record = get_section(path, SECTION)
        if not isinstance(record, dict) or record.get("call") != path.name.split(".")[0]:
            return None
        if path.stat().st_size != record["size"]:
            return None
        beside = record.get("beside")
        if beside and (path.with_name(beside["name"]).stat().st_size != beside["size"]):
            return None
        return record
    except (OSError, ValueError, KeyError):
        return None         # absent, or still arriving


def recorded_checksum(path: Path) -> str | None:
    """The checksum the record of the product at `path` names, whatever
    lies at `path` now; None without a record. Two clusters' copies of one
    product are told apart by it (`shared_output.mirror.settle`)."""
    from file_io.sidecar import get_section
    try:
        record = get_section(Path(path), SECTION)
    except (OSError, ValueError, KeyError):
        return None
    return record.get("checksum") if isinstance(record, dict) else None


def arrived(path: Path) -> bool:
    """Whether the product at `path` looks finished without reading it:
    recorded, and all here by size. Cheap enough to ask every few seconds;
    `whole` is what anything that uses the bytes asks."""
    return _recorded(Path(path)) is not None


def whole(path: Path) -> bool:
    """Whether `path` is a finished product: recorded, all here, and the
    bytes its publisher wrote."""
    path = Path(path)
    record = _recorded(path)
    try:
        return record is not None and checksum(path) == record["checksum"]
    except (OSError, KeyError):
        return False


def sign(path: Path, cluster: str) -> None:
    """Note in the record of the product at `path` that `cluster` made it,
    unless it says who did. Done by the head as the product leaves for a
    sharing folder: the step that published it ran on some computer of the
    cluster and does not know the cluster's name."""
    from file_io.sidecar import update_sidecar

    def note(root):
        record = root["astroflow"].get(SECTION)
        if isinstance(record, dict):
            record.setdefault("by", cluster)
    if made_by(path) is None:
        update_sidecar(Path(path), note)


def made_by(path: Path) -> str | None:
    """The cluster that made the product at `path`, when its record says."""
    from file_io.sidecar import get_section
    try:
        record = get_section(Path(path), SECTION)
    except (OSError, ValueError, KeyError):
        return None
    return record.get("by") if isinstance(record, dict) else None


def adopt_image(final: Path):
    """The result of the step that makes `final`, if the folder already
    holds it whole; None otherwise."""
    from metadata.image_metadata import compute_image_metadata
    if not whole(final):
        return None
    return compute_image_metadata._function(Path(final), plate_solve=False)


def adopt_annotation(op: str, call_hash: str, carrier: Path | None):
    """The result of a step that annotates the image at `carrier` and hands
    the image on (a plate solution), if a finished product's sidecar already
    carries that step's stamp for this call."""
    from cache.cached_decorator import _witness_key, _witnessed
    from file_io.sidecar import get_section
    if carrier is None:
        return None
    try:
        stamped = call_hash in _witnessed(get_section(carrier, _witness_key(op)))
    except (OSError, ValueError):
        return None
    return adopt_image(carrier) if stamped else None
