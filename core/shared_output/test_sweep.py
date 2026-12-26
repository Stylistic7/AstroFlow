"""What a new recipe leaves behind in a sharing folder (`shared_output.sweep`)."""
import json
from pathlib import Path

from shared_output.sweep import listed, products, sweep


def _product(root: Path, rel: str, sidecar: dict | None = {"astroflow": {}}) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(b"pixels")
    (root / rel).with_name(Path(rel).stem + "_tiles.tiff").write_bytes(b"tiles")
    if sidecar is not None:
        (root / (rel + ".json")).write_text(json.dumps(sidecar))


def _there(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_the_sweep_removes_every_product_the_new_recipe_does_not_reach(tmp_path):
    root = tmp_path / "share"
    for rel in ("master/mine.fits", "master/theirs.fits", "merge/old.fits", "merge/theirs_old.fits"):
        _product(root, rel)
    assert products(root) == ["master/mine.fits", "master/theirs.fits", "merge/old.fits", "merge/theirs_old.fits"]
    removed = sweep(root, {"master/mine.fits", "master/theirs.fits", "merge/new.fits"})
    assert removed == ["merge/old.fits", "merge/theirs_old.fits"], "whoever made them"
    assert _there(root) == {f"master/{who}{part}" for who in ("mine", "theirs")
                            for part in (".fits", ".fits.json", "_tiles.tiff")}
    assert not (root / "merge").exists(), "a step nothing is left of goes with its last product"


def test_the_sweep_removes_nothing_but_astroflows_products(tmp_path):
    root = tmp_path / "share"
    _product(root, "merge/old.fits")
    _product(root, "_shared/masters/kept.fits")                     # the folder's own records
    _product(root, ".stversions/merge/older.fits")                  # the sync tool's
    _product(root, "holiday/beach.fits", sidecar={"camera": "phone"})   # a person's, with a file of that name beside it
    _product(root, "merge/arriving.fits", sidecar=None)             # no sidecar yet: not a product yet
    (root / "notes.json").write_text("{}")
    before = _there(root)
    assert sweep(root, set()) == ["merge/old.fits"]
    assert _there(root) == before - {"merge/old.fits", "merge/old.fits.json", "merge/old_tiles.tiff"}


def test_the_masters_every_cluster_lists_are_named_to_be_kept(tmp_path):
    from metadata.shared_masters import lists_dir
    root = tmp_path / "share"
    lists_dir(root).mkdir(parents=True)
    (lists_dir(root) / "a.json").write_text(json.dumps({"masters": ["master/anas.fits"]}))
    (lists_dir(root) / "b.json").write_text(json.dumps({"masters": ["master/bens.fits", "master/bens_other.fits"]}))
    (lists_dir(root) / "c.json").write_text('{"masters": ["master/half')      # still arriving
    assert listed(root) == {"master/anas.fits", "master/bens.fits", "master/bens_other.fits"}
