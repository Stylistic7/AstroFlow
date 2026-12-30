"""The manifest of a sharing folder and who may write under it
(`shared_output.folder`), and how the clusters are ranked for a unit of work
(`shared_output.claims.rank`)."""
import dataclasses
import re

import pytest

from shared_output.claims import Claims, rank
from shared_output.folder import Install, ManifestConflict, ReadOnly, SharedFolder, write_json
from testing.shared_folder import Clock

TOOLS = {"siril": "1.4.5", "bxt": "2.6.11"}
PIPELINES = {"Siril + OSS Mosaic": "9f2c"}
ANA = Install("ana@example.org", "0.5", TOOLS, PIPELINES)
BEN = dataclasses.replace(ANA, email="ben@example.org")
RECIPE = {"pipeline": "Siril + OSS Mosaic", "parameters": {}}


def claims(folder: SharedFolder) -> Claims:
    """What a run writes to the folder with: its presence and its claims."""
    return Claims(folder, settle_s=60.0, stale_s=600.0, stuck_s=3600.0)


def test_anyone_sets_the_next_manifest(tmp_path):
    clock = Clock()
    ana = SharedFolder(tmp_path / "shared", "a", ANA, clock)
    ben = SharedFolder(tmp_path / "shared", "b", BEN, clock)
    first = ana.set_manifest(RECIPE)
    assert ben.manifest() == first and first.by == "ana@example.org"

    ben.install = dataclasses.replace(BEN, astroflow="0.6")
    second = ben.set_manifest({**RECIPE, "parameters": {"nxt.iterations": 1}})
    assert ana.manifest() == second and second.by == "ben@example.org"
    assert ana.read_only() == ["AstroFlow 0.5 here, 0.6 in the folder"]
    assert [p.name for p in (tmp_path / "shared").glob("manifest*")] == ["manifest.json"], "one file, written over"


def test_a_manifest_that_is_still_arriving_is_not_the_folders_yet(tmp_path):
    ana = SharedFolder(tmp_path / "shared", "a", ANA)
    first = ana.set_manifest(RECIPE)
    path = tmp_path / "shared" / "manifest.json"
    whole = path.read_text()
    path.write_text(whole[:40])
    assert ana.manifest() is None
    path.write_text(whole)
    assert ana.manifest() == first


@pytest.mark.parametrize("install, reason", [
    (dataclasses.replace(BEN, astroflow="0.4.2"), "AstroFlow 0.4.2 here, 0.5 in the folder"),
    (dataclasses.replace(BEN, tools={**TOOLS, "bxt": "2.6.7"}), "bxt 2.6.7 here, 2.6.11 in the folder"),
    (dataclasses.replace(BEN, tools={"siril": "1.4.5"}), "bxt not installed here, 2.6.11 in the folder"),
    (dataclasses.replace(BEN, pipelines={"Siril + OSS Mosaic": "0000"}), "pipeline 'Siril + OSS Mosaic' here differs"),
    (dataclasses.replace(BEN, pipelines={}), "pipeline 'Siril + OSS Mosaic' is not loaded here"),
])
def test_an_install_that_differs_on_any_axis_reads_the_folder_and_writes_nothing(tmp_path, install, reason):
    ana = SharedFolder(tmp_path / "shared", "a", ANA)
    made = ana.set_manifest(RECIPE)
    other = SharedFolder(tmp_path / "shared", "b", install)
    assert any(reason in r for r in other.read_only()), other.read_only()
    assert other.manifest() == made                             # reading is always allowed
    writer = claims(other)
    for write in (writer.here, lambda: writer.claim("merge:x", 1)):
        with pytest.raises(ReadOnly, match=re.escape(reason)):
            write()
    assert [p.name for p in (tmp_path / "shared").iterdir()] == ["manifest.json"]   # and nothing of its own is there


def test_an_extra_tool_the_folder_does_not_name_is_no_mismatch(tmp_path):
    ana = SharedFolder(tmp_path / "shared", "a", ANA)
    ana.set_manifest(RECIPE)
    extra = dataclasses.replace(BEN, tools={**TOOLS, "pixinsight": "1.9.4"})
    assert SharedFolder(tmp_path / "shared", "b", extra).read_only() == []


def test_two_manifests_set_at_once_stop_every_machine_until_a_person_keeps_one(tmp_path):
    clock = Clock()
    ana = SharedFolder(tmp_path / "shared", "a", ANA, clock)
    ben = SharedFolder(tmp_path / "shared", "b", BEN, clock)
    hers = ana.set_manifest({**RECIPE, "parameters": {"nxt.iterations": 1}})
    his = dataclasses.replace(hers, by=BEN.email, recipe={**RECIPE, "parameters": {"nxt.iterations": 2}})
    copy = tmp_path / "shared" / "manifest (conflicted copy).json"
    write_json(copy, dataclasses.asdict(his))       # the sync tool kept his beside hers
    assert {m.digest() for m in ana.manifests()} == {hers.digest(), his.digest()}
    with pytest.raises(ManifestConflict):
        ana.manifest()
    assert "two manifests" in ana.read_only()[0] and "two manifests" in ben.read_only()[0]
    with pytest.raises(ReadOnly):
        claims(ana).here()

    kept = ben.set_manifest(his.recipe, his.pipelines)
    assert ana.manifest() == kept and kept.recipe == his.recipe and not copy.exists()
    claims(ana).here()
    assert (tmp_path / "shared" / "clusters" / "a.json").exists()


def test_a_folder_without_a_manifest_takes_no_products(tmp_path):
    folder = SharedFolder(tmp_path / "shared", "a", ANA)
    assert folder.read_only() == ["the folder has no manifest"]


def test_every_machine_ranks_the_machines_alike_and_the_work_spreads():
    machines = ["studio", "laptop", "tower"]
    first = [min(machines, key=lambda m: rank(f"merge:{i}", m)) for i in range(600)]
    assert first == [min(reversed(machines), key=lambda m: rank(f"merge:{i}", m)) for i in range(600)]
    assert all(150 < first.count(m) < 250 for m in machines), {m: first.count(m) for m in machines}
