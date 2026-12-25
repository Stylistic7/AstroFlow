"""Two people, one mosaic, and nothing between them but a sharing folder.

Ana has the frames of one panel and Ben of the other. Each AstroFlow has its
own raw data, output, private and scratch folders and its own stores; the
sharing folder is all they have in common. The pipeline is a real one, with
the stacking and the star tools passed through (`mock_pixinsight`), on the
suite's own frames of a mosaic of Orion.

One process plays both installs in turn. Each time an install takes the
stage its stores start empty, as after a reinstall, and only its folders
remember: harsher than a real install, and enough to show that what one
cluster finishes the other takes instead of making.
"""
from pathlib import Path

import pytest

from compute_graph import build_compute_graph
from context import context
from dependency_graph import run_graph
from shared_output import session
from shared_output.folder import Install, read_json
from testing.test_context import make_test_context

RECIPE = "PI Master + OSS Mosaic"


class Person:
    def __init__(self, cluster: str, email: str):
        self.cluster, self.email, self.folders, self.kept = cluster, email, None, []


@pytest.fixture
def stage(monkeypatch):
    # Three frames a panel and no flats: masters the share gate rightly holds
    # back, and the only ones a test this size can have.
    monkeypatch.setattr("metadata.share_gate.stacks_readiness", lambda *_: {})
    monkeypatch.setattr(session, "SETTLE_S", 1.0)

    def enter(person: Person) -> None:
        """`person`'s install takes the stage: empty stores, its own folders."""
        person.kept.append(make_test_context())
        if person.folders is None:
            person.folders = (context.input_dirs, context.output_dir, context.scratch_dir, context.private_dir)
        context.input_dirs, context.output_dir, context.scratch_dir, context.private_dir = person.folders
        monkeypatch.setattr("state.network_settings.cluster_id", lambda: person.cluster)
        monkeypatch.setattr(session, "install", lambda: Install(person.email, "0.5"))
    return enter


def a_pass() -> None:
    """What the app does around one run of the graph."""
    from shared_output.mirror import bring_in_masters
    from stacks.publish_shared import list_masters
    bring_in_masters(session.folders(), context.output_dir)
    run_graph(build_compute_graph())
    list_masters(context)


def products(folder: Path) -> dict:
    """`{path in the folder: bytes}` of every image in it."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in Path(folder).rglob("*")
            if p.is_file() and p.suffix in (".fits", ".xisf", ".tiff") and session.ROOT not in p.parts}


def frames_of(pane: int) -> None:
    from mosaics.orion_mosaic import add_orion_mosaic_images
    add_orion_mosaic_images(panes=[pane], add_calibration_frames=False, add_noise=False)


@pytest.mark.exhaustive
def test_two_installs_build_one_mosaic_through_a_sharing_folder(stage, tmp_path, capfd):
    from metadata.shared_masters import lists_dir
    share = tmp_path / "Orion with Ben"
    ana, ben = Person("a", "ana@example.org"), Person("b", "ben@example.org")

    # Ana makes the folder with its recipe and carts her panel into it.
    stage(ana)
    frames_of(1)
    a_pass()
    (anas_panel,) = context.targets
    assert not context.mosaics
    session.add(share, ana.email, RECIPE)
    session.cart(share, "target", anas_panel)
    a_pass()
    (anas_master,) = read_json(lists_dir(share) / "a.json")["masters"]
    after_ana = products(share)
    assert anas_master in after_ana

    # Ben joins. Her panel shows up beside his, and the two are a mosaic.
    stage(ben)
    frames_of(2)
    session.add(share, ben.email)
    assert session.recipe(share)[0] == RECIPE
    a_pass()
    assert len(context.targets) == 2
    (mosaic,) = context.mosaics
    assert products(context.output_dir)[anas_master] == after_ana[anas_master], "read from his own output folder"
    session.cart(share, "mosaic", mosaic)
    a_pass()
    (bens_master,) = read_json(lists_dir(share) / "b.json")["masters"]
    after_ben = products(share)
    bens_work = set(after_ben) - set(after_ana)
    assert bens_master in bens_work
    assert any(rel.startswith("merge_images_oss/") for rel in bens_work), sorted(bens_work)

    # Ana again. The same mosaic forms for her, and everything of it that
    # Ben finished she takes from the folder: she makes nothing of it.
    capfd.readouterr()
    stage(ana)
    session.add(share, ana.email)
    session.cart(share, "target", anas_panel)
    a_pass()
    assert list(context.mosaics) == [mosaic], "the mosaic is the same object on both installs"
    session.cart(share, "mosaic", mosaic)
    a_pass()
    hers = products(context.output_dir)
    assert products(share) == after_ben, "she added nothing to the folder: there was nothing left to make"
    of_the_mosaic = bens_work - {bens_master}
    assert {rel: hers.get(rel) for rel in of_the_mosaic} == {rel: after_ben[rel] for rel in of_the_mosaic}
    took = {line.split()[3] for line in capfd.readouterr().out.splitlines() if line.startswith("### shared: took ")}
    assert took == of_the_mosaic, "every image of the mosaic came out of the folder"
