"""A cart entry whose plan was made before is not walked
(`compute_graph._made_before`), and is walked again as soon as anything it
is made of has changed: a promised image gone from disk, new subs of its
panel, another person's master of its field."""
import datetime
import math
import time
from pathlib import Path

import pytest

from compute_graph import build_compute_graph
from context import context
from dependency_graph import run_graph
from metadata.shared_masters import imports_dir
from mosaics.orion_mosaic import add_orion_mosaic_images
from stacks.foreign import ForeignStack
from testing import copy_testdata_frames
from testing.shared_masters import write_shared_master

RECIPE = "PI Master + OSS Mosaic"


def a_pass(capfd) -> bool:
    """Run a pass. Whether it went into the carted panel's pipeline; False
    when the entry was found made before, which the runtime says."""
    capfd.readouterr()
    run_graph(build_compute_graph())
    return "### made before:" not in capfd.readouterr().out


def images() -> set:
    out = Path(context.output_dir)
    return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.suffix in (".fits", ".xisf", ".tiff")}


@pytest.mark.exhaustive
def test_a_finished_cart_entry_is_walked_again_only_when_what_it_is_made_of_changes(test_context, capfd):
    add_orion_mosaic_images(panes=[1], add_calibration_frames=False, add_noise=False)
    a_pass(capfd)
    (panel,) = context.targets
    context.shopping_cart = [("target", panel, RECIPE)]
    assert a_pass(capfd), "it is made"
    made = images()
    assert any(rel.startswith("merge_target_channel/") for rel in made), sorted(made)

    assert not a_pass(capfd) and images() == made, "made before: nothing of it is looked at"

    # An image it promises is gone from disk: it is walked, and the image made again.
    gone = next(Path(context.output_dir).glob("merge_target_channel/*.xisf"))
    gone.unlink()
    assert a_pass(capfd) and gone.exists()
    assert not a_pass(capfd)

    # A second night of the same panel: other subs, so another master and another plan.
    copy_testdata_frames(target_name="Orion Pane 1", dest_dir=context.input_dirs[0], prefix="second-night-",
                         random_seed=7, start_datetime=datetime.datetime(2024, 2, 6, 16, 29, 43))
    assert list(context.targets) == [panel]
    assert a_pass(capfd), "new subs of its panel"
    with_the_second_night = images()
    assert {rel for rel in with_the_second_night - made if rel.startswith("merge_target_channel/")}, "a new image of the panel"
    assert not a_pass(capfd)

    # Another person's master of the same field arrives in the output folder.
    mine = next(s.get() for s in context.stacks.values() if not isinstance(s.get(), ForeignStack))
    imports_dir(context.output_dir).mkdir(exist_ok=True)
    write_shared_master(imports_dir(context.output_dir) / ("f" * 16 + ".fits"), call_hash="f" * 16, stable_hash="e" * 16,
                        stamp="5" * 16, observer="A friend", ra=mine.center[0] + 0.0005, dec=mine.center[1] + 0.0005,
                        scale=float(mine.image_scale), nx=mine.width_pixels, ny=mine.height_pixels,
                        rotation_deg=math.degrees(mine.rotation_angle))
    capfd.readouterr()
    run_graph(build_compute_graph())
    time.sleep(3.0)                 # the steps' own lines come from their workers, a moment later
    said = capfd.readouterr().out
    assert any(isinstance(s.get(), ForeignStack) for s in context.stacks.values()), "their master is a stack here"
    assert "### made before:" not in said and "op=foreign_master" in said, "the panel's pipeline took their master up"
