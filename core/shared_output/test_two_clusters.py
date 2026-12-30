"""Two installs at work at the same time, with nothing between them but a
sharing folder: two Ray clusters on this machine, each a process with its
own stores, actors and folders (`testing.install_process`).

`test_two_installs.py` plays the two in turn in one process, which cannot
show what goes wrong only when both are busy at once: one install taking
every unit of the work, one never noticing what the other finished. Here
each install's own state actor runs its passes and its own scheduler looks
at the folder, and the test does nothing but say when to cart.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1]


def events(control: Path, name: str) -> list[dict]:
    path = control / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def when(control: Path, name: str, what: str) -> dict | None:
    return next((e for e in events(control, name) if e["what"] == what), None)


@pytest.mark.exhaustive
def test_two_clusters_build_one_mosaic_at_the_same_time(tmp_path):
    from shared_output.session import LOOK_AGAIN_S
    share, control = tmp_path / "Orion together", tmp_path / "control"
    control.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("ASTROFLOW_MOCK")}
    # What a head ships to its actors, which run from a copy of `core/` with
    # no repo around it (`ray_infra.ray_init`): the commit and the version.
    from extension_info import VERSION_ENV
    from state.code_version import CLUSTER_VERSION_ENV
    env.update({"PYTHONPATH": str(CORE), "ASTROFLOW_TEST_CONCURRENCY": "2",
                CLUSTER_VERSION_ENV: "two-clusters-test", VERSION_ENV: "0.0 (two-clusters-test)"})
    installs = {name: subprocess.Popen(
        [sys.executable, "-m", "testing.install_process", name, str(pane), str(share), str(control), first],
        cwd=CORE, env=env, stdout=open(control / f"{name}.out", "w"), stderr=subprocess.STDOUT)
        for name, pane, first in (("ana", 1, "first"), ("ben", 2, ""))}

    def both(what: str, seconds: float = 1800.0) -> None:
        end = time.time() + seconds
        while not all(when(control, name, what) for name in installs):
            for name, process in installs.items():
                assert process.poll() is None, (
                    f"{name} stopped while the test waited for {what!r}:\n"
                    + (control / f"{name}.out").read_text()[-3000:])
            assert time.time() < end, f"still waiting for {what!r}: " + str(
                {name: [e["what"] for e in events(control, name)] for name in installs})
            time.sleep(2.0)

    try:
        both("in the folder")
        (control / "cart-panels").touch()
        # Each finds the other's panel by itself, and the two are one mosaic.
        both("its panel finished")
        seen = {name: when(control, name, "mosaic") for name in installs}
        assert seen["ana"]["id"] == seen["ben"]["id"] and seen["ana"]["panels"] == seen["ben"]["panels"] == 2

        (control / "cart-mosaic").touch()
        both("report")
        report = {name: when(control, name, "report") for name in installs}
        finished = {name: when(control, name, "the mosaic finished")["t"] for name in installs}
    finally:
        (control / "stop").touch()
        for process in installs.values():
            try:
                process.wait(60)
            except subprocess.TimeoutExpired:
                process.kill()

    cluster = {name: report[name]["cluster"] for name in installs}
    ana, ben = report["ana"]["products"], report["ben"]["products"]
    # What both have is the same bytes, and nobody disagrees about who made it.
    shared = set(ana) & set(ben)
    assert shared and all(ana[rel][0] == ben[rel][0] for rel in shared)
    assert all(len({by for by in (ana[rel][1], ben[rel][1]) if by}) <= 1 for rel in shared)
    # The mosaic's own images: on both installs, each made once, by one of the two.
    of_the_mosaic = {rel for rel in shared if rel.startswith("merge_images_")}
    assert of_the_mosaic, sorted(shared)
    assert {ana[rel][1] or ben[rel][1] for rel in of_the_mosaic} <= set(cluster.values())
    # A unit one install left to the other, the other did not leave to it:
    # the two are never each waiting for the other. (Which of them takes a
    # unit is the one placed first for it when both ask within the folder's
    # delay, `test_turns.py`; an install that is late to ask finds it taken.)
    left = {}
    for name in installs:
        for line in (control / f"{name}.out").read_text().splitlines():
            if "### shared: " in line and " is being made by cluster " in line:
                unit, maker = line.split("### shared: ")[1].split(" is being made by cluster ")
                assert maker.split(";")[0] != cluster[name], line
                left.setdefault(unit, set()).add(name)
    assert left and all(len(waiting) == 1 for waiting in left.values()), left
    # Each install's graph marks exactly the work that is the other's.
    assert all(tag.endswith("ben@example.org") for tag in report["ana"]["tagged"])
    assert all(tag.endswith("ana@example.org") for tag in report["ben"]["tagged"])
    assert report["ana"]["tagged"] or report["ben"]["tagged"]
    # A panel's steps say which panel they are, the same on both.
    assert report["ana"]["panels"] == report["ben"]["panels"] == ["Panel 1", "Panel 2"]
    # Whoever did not make the last image had it soon after, not at the next timed look.
    assert abs(finished["ana"] - finished["ben"]) < LOOK_AGAIN_S / 2, finished
