"""Two installs at work at the same time, with nothing between them but a
sharing folder: two Ray clusters on this machine, each a process with its
own stores, actors and folders (`testing.install_process`).

`test_two_installs.py` plays the two in turn in one process, which cannot
show what goes wrong only when both are busy at once: one install taking
every unit of the work, one never noticing what the other finished. Here
each install's own state actor runs its passes and its own scheduler looks
at the folder, and the test does nothing but say when to cart, and what
goes wrong: an install that stops dead, a folder that is two copies with a
sync tool between them (`testing.shared_folder`).
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

CORE = Path(__file__).resolve().parents[1]

#: The waits of `shared_output.session` and `state.folder_watch`, a tenth
#: as long, for a test in which one install waits for the other to be given
#: up for dead. A claim still stands still for three looks before it is.
QUICK = {"shared_output.session": {"SETTLE_S": 20.0, "BEAT_S": 10.0, "STALE_S": 90.0, "LOOK_AGAIN_S": 30.0},
         "state.folder_watch": {"SHARING_LOOK_S": 5.0, "SHARING_QUIET_S": 10.0}}


class Installs:
    """Ana and Ben, each an install in a process of its own. `shares`: the
    folder each of them has as the sharing folder (one folder for both, or
    each a copy of their own)."""

    def __init__(self, tmp_path: Path, shares: dict[str, Path], quick: bool = False):
        from extension_info import VERSION_ENV
        from state.code_version import CLUSTER_VERSION_ENV
        from testing.install_process import SET_ENV, WORKER_HOOK
        self.control = tmp_path / "control"
        self.control.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("ASTROFLOW_MOCK")}
        # What a head ships to its actors, which run from a copy of `core/` with
        # no repo around it (`ray_infra.ray_init`): the commit and the version.
        env.update({"PYTHONPATH": str(CORE), "ASTROFLOW_TEST_CONCURRENCY": "2",
                    CLUSTER_VERSION_ENV: "two-clusters-test", VERSION_ENV: "0.0 (two-clusters-test)"})
        if quick:
            env.update({SET_ENV: json.dumps(QUICK), "ASTROFLOW_TEST_WORKER_HOOK": WORKER_HOOK})
        self.processes = {name: subprocess.Popen(
            [sys.executable, "-m", "testing.install_process", name, str(pane), str(shares[name]), str(self.control), first],
            cwd=CORE, env=env, stdout=open(self.control / f"{name}.out", "w"), stderr=subprocess.STDOUT)
            for name, pane, first in (("ana", 1, "first"), ("ben", 2, ""))}
        self.killed: set[str] = set()

    def events(self, name: str) -> list[dict]:
        path = self.control / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def when(self, name: str, what: str) -> dict | None:
        return next((e for e in self.events(name) if e["what"] == what), None)

    def out(self, name: str) -> str:
        return (self.control / f"{name}.out").read_text()

    def wait(self, what: str, names=("ana", "ben"), seconds: float = 1800.0, until=None) -> None:
        """Until each of `names` has written `what` (or `until()` is true);
        fails as soon as an install that was not killed has stopped."""
        end = time.time() + seconds
        done = until or (lambda: all(self.when(name, what) for name in names))
        while not done():
            for name, process in self.processes.items():
                assert name in self.killed or process.poll() is None, (
                    f"{name} stopped while the test waited for {what!r}:\n" + self.out(name)[-3000:])
            assert time.time() < end, f"still waiting for {what!r}: " + str(
                {name: [e["what"] for e in self.events(name)] for name in self.processes})
            time.sleep(0.5)

    def go(self, gate: str) -> None:
        (self.control / gate).touch()

    def kill(self, name: str) -> None:
        """The install stops dead, with every process of its cluster: nothing is closed or withdrawn."""
        process = psutil.Process(self.processes[name].pid)
        self.killed.add(name)
        for p in [*process.children(recursive=True), process]:
            try:
                p.send_signal(signal.SIGKILL)
            except psutil.NoSuchProcess:
                pass

    def freeze(self, name: str, thaw: bool = False) -> None:
        """Every process of the install stands still (or goes on again)."""
        process = psutil.Process(self.processes[name].pid)
        for p in [process, *process.children(recursive=True)]:
            try:
                p.resume() if thaw else p.suspend()
            except psutil.NoSuchProcess:
                pass

    def stop(self) -> None:
        self.go("stop")
        for name, process in self.processes.items():
            try:
                process.wait(60)
            except subprocess.TimeoutExpired:
                self.kill(name)


@pytest.mark.exhaustive
def test_two_clusters_build_one_mosaic_at_the_same_time(tmp_path):
    from shared_output.session import LOOK_AGAIN_S
    share = tmp_path / "Orion together"
    installs = Installs(tmp_path, {"ana": share, "ben": share})
    try:
        installs.wait("in the folder")
        installs.go("cart-panels")
        # Each finds the other's panel by itself, and the two are one mosaic.
        installs.wait("its panel finished")
        seen = {name: installs.when(name, "mosaic") for name in installs.processes}
        assert seen["ana"]["id"] == seen["ben"]["id"] and seen["ana"]["panels"] == seen["ben"]["panels"] == 2

        installs.go("cart-mosaic")
        installs.wait("report")
        report = {name: installs.when(name, "report") for name in installs.processes}
        finished = {name: installs.when(name, "the mosaic finished")["t"] for name in installs.processes}
    finally:
        installs.stop()

    cluster = {name: report[name]["cluster"] for name in report}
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
    for name in report:
        for line in installs.out(name).splitlines():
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


@pytest.mark.exhaustive
def test_what_an_install_that_stopped_dead_had_claimed_the_other_one_makes(tmp_path):
    """Both are building the mosaic. One of them leaves a unit to the other,
    which holds the claim, and at that moment the holder is killed: no claim
    withdrawn, no last word. The one that is left waits for as long as a
    claim may stand still, then makes the unit and all that follows from it,
    and its mosaic is whole."""
    share = tmp_path / "Orion together"
    installs = Installs(tmp_path, {"ana": share, "ben": share}, quick=True)
    claims = share / "_shared" / "claims"
    times = QUICK["shared_output.session"]
    try:
        installs.wait("in the folder")
        installs.go("cart-panels")
        installs.wait("its panel finished")
        cluster = {name: installs.when(name, "started")["cluster"] for name in installs.processes}
        said = {name: len(installs.out(name)) for name in installs.processes}
        installs.go("cart-mosaic")
        tried, found = set(), []

        def a_unit_left_to_a_holder_that_is_then_stopped() -> bool:
            for name in installs.processes:
                for line in installs.out(name)[said[name]:].splitlines():
                    if "### shared: " not in line or " is being made by cluster " not in line or line in tried:
                        continue
                    tried.add(line)
                    unit, holder = line.split("### shared: ")[1].split(" is being made by cluster ")
                    holder = next(n for n in cluster if cluster[n] == holder.split(";")[0])
                    installs.freeze(holder)
                    if (claims / unit / f"{cluster[holder]}.json").exists():
                        installs.kill(holder)
                        found.append((name, holder, unit, time.time()))
                        return True
                    installs.freeze(holder, thaw=True)      # it had just finished the unit: the next one
            return False
        installs.wait("a unit left to its holder", until=a_unit_left_to_a_holder_that_is_then_stopped)
        (survivor, victim, unit, killed), = found
        installs.wait("report", names=[survivor], seconds=1500.0)
        report = installs.when(survivor, "report")
        took = installs.when(survivor, "the mosaic finished")["t"] - killed
        installs.wait("the end of the survivor's run", seconds=300.0,
                      until=lambda: not list(claims.glob(f"*/{cluster[survivor]}.json")))
    finally:
        installs.stop()

    products = report["products"]
    assert all(is_whole for _, _, is_whole in products.values())
    of_the_mosaic = {rel: by for rel, (_, by, _) in products.items() if rel.startswith("merge_images_")}
    assert cluster[survivor] in of_the_mosaic.values() and set(of_the_mosaic.values()) <= set(cluster.values()), of_the_mosaic
    assert took > times["STALE_S"] - times["BEAT_S"], "it took the unit only when the claim had stood still"
    left = {p.parent.name: p.stem for p in claims.glob("*/*.json")}
    assert left.get(unit) == cluster[victim] and set(left.values()) == {cluster[victim]}, (
        "the dead install's claims are its own to remove; the survivor's are withdrawn")


@pytest.mark.exhaustive
def test_two_clusters_build_one_mosaic_through_a_sync_tool(tmp_path):
    """Each install has its own copy of the folder, and what one writes
    reaches the other the way a sync tool carries it: seconds late, the
    small files first, an image only when all of it has crossed, and two
    versions of one file as the file and a second copy beside it."""
    from testing.shared_folder import Clock, Sync
    shares = {"ana": tmp_path / "ana" / "Orion together", "ben": tmp_path / "ben" / "Orion together"}
    for share in shares.values():
        share.mkdir(parents=True)
    clock, stop = Clock(), threading.Event()
    sync = Sync(clock, list(shares.values()), delay=5.0, rate=5e6)
    carrying = threading.Thread(target=sync.run, args=(stop,), daemon=True)
    carrying.start()
    installs = Installs(tmp_path, shares, quick=True)
    try:
        installs.wait("in the folder")
        installs.go("cart-panels")
        installs.wait("its panel finished")
        seen = {name: installs.when(name, "mosaic") for name in installs.processes}
        assert seen["ana"]["id"] == seen["ben"]["id"] and seen["ana"]["panels"] == seen["ben"]["panels"] == 2
        installs.go("cart-mosaic")
        installs.wait("report")
        report = {name: installs.when(name, "report") for name in installs.processes}
    finally:
        installs.stop()
        time.sleep(15.0)            # what was written last crosses
        stop.set()
        carrying.join(30)

    cluster = {name: report[name]["cluster"] for name in report}
    ana, ben = report["ana"]["products"], report["ben"]["products"]
    assert all(is_whole for products in (ana, ben) for _, _, is_whole in products.values())
    # Each has the other's work: the other's panel, and what the other made of the mosaic.
    assert cluster["ben"] in {by for _, by, _ in ana.values()} and cluster["ana"] in {by for _, by, _ in ben.values()}
    of_the_mosaic = {rel for rel in set(ana) & set(ben) if rel.startswith("merge_images_")}
    assert of_the_mosaic, sorted(set(ana) & set(ben))
    # What only one of them made is the same bytes on both; what both made
    # (a claim that crossed too late) is in the folder with a second copy beside it.
    twice = {str(Path(copy).parent) for copy in sync.conflicts}
    once = {rel for rel in set(ana) & set(ben) if str(Path(rel).parent) not in twice}
    assert all(ana[rel][0] == ben[rel][0] for rel in once), sync.conflicts
    # The two copies of the folder are the same folder in the end.
    listing = {name: {p.relative_to(share).as_posix(): p.read_bytes() for p in share.rglob("*")
                      if p.is_file() and not any(part.startswith(".") for part in p.relative_to(share).parts)
                      and "claims" not in p.parts and "clusters" not in p.parts}
               for name, share in shares.items()}
    assert listing["ana"].keys() == listing["ben"].keys()
    assert all(listing["ana"][rel] == listing["ben"][rel] for rel in listing["ana"])
