"""Two Macs that have nothing in common but a sharing folder build one mosaic.

    two_macs_check.py SHA ANA_URL BEN_URL ANA_SHARE BEN_SHARE

Ana has the frames of one panel and Ben of the other. Each URL is a freshly
installed AstroFlow; each SHARE is that Mac's copy of the sharing folder as
this machine sees it (app/two_macs.sh keeps the two copies in step, as a
file-syncing service would). Standard library only. Exits non-zero naming
the first thing that is wrong. The suite's version of this, in one process:
core/shared_output/test_two_installs.py.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

RECIPE = "Two Macs (test)"   # app/two_macs_pipeline.py
HOME = "/Users/admin/two-macs"            # each Mac's own folders, made by two_macs.sh
FOLDER = "/Volumes/My Shared Files/sharing"   # the sharing folder, as each Mac sees its copy
IMAGES = (".fits", ".xisf", ".tiff")


def call(url, method="GET", body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"FAIL: {method} {url}: {e.code} {e.read().decode()[:400]}")


def wait(what, probe, seconds, every=10):
    end = time.time() + seconds
    while time.time() < end:
        try:
            got = probe()
            if got:
                return got
        except (OSError, ValueError):
            pass
        time.sleep(every)
    sys.exit(f"FAIL: {what} within {seconds // 60} min")


class Mac:
    def __init__(self, name, url, share):
        self.name, self.url, self.share = name, url.rstrip("/"), Path(share)
        self.email = f"{name.lower()}@example.org"
        self.others = set()

    def get(self, path):
        return call(self.url + path)

    def settled(self, what, seconds=3600):
        """The pass a change started has run, and nothing is left of it."""
        def remaining():
            totals = self.get("/api/compute_graph/status").get("_totals")
            return None if totals is None else totals["remaining_number"]

        def idle():
            if remaining() != 0:
                return False
            time.sleep(45)
            return remaining() == 0
        time.sleep(20)   # the restart a change asks for
        wait(f"{self.name}: {what}", idle, seconds, every=15)
        print(f"ok  {self.name}: {what}")

    def carted(self, kind, ident):
        """Carts the object into the folder and waits for every step of it."""
        call(self.url + "/api/sharing/cart", "POST", {"path": FOLDER, "type": kind, "id": ident})
        seen = {}

        def done():
            graph = self.get(f"/api/workflow_graph/{kind}/{ident}/{urllib.parse.quote(RECIPE)}")
            seen.clear()
            for v in (graph.get("state") or {}).values():
                seen[v["state"]] = seen.get(v["state"], 0) + 1
            return seen and not set(seen) - {"SUCCEEDED", "SKIPPED", "RECLAIMED"}
        self.settled(f"the {kind} {ident[:8]} carted into the folder")
        end = time.time() + 3600
        while not done():
            if time.time() > end or "FAILED" in seen:
                sys.exit(f"FAIL: {self.name}'s {kind} {ident[:8]} did not finish: {seen}")
            time.sleep(20)
        print(f"ok  {self.name}: every step of the {kind} is done: {seen}")

    def listed(self):
        """The masters this Mac's cluster lists in the folder: `others` are the
        clusters whose lists are someone else's."""
        lists = {p.stem: json.loads(p.read_text())["masters"]
                 for p in (self.share / "_shared" / "masters").glob("*.json")}
        return [m for cluster, masters in lists.items() if cluster not in self.others for m in masters]

    def images(self):
        return {p.relative_to(self.share).as_posix(): p for p in self.share.rglob("*")
                if p.is_file() and p.suffix in IMAGES and "_shared" not in p.parts and not p.name.startswith(".")}


def main(sha, ana_url, ben_url, ana_share, ben_share):
    ana, ben = Mac("Ana", ana_url, ana_share), Mac("Ben", ben_url, ben_share)
    for mac in (ana, ben):
        wait(f"{mac.name}'s AstroFlow answering as {sha[:8]}",
             lambda: mac.get("/api/cluster-version")["cluster_version"].startswith(sha), 900)
        call(mac.url + "/api/storage", "PUT", {
            "input_dirs": [f"{HOME}/raw"], "scratch_dir": f"{HOME}/scratch",
            "output_dir": f"{HOME}/output", "private_dir": f"{HOME}/private"})
    for mac in (ana, ben):
        mac.settled("its own frames read")
        mac.target = wait(f"{mac.name}'s one panel", lambda: list(mac.get("/api/targets")), 600)
        if len(mac.target) != 1 or mac.get("/api/mosaics"):
            sys.exit(f"FAIL: {mac.name} alone should have one panel and no mosaic: "
                     f"{mac.target}, {list(mac.get('/api/mosaics'))}")

    # Ana makes the folder with its recipe and carts her panel into it.
    call(ana.url + "/api/sharing", "POST", {"path": FOLDER, "email": ana.email, "pipeline": RECIPE})
    ana.settled("the sharing folder made")
    ana.carted("target", ana.target[0])
    try:
        wait("Ana's master listed in the folder", ana.listed, 600)
    except SystemExit:
        why = {s[:8]: call(f"{ana.url}/api/share_readiness/stack/{s}") for s in ana.get("/api/stacks")}
        sys.exit(f"FAIL: Ana lists no master in the folder: {json.dumps(why)[:1500]}")
    print(f"ok  Ana lists her master in the folder: {ana.listed()}")
    ben.others = {p.stem for p in (ana.share / "_shared" / "masters").glob("*.json")}

    # Ben joins once her master has reached his copy. Her panel shows up
    # beside his, and the two are a mosaic.
    wait("Ana's master reaching Ben's copy of the folder",
         lambda: all((ben.share / m).is_file() for m in ana.listed()) and (ben.share / "_shared/manifest.json").is_file(), 600)
    time.sleep(30)
    call(ben.url + "/api/sharing", "POST", {"path": FOLDER, "email": ben.email})
    recipe = next(f["recipe"] for f in ben.get("/api/sharing")["folders"])
    if recipe.get("pipeline") != RECIPE:
        sys.exit(f"FAIL: Ben did not read the folder's recipe: {recipe}")
    ben.settled("the folder joined")
    mosaics = wait("Ben's mosaic of the two panels", lambda: list(ben.get("/api/mosaics")), 900)
    if len(mosaics) != 1 or len(ben.get("/api/targets")) != 2:
        sys.exit(f"FAIL: Ben should see two panels and one mosaic: {list(ben.get('/api/targets'))}, {mosaics}")
    (mosaic,) = mosaics
    before = set(ben.images())
    ben.carted("mosaic", mosaic)
    bens_work = set(ben.images()) - before
    ana.others = {p.stem for p in (ben.share / "_shared" / "masters").glob("*.json")} - ben.others
    of_the_mosaic = bens_work - set(ben.listed())
    if not any(rel.startswith("merge_images_oss/") for rel in of_the_mosaic):
        sys.exit(f"FAIL: Ben's mosaic is not in the folder: {sorted(bens_work)}")
    print(f"ok  Ben built the mosaic {mosaic[:8]}: {len(of_the_mosaic)} images of it in the folder")

    # Ana looks again. The same mosaic forms for her, and everything of it
    # that Ben finished she takes from the folder.
    wait("Ben's work reaching Ana's copy of the folder",
         lambda: all((ana.share / rel).is_file() and (ana.share / rel).stat().st_size == (ben.share / rel).stat().st_size
                     for rel in bens_work), 900)
    time.sleep(30)
    call(ana.url + "/api/sharing", "POST", {"path": FOLDER, "email": ana.email})
    ana.settled("the folder read again")
    hers = wait("Ana's mosaic", lambda: list(ana.get("/api/mosaics")), 900)
    if hers != [mosaic]:
        sys.exit(f"FAIL: the mosaic is not the same object on both Macs: {hers} against {mosaic}")
    print(f"ok  the mosaic is {mosaic[:8]} on both Macs")
    before = set(ana.images())
    ana.carted("mosaic", mosaic)
    added = set(ana.images()) - before - bens_work
    if added:
        sys.exit(f"FAIL: Ana made what Ben had already made: {sorted(added)}")
    print("ok  Ana added nothing to the folder: there was nothing left to make")
    print(json.dumps({"mosaic": mosaic, "of_the_mosaic": sorted(of_the_mosaic)}))


if __name__ == "__main__":
    main(*sys.argv[1:])
