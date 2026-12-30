"""Two Macs that have nothing in common but a sharing folder build one mosaic.

    two_macs_check.py SHA ANA_URL BEN_URL ANA_SHARE BEN_SHARE

Ana has the frames of one panel and Ben of the other. Each URL is a freshly
installed AstroFlow; each SHARE is that Mac's copy of the sharing folder as
this machine sees it (app/two_macs.sh keeps the two copies in step, as a
file-syncing service would). Standard library only. Exits non-zero naming
the first thing that is wrong. The suite's version of this, in one process:
core/shared_output/test_two_installs.py.

With TWO_MACS_TOGETHER set, the two do not take turns: each carts its panel
at the same moment as the other, and then both cart the mosaic at the same
moment, so the folder has to settle who makes what.

With TWO_MACS_HANDS set, nothing is driven once each Mac has read its own
frames: the rest is done by hand, in two browser windows, for a recording.

With TWO_MACS_LEND_ANYWAY set, each Mac lends what is carted into the folder
whatever the share check says of it, as its person would on the Folders page:
frames with no flats make masters the check holds back.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

RECIPE = os.environ.get("TWO_MACS_RECIPE", "Two Macs (test)")   # the default is app/two_macs_pipeline.py
LIMIT = int(os.environ.get("TWO_MACS_LIMIT_S", 3600))   # how long one step of the story may take
HOME = os.environ.get("TWO_MACS_HOME", "/Users/admin/two-macs")   # each Mac's own folders, made by two_macs.sh
FOLDER = f"{HOME}/sharing"   # the sharing folder: each Mac's copy, on its own disk
IMAGES = (".fits", ".xisf", ".tiff")
MERGED = ("merge_images_oss/", "polish_background/")   # the merged mosaic, as a recipe without or with the polish leaves it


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

    def settled(self, what, seconds=LIMIT):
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

    def cart(self, kind, ident):
        call(self.url + "/api/sharing/cart", "POST", {"path": FOLDER, "type": kind, "id": ident})

    def carted(self, kind, ident):
        """Carts the object into the folder and waits for every step of it."""
        self.cart(kind, ident)
        return self.finished(kind, ident)

    def join(self):
        """Reads the folder's recipe and accepts it, as a person does to
        join. Done again, it starts a pass that reads the folder afresh."""
        read = self.get("/api/sharing/recipe?path=" + urllib.parse.quote(FOLDER))
        call(self.url + "/api/sharing", "POST", {"path": FOLDER, "email": self.email, "accept": read["digest"]})

    def lend_anyway(self):
        if os.environ.get("TWO_MACS_LEND_ANYWAY"):
            call(self.url + "/api/sharing/lend_anyway", "POST", {"path": FOLDER, "lend": True})
            self.settled("everything carted into the folder lent, whatever the share check says")

    def look_again(self):
        self.join()
        self.settled("the folder read again")

    def finished(self, kind, ident):
        """Waits for every step of the carted object; the count of steps by
        how each ended (SKIPPED: left to the other Mac, for a later run)."""
        seen = {}

        def done():
            graph = self.get(f"/api/workflow_graph/{kind}/{ident}/{urllib.parse.quote(RECIPE)}")
            seen.clear()
            for v in (graph.get("state") or {}).values():
                seen[v["state"]] = seen.get(v["state"], 0) + 1
            return seen and not set(seen) - {"SUCCEEDED", "SKIPPED", "RECLAIMED"}
        self.settled(f"the {kind} {ident[:8]} carted into the folder")
        end = time.time() + LIMIT
        while not done():
            if time.time() > end or "FAILED" in seen:
                sys.exit(f"FAIL: {self.name}'s {kind} {ident[:8]} did not finish: {seen}")
            time.sleep(20)
        print(f"ok  {self.name}: every step of the {kind} is done: {seen}")
        return dict(seen)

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
            "input_dirs": [f"{HOME}/raw"],
            "output_dir": f"{HOME}/output", "private_dir": f"{HOME}/private"})
    for mac in (ana, ben):
        mac.settled("its own frames read")
        mac.target = wait(f"{mac.name}'s one panel", lambda: list(mac.get("/api/targets")), 600)
        if len(mac.target) != 1 or mac.get("/api/mosaics"):
            sys.exit(f"FAIL: {mac.name} alone should have one panel and no mosaic: "
                     f"{mac.target}, {list(mac.get('/api/mosaics'))}")

    if os.environ.get("TWO_MACS_HANDS"):
        return by_hand(ana, ben)

    # Ana makes the folder with its recipe and carts her panel into it.
    call(ana.url + "/api/sharing", "POST", {"path": FOLDER, "email": ana.email, "pipeline": RECIPE})
    ana.settled("the sharing folder made")
    if os.environ.get("TWO_MACS_TOGETHER"):
        return together(ana, ben)
    ana.carted("target", ana.target[0])
    ana.lend_anyway()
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
    ben.join()
    recipe = next(f["recipe"] for f in ben.get("/api/sharing")["folders"])
    if recipe.get("pipeline") != RECIPE:
        sys.exit(f"FAIL: Ben did not read the folder's recipe: {recipe}")
    ben.settled("the folder joined")
    ben.lend_anyway()
    mosaics = wait("Ben's mosaic of the two panels", lambda: list(ben.get("/api/mosaics")), 900)
    if len(mosaics) != 1 or len(ben.get("/api/targets")) != 2:
        sys.exit(f"FAIL: Ben should see two panels and one mosaic: {list(ben.get('/api/targets'))}, {mosaics}")
    (mosaic,) = mosaics
    before = set(ben.images())
    ben.carted("mosaic", mosaic)
    bens_work = set(ben.images()) - before
    ana.others = {p.stem for p in (ben.share / "_shared" / "masters").glob("*.json")} - ben.others
    of_the_mosaic = bens_work - set(ben.listed())
    if not any(rel.startswith(MERGED) for rel in of_the_mosaic):
        sys.exit(f"FAIL: Ben's mosaic is not in the folder: {sorted(bens_work)}")
    print(f"ok  Ben built the mosaic {mosaic[:8]}: {len(of_the_mosaic)} images of it in the folder")

    # Ana's Mac finds Ben's master in the folder by itself
    # (`state.folder_watch.SharingWatch`). The same mosaic forms for her, and
    # everything of it that Ben finished she takes from the folder.
    wait("Ben's work reaching Ana's copy of the folder",
         lambda: all((ana.share / rel).is_file() and (ana.share / rel).stat().st_size == (ben.share / rel).stat().st_size
                     for rel in bens_work), 900)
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


def by_hand(ana, ben):
    """The starting line of a recording: each Mac has read its own frames
    and knows of no sharing folder."""
    print(f"""
Both Macs have read their frames. From here it is yours:

  Ana's AstroFlow   {ana.url}      a mirror of her copy of the folder   {ana.share}
  Ben's AstroFlow   {ben.url}      a mirror of his copy of the folder   {ben.share}

On each Mac the sharing folder is  {FOLDER}  (Folders page, "Folder to join,
or a new one to make"), and the recipe both carry is "{RECIPE}".
A Mac looks at the folder every few seconds for the other's masters, and
reads all of it whenever a pass starts.
""")
    input("Press Return here to take both Macs down. ")


def both_copies_alike(ana, ben):
    a, b = ana.images(), ben.images()
    return set(a) == set(b) and all(a[rel].stat().st_size == b[rel].stat().st_size for rel in a)


def together(ana, ben):
    """Both in the folder from the start, and never waiting for each other."""
    wait("the folder reaching Ben's copy", lambda: (ben.share / "_shared/manifest.json").is_file(), 600)
    time.sleep(30)
    ben.join()
    ben.settled("the folder joined")
    for mac in (ana, ben):
        mac.lend_anyway()

    # Each carts its own panel, at the same moment.
    for mac in (ana, ben):
        mac.cart("target", mac.target[0])
    lists = lambda mac: {p.stem for p in (mac.share / "_shared" / "masters").glob("*.json")}

    def panels_done():
        for mac in (ana, ben):
            mac.finished("target", mac.target[0])
        wait("both masters listed in both copies of the folder",
             lambda: len(lists(ana)) == 2 and lists(ana) == lists(ben) and both_copies_alike(ana, ben), 900)

    # TWO_MACS_EAGER: the mosaic is carted the moment both have it, as
    # someone watching the Starmap would, while the panels are still being
    # stacked; without it, when both panels are finished. Stacking and
    # merging at once wants more memory: a 20 GB VM swapped until its system
    # disk was full.
    eager = os.environ.get("TWO_MACS_EAGER")
    if not eager:
        panels_done()
    # Nobody tells either Mac to look: each finds the other's masters in the
    # folder by itself (`state.folder_watch.SharingWatch`).
    seen = [wait(f"{mac.name}'s mosaic", lambda: list(mac.get("/api/mosaics")), LIMIT if eager else 900)
            for mac in (ana, ben)]
    if seen[0] != seen[1] or len(seen[0]) != 1:
        sys.exit(f"FAIL: the two should see one and the same mosaic: {seen}")
    (mosaic,) = seen[0]
    print(f"ok  the mosaic is {mosaic[:8]} on both Macs, before either built it")

    # Both cart the mosaic at the same moment. What one is making the other
    # leaves alone; a later look at the folder finds it finished.
    before = set(ana.images()) | set(ben.images())
    for mac in (ana, ben):
        mac.cart("mosaic", mosaic)
    if eager:
        print("ok  both carted the mosaic while their panels were still being stacked")
        panels_done()
    ended = {mac.name: mac.finished("mosaic", mosaic) for mac in (ana, ben)}
    for again in range(4):
        if not any(e.get("SKIPPED") for e in ended.values()):
            break
        wait("the two copies of the folder alike", lambda: both_copies_alike(ana, ben), 900)
        time.sleep(30)
        for mac in (ana, ben):
            if ended[mac.name].get("SKIPPED"):
                mac.look_again()
                ended[mac.name] = mac.finished("mosaic", mosaic)
    if any(e.get("SKIPPED") for e in ended.values()):
        sys.exit(f"FAIL: steps were still left to the other Mac after four more looks: {ended}")
    wait("the two copies of the folder alike", lambda: both_copies_alike(ana, ben), 900)
    of_the_mosaic = (set(ana.images()) | set(ben.images())) - before
    if not any(rel.startswith(MERGED) for rel in of_the_mosaic):
        sys.exit(f"FAIL: the mosaic is not in the folder: {sorted(of_the_mosaic)}")
    print(f"ok  both finished the mosaic {mosaic[:8]}: {len(of_the_mosaic)} images of it in the folder")
    print(json.dumps({"mosaic": mosaic, "of_the_mosaic": sorted(of_the_mosaic), "together": True}))


if __name__ == "__main__":
    main(*sys.argv[1:])
