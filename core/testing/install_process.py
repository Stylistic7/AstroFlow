"""One AstroFlow install as a process of its own, for tests of what two
installs do to each other when nothing joins them but a sharing folder.

    python -m testing.install_process NAME PANE SHARE CONTROL [first]

The process starts a Ray cluster of its own with its own stores, actors and
folders (`ray_infra.ray_local`), reads the frames of one panel of the suite's
mosaic of Orion, and then does what a person does through the pages, while
the app's own state actor runs the passes and its scheduler looks at the
sharing folder: nothing here tells an install to look at anything. The one
called `first` makes the folder; the other joins it.

It writes what happened, with the time, to CONTROL/NAME.jsonl, and waits at
two places for the test to say go (a file in CONTROL), so that both installs
cart at the same moment. Run by `shared_output/test_two_clusters.py`.

A test that has an install wait for another one to be given up for dead
cannot use the waits a real folder needs (`shared_output.session`): it
names shorter ones in the environment (`SET_ENV`), and every process of the
install takes them up as it starts (`setup_worker`).
"""
import json
import os
import sys
import time
from pathlib import Path

RECIPE = "PI Master + OSS Mosaic"
#: `{"module": {"NAME": value}}`: constants set in every process of the install.
SET_ENV = "ASTROFLOW_TEST_SET"
#: What a test puts in ASTROFLOW_TEST_WORKER_HOOK for `ray_infra.ray_local`.
WORKER_HOOK = "testing.install_process.setup_worker"


def set_constants() -> None:
    import importlib
    for module, values in json.loads(os.environ.get(SET_ENV) or "{}").items():
        for name, value in values.items():
            setattr(importlib.import_module(module), name, value)


def setup_worker() -> None:
    """What each worker process of the install does as it starts."""
    from ray_infra.worker_setup import setup_worker as the_apps
    the_apps()
    set_constants()


def main(name: str, pane: str, share: str, control: str, first: str = "") -> None:
    share, control = Path(share), Path(control)
    log = open(control / f"{name}.jsonl", "a", buffering=1)

    def say(what: str, **more) -> None:
        log.write(json.dumps({"t": time.time(), "what": what, **more}) + "\n")

    def wait(what: str, done, seconds: float = 1500.0):
        end = time.time() + seconds
        while time.time() < end:
            found = done()
            if found:
                say(what)
                return found
            time.sleep(1.0)
        say("TIMED OUT", waiting_for=what)
        sys.exit(f"{name}: timed out waiting for {what}")

    set_constants()
    from ray_infra.ray_local import enable_test_mode
    enable_test_mode()
    import ray
    from context import context
    from context.context import _get_namespace
    from mosaics.orion_mosaic import add_orion_mosaic_images
    from shared_output import session
    from state.actor import state
    from state.network_settings import cluster_id, update_network_settings
    from state.types import Action
    from testing.test_context import make_test_context

    kept = make_test_context()      # the folders live as long as this does
    update_network_settings(ray_head_node_enabled=True)
    say("started", cluster=cluster_id())
    add_orion_mosaic_images(panes=[int(pane)], add_calibration_frames=False, add_noise=False)
    idle = lambda: not state.is_busy()

    def a_pass() -> None:
        state.enqueue(Action(type="run_entire_graph"))
        time.sleep(2.0)
        wait("idle", idle)

    a_pass()
    (panel,) = wait("its own panel", lambda: list(context.targets or {}))
    scheduler = ray.get_actor("scheduler", namespace=_get_namespace())
    scheduler.start_folder_watch.remote(interval_s=3600.0, start_delay_s=0.0)

    email = f"{name}@example.org"
    if first:
        session.add(share, email, RECIPE)
    else:
        wait("the folder's recipe", lambda: session.view(share).manifest() is not None)
        session.add(share, email, accept=session.look(share)["digest"])
    session.lend_anyway(True, folder=share)     # three frames and no flats: the share check would hold it back
    state.drain_and_restart()
    time.sleep(2.0)
    wait("in the folder", idle)
    carted_as = session.recipe(share)[0]

    wait("go: cart the panel", (control / "cart-panels").exists)
    session.cart(share, "target", panel)
    state.drain_and_restart()
    # From here on nobody tells this install anything about the other one.
    # The mosaic is stored a moment before its second panel is.
    (mosaic,) = wait("the mosaic of the two panels",
                     lambda: len(context.targets or {}) == 2 and list(context.mosaics or {}))
    say("mosaic", id=mosaic, busy=state.is_busy(), panels=len(context.targets or {}))
    wait("its panel finished", lambda: idle() and _complete("target", panel, carted_as))

    wait("go: cart the mosaic", (control / "cart-mosaic").exists)
    session.cart(share, "mosaic", mosaic)
    state.drain_and_restart()
    graph = wait("the mosaic finished", lambda: _complete("mosaic", mosaic, carted_as))
    wait("its run over", idle)      # the last image is signed and sent as the run ends
    say("report", cluster=cluster_id(), mosaic=mosaic, products=_products(Path(context.output_dir)),
        panels=sorted({word for meta in graph["state"].values()
                       for word in (meta.get("description") or "").split(" · ") if word.startswith("Panel ")}),
        tagged=sorted(f"{meta.get('displayName')}:{meta['description'].split(' · ')[-1]}"
                      for meta in graph["state"].values() if meta.get("icon")))
    wait("go: stop", (control / "stop").exists)
    del kept


def _complete(kind: str, ident: str, pipeline: str):
    """The served graph of a cart entry, once every step of it has succeeded."""
    from web_server.backend.compute_graphs import _workflow_graph
    graph = _workflow_graph([(kind, ident)], pipeline)
    states = [meta.get("state") for meta in graph["state"].values()]
    return graph if states and all(s == "SUCCEEDED" for s in states) else None


def _products(output_dir: Path) -> dict:
    """`{path in the output folder: [checksum, the cluster that made it, whether it is whole]}`
    of every finished image."""
    from products.done_record import arrived, checksum, made_by, whole
    return {p.relative_to(output_dir).as_posix(): [checksum(p), made_by(p), whole(p)]
            for p in sorted(output_dir.rglob("*"))
            if p.suffix in (".fits", ".xisf", ".tiff") and "_shared" not in p.parts and arrived(p)}


if __name__ == "__main__":
    main(*sys.argv[1:])
