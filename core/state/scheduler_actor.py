import os, asyncio, time, ray


def _get_namespace() -> str:
    return os.environ.get("ASTROFLOW_MOCK_NAMESPACE", "AstroFlow")


@ray.remote(max_restarts=-1, max_task_retries=-1)
class SchedulerActor:
    def __init__(self):
        self._tasks: dict[str, asyncio.Task] = {}
        self._guide_streams: dict = {}  # rig key -> (ip, Task)

    def _every(self, name: str, interval_s: float, start_delay_s: float, tick, on_loop: bool = False) -> None:
        """Run `tick()` every `interval_s`, first after `start_delay_s`, on a
        task kept under `name`; asking again for a name that runs changes
        nothing. `tick` runs on a thread, so its I/O never holds up this
        actor; `on_loop` runs it on the actor's own loop. A tick that raises
        is reported and the next one still comes."""
        if name in self._tasks:
            return

        async def loop() -> None:
            await asyncio.sleep(start_delay_s)
            while True:
                try:
                    if on_loop:
                        tick()
                    else:
                        await asyncio.to_thread(tick)
                except Exception as e:
                    print(f"### {name} raised, ignoring: {e}")
                await asyncio.sleep(interval_s)

        self._tasks[name] = asyncio.get_event_loop().create_task(loop())

    async def start_asiair_download_poller(
        self, interval_s: float, start_delay_s: float = 0.0,
    ) -> None:
        """Download from the ASIAirs on this actor's own timer, whatever the
        compute graph is doing: downloads are pure I/O. Only the drain and
        restart goes through the StateActor, and only when new files landed."""
        self._every("ASIAir poll", interval_s, start_delay_s, _run_asiair_download_and_maybe_restart)

    async def start_folder_watch(
        self, interval_s: float, start_delay_s: float = 0.0, sync_s: float = 60.0,
        sharing_s: float | None = None,
    ) -> None:
        """Watch the raw data folders and the imported masters (`state.folder_watch`):
        OS change notifications settle into a check within minutes, and every
        `interval_s` the same check runs anyway, for changes no notification
        reports (another machine writing to a network share). The watched
        set follows the configured folders every `sync_s`. The sharing
        folders are looked at every `sharing_s` for other people's masters."""
        if "folder watch" in self._tasks:
            return
        from state.folder_watch import SHARING_LOOK_S
        self._tasks["folder watch"] = asyncio.get_event_loop().create_task(
            self._folder_watch_loop(interval_s, start_delay_s, sync_s, sharing_s or SHARING_LOOK_S)
        )

    async def _folder_watch_loop(
        self, interval_s: float, start_delay_s: float, sync_s: float, sharing_s: float,
    ) -> None:
        from state.folder_watch import FolderWatcher, SharingWatch
        watcher = None
        try:
            await asyncio.sleep(start_delay_s)
            watcher = FolderWatcher()
            sharing = SharingWatch()
            next_check = time.monotonic() + interval_s
            next_sync = 0.0
            while True:
                try:
                    now = time.monotonic()
                    if now >= next_sync:
                        next_sync = now + sync_s
                        await asyncio.to_thread(watcher.watch, _watched_folders())
                    check = watcher.settled(time.monotonic())
                    if now >= next_check:
                        next_check, check = now + interval_s, True
                    if check:
                        await asyncio.to_thread(_check_folders_and_maybe_restart)
                    else:
                        await asyncio.to_thread(_look_at_sharing_folders_and_maybe_restart, sharing)
                except Exception as e:
                    print(f"### folder watch raised, ignoring: {e}")
                await asyncio.sleep(min(sync_s, sharing_s))
        finally:
            if watcher is not None:
                watcher.stop()

    async def start_asiair_live_poller(
        self, interval_s: float = 5.0, start_delay_s: float = 5.0,
    ) -> None:
        """Poll the discovered ASIAirs for live state (capture progress,
        connected camera, last GoTo target, firmware/temp/location).

        Separate from the SMB download poller because the cadences are
        very different — file downloads happen on an hourly cycle, but
        live state needs to refresh every few seconds during an active
        session. Runs on its own task, with the socket I/O on a thread, so
        it doesn't share the download poller's timer.
        """
        self._every("ASIAir live-poll", interval_s, start_delay_s, _poll_asiairs_live)

    async def start_asiair_guide_event_streams(
        self, start_delay_s: float = 5.0, restart_interval_s: float = 30.0,
    ) -> None:
        """Spawn one persistent guide-event-stream listener per discovered
        ASIAir. The stream parses PHD2 GuideStep notifications (every ~1s
        during guiding) into a rolling buffer the panel endpoint reads.

        Re-checks the asiair_devices list every `restart_interval_s`: if a
        new ASIAir appears, we spawn its listener; if one disappears, we
        cancel. Each listener auto-reconnects on transient TCP failures,
        so the supervisor only handles add/remove."""
        self._every("guide stream supervisor", restart_interval_s, start_delay_s,
                    self._supervise_guide_streams, on_loop=True)

    def _supervise_guide_streams(self) -> None:
        from context import context
        # Keyed by rig (the device serial), so a rig that moved to another IP
        # gets a fresh listener there. Rigs never leave the list, so a
        # listener that gave up (the rig was off when it first connected) is
        # respawned here.
        wanted = {r["key"]: r["ip"] for r in (context.asiair_devices or []) if r.get("ip")}
        for key, (ip, task) in list(self._guide_streams.items()):
            if wanted.get(key) != ip or task.done():
                task.cancel()
                del self._guide_streams[key]
                print(f"### guide stream: stopped for {key} ({ip})")
        for key, ip in wanted.items():
            if key in self._guide_streams:
                continue
            from asiair.guide_event_stream import stream_one
            task = asyncio.get_event_loop().create_task(asyncio.to_thread(stream_one, ip, key))
            self._guide_streams[key] = (ip, task)
            print(f"### guide stream: started for {key} ({ip})")

    async def start_planner_refresh(
        self, interval_s: float = 3600.0, start_delay_s: float = 300.0,
    ) -> None:
        """Keep the stored next-night plan current (`planner.refresh`): once
        an hour, regenerate it if it is for another night or older inputs (a
        master landed, the cart changed), so the planner page rarely waits.
        The planning itself is a subprocess; this loop only checks and
        starts it."""
        self._every("planner refresh", interval_s, start_delay_s, _refresh_plan)

    async def start_ray_metrics_poller(
        self, interval_s: float = 1.0, start_delay_s: float = 1.0,
    ) -> None:
        """1 Hz cluster CPU / memory / object-store sampler that
        feeds the Ray status chip's sparklines. Runs HERE because
        this actor is already inside the Ray cluster and has the
        `ray.*` API readily available; the gunicorn workers don't
        (the SSE worker doesn't call `ray.init`, and the main app
        worker uses sync workers, neither of which is a natural
        host for a long-running 1 Hz loop).
        """
        self._every("ray_metrics sample", interval_s, start_delay_s, _sample_ray_metrics, on_loop=True)

    async def sample_ray_metrics_once(self) -> None:
        """Synchronously trigger one ray_metrics sample. Bypasses the
        1 Hz loop. Exists so integration tests can deterministically
        kick a sample and then immediately assert on the diskcache —
        without it, tests would have to start the poller and sleep
        for an interval, racing on timing."""
        from web_server.backend.ray_metrics import sample_once
        sample_once()

    async def get_node_id_for_introspection(self) -> str:
        """Return the Ray node ID this actor is currently scheduled on.
        Test-only — used to assert the head-pin actually placed the
        actor on the driver's node, not silently on a worker (the bug
        that left the Flask diskcache reader looking at stale data)."""
        return ray.get_runtime_context().get_node_id()

    async def stop(self) -> None:
        tasks = [*self._tasks.values(), *(task for _ip, task in self._guide_streams.values())]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _poll_asiairs_live() -> None:
    from asiair.live_poller import tick
    tick()


def _refresh_plan() -> None:
    from context import context
    from planner.refresh import refresh_if_stale
    print(f"### planner refresh: {refresh_if_stale(context)}")


def _sample_ray_metrics() -> None:
    """One sample, and the pages told that it landed: `announce` is a
    cross-process queue put, so it reaches the web workers' event stream
    from this actor."""
    from web_server.backend.ray_metrics import sample_once
    from web_server.backend.announcer import announce
    sample_once()
    announce("ray_status")


def _drain_and_restart(why: str) -> None:
    """Have the StateActor drain the pass that runs and queue a new one."""
    print(f"### {why}")
    state = ray.get_actor("state", namespace=_get_namespace())
    ray.get(state.drain_and_restart.remote())


def _watched_folders() -> dict[str, float]:
    """{folder: quiet seconds}: raw data folders settle quickly; the
    imported masters outwait the age at which a first-seen one is measured.
    The masters other clusters list in a sharing folder are looked for
    (`_look_at_sharing_folders_and_maybe_restart`), not watched."""
    from context import context
    from metadata.shared_masters import SETTLED_AFTER_S, imports_dir
    from state.folder_watch import RAW_QUIET_S
    folders = {str(d): RAW_QUIET_S for d in (context.input_dirs or [])}
    if context.output_dir:
        folders[str(imports_dir(context.output_dir))] = SETTLED_AFTER_S + 30.0
    return folders


def _check_folders_and_maybe_restart() -> None:
    """A raw data folder or the output folder's masters of other people
    differ from their last scan (frames copied in, another member listed or
    dropped a master): drain and queue a pass."""
    from context import context
    from state.folder_watch import folders_changed

    if folders_changed(context):
        _drain_and_restart("input folders or other people's masters changed: draining graph")


def _look_at_sharing_folders_and_maybe_restart(sharing) -> None:
    """Other people's masters have arrived in a sharing folder, or one of
    them is listed no longer (`folder_watch.SharingWatch`): drain and queue
    the pass that brings them in."""
    from context import context

    state = ray.get_actor("state", namespace=_get_namespace())
    if sharing.due(context, busy=ray.get(state.is_busy.remote())):
        _drain_and_restart("other people's masters changed in a sharing folder: draining graph")


def _run_asiair_download_and_maybe_restart() -> None:
    """Download from all ASIAir devices in parallel; if new files landed
    on disk, ask the StateActor to drain and restart the compute graph: a
    pass for each batch, so the masters follow the night as it happens."""
    from context import context
    from file_io.find_image_files import find_image_files
    from asiair.download_asiair import download_from_asiair

    # The live poller's rig list: found by port scan, keyed by serial.
    rigs = list(context.asiair_devices or [])
    if not rigs:
        return

    input_dirs = context.input_dirs or []
    if not input_dirs:
        return

    dest = input_dirs[0]
    files_before = sum(len(find_image_files(str(d))) for d in input_dirs)

    # Fan out one Ray task per device so downloads parallelize across
    # whichever cluster nodes have a path to the ASIAir.
    refs = [
        # The first arg is only a FALLBACK label: the downloader names
        # the per-rig folder from the frames' FOCALLEN (see
        # RIG_NAMES_BY_FOCAL_LENGTH); the rig's own name stands in when
        # a frame has no mapped focal length.
        download_from_asiair.remote(rig.get("name") or rig["ip"], rig["ip"], dest)
        for rig in rigs
    ]
    ray.get(refs)

    # Tell connected web clients to refetch the ASIAir panel — the
    # newest-file mtime / active-state dot are derived from on-disk
    # Stack state, so any newly downloaded frames may shift the
    # rendering. Fires even when no new files arrived, so the panel
    # can show the dot dimming when the cycle completes without
    # producing anything new.
    try:
        from web_server.backend.announcer import announce
        announce("asiair_devices")
    except Exception as e:
        print(f"### scheduler_actor: asiair_devices announce failed: {e}")

    files_after = sum(len(find_image_files(str(d))) for d in input_dirs)
    new_files = files_after - files_before

    if new_files > 0:
        _drain_and_restart(f"ASIAir poller draining graph: {new_files} new files")
