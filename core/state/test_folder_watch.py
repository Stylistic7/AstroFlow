"""`state.folder_watch`: real OS notifications in a temp folder settle into
one check, and only for files that can be data."""
import time

from types import SimpleNamespace

from state.folder_watch import FolderWatcher, OthersWork, SharingWatch, meaningful


def test_sidecars_partials_and_hidden_files_are_not_data():
    assert meaningful("/raw/2026-10-22/350mm/Light_001.fits")
    assert meaningful("/raw/2026-10-22")                      # a folder moved in
    for name in ("Light_001.fits.json", "Light_001.fits.part", ".DS_Store", "x.lock"):
        assert not meaningful(f"/raw/{name}")


def _settles(watcher: FolderWatcher, within: float) -> bool:
    """Ask the watcher, as the scheduler's loop does, until it says a batch
    has settled or `within` seconds have passed."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if watcher.settled(time.monotonic()):
            return True
        time.sleep(0.05)
    return False


def test_a_new_file_settles_into_one_check_after_the_folder_goes_quiet(tmp_path):
    watcher = FolderWatcher()
    try:
        watcher.watch({str(tmp_path): 0.5})
        time.sleep(0.5)                                       # FSEvents needs a moment to arm
        night = tmp_path / "2026-10-22"
        night.mkdir()
        started = time.monotonic()
        for i in range(3):                                    # a batch arriving keeps resetting the clock
            (night / f"Light_{i}.fits").write_bytes(b"x" * 10)
            time.sleep(0.2)
        assert _settles(watcher, within=10)
        assert time.monotonic() - started >= 0.5 + 0.4        # quiet counted from the LAST file
        assert not _settles(watcher, within=1.0)              # one check per settled batch
    finally:
        watcher.stop()


def test_only_sidecars_never_wake_it(tmp_path):
    watcher = FolderWatcher()
    try:
        watcher.watch({str(tmp_path): 0.2})
        time.sleep(0.5)
        (tmp_path / "Light_0.fits.json").write_text("{}")
        (tmp_path / ".DS_Store").write_bytes(b"")
        assert not _settles(watcher, within=2.0)
    finally:
        watcher.stop()


def test_an_unwatched_folder_stops_counting_and_a_missing_one_is_skipped(tmp_path):
    watcher = FolderWatcher()
    try:
        watcher.watch({str(tmp_path): 0.2, str(tmp_path / "not-mounted"): 0.2})
        watcher.watch({})
        time.sleep(0.3)
        (tmp_path / "Light_0.fits").write_bytes(b"x")
        assert not _settles(watcher, within=2.0)
    finally:
        watcher.stop()


def test_a_sharing_folder_asks_for_one_pass_each_time_what_waits_in_it_changes(monkeypatch, tmp_path):
    found = {"waiting": frozenset()}
    monkeypatch.setattr("shared_output.session.folders", lambda: {})
    monkeypatch.setattr("shared_output.mirror.masters_waiting", lambda folders, out: found["waiting"])
    ctx = SimpleNamespace(output_dir=tmp_path, sharing_folders=["/share"])
    sharing = SharingWatch()

    def look(*waiting) -> bool:
        found["waiting"] = frozenset(waiting)
        return sharing.due(ctx)

    assert not look()
    assert look(("b.json", "integrate/abc.fits"))               # a master arrived
    assert not look(("b.json", "integrate/abc.fits"))           # the pass it asked for has not brought it in yet
    assert look(("b.json", "integrate/abc.fits"), ("b.json", "integrate/def.fits"))
    assert not look()                                           # all brought in
    assert look(("b.json", ""))                                 # the list went

    assert not SharingWatch().due(SimpleNamespace(output_dir=tmp_path, sharing_folders=[]))
    assert not SharingWatch().due(SimpleNamespace(output_dir=None, sharing_folders=["/share"]))


def test_a_sharing_folder_that_cannot_be_read_asks_for_nothing(monkeypatch, tmp_path):
    def unreadable():
        raise OSError("the volume is gone")
    monkeypatch.setattr("shared_output.session.folders", unreadable)
    assert not SharingWatch().due(SimpleNamespace(output_dir=tmp_path, sharing_folders=["/share"]))


def test_a_run_that_left_work_to_others_runs_again_when_what_they_finished_has_arrived(monkeypatch):
    now, there = [0.0], {"a/1.fits"}
    monkeypatch.setattr("shared_output.mirror.finished_products", lambda folders, known: set(there))
    watch = OthersWork(["/share"], clock=lambda: now[0])
    assert not watch.due()                                      # nothing new since the run
    there.add("merge/2.fits")
    assert not watch.due()                                      # something arrived: more may follow
    there.add("merge/3.fits")
    assert not watch.due()
    assert watch.due()                                          # a look with nothing more


def test_a_run_that_left_work_to_others_runs_again_after_a_while_whatever_arrived(monkeypatch):
    from shared_output.session import LOOK_AGAIN_S
    now = [0.0]
    monkeypatch.setattr("shared_output.mirror.finished_products", lambda folders, known: set())
    watch = OthersWork(["/share"], clock=lambda: now[0])
    assert not watch.due()
    now[0] = LOOK_AGAIN_S
    assert watch.due()


def test_a_busy_cluster_is_drained_for_other_peoples_masters_once_they_stop_arriving(monkeypatch, tmp_path):
    from state.folder_watch import SHARING_QUIET_S
    now, found = [0.0], {"waiting": frozenset()}
    monkeypatch.setattr("shared_output.session.folders", lambda: {})
    monkeypatch.setattr("shared_output.mirror.masters_waiting", lambda folders, out: found["waiting"])
    ctx = SimpleNamespace(output_dir=tmp_path, sharing_folders=["/share"])
    sharing = SharingWatch(clock=lambda: now[0])

    def look(*waiting) -> bool:
        found["waiting"] = frozenset(waiting)
        return sharing.due(ctx, busy=True)

    assert not look(("b.json", "1.fits"))                       # the first of a panel's masters
    now[0] += 15
    assert not look(("b.json", "1.fits"), ("b.json", "2.fits")) # the next: the wait starts again
    now[0] += SHARING_QUIET_S - 1
    assert not look(("b.json", "1.fits"), ("b.json", "2.fits"))
    now[0] += 1
    assert look(("b.json", "1.fits"), ("b.json", "2.fits"))     # nothing more for the quiet time
    assert not look(("b.json", "1.fits"), ("b.json", "2.fits"))
    # An idle cluster does not wait.
    assert sharing.due(SimpleNamespace(output_dir=tmp_path, sharing_folders=["/share"]), busy=False) is False
    found["waiting"] = frozenset({("b.json", "3.fits")})
    assert sharing.due(ctx, busy=False)


def test_a_master_a_run_could_not_bring_in_is_asked_for_again_when_its_file_has_changed_and_stood(monkeypatch, tmp_path):
    """Some folders show a file at its full size before its bytes are
    there. The run asked for it finds it unfinished; the next is asked for
    when the file has stopped changing, not at every look while it fills."""
    from state.folder_watch import SHARING_QUIET_S
    now, found = [0.0], {"waiting": frozenset()}
    monkeypatch.setattr("shared_output.session.folders", lambda: {})
    monkeypatch.setattr("shared_output.mirror.masters_waiting", lambda folders, out: found["waiting"])
    ctx = SimpleNamespace(output_dir=tmp_path, sharing_folders=["/share"])
    sharing = SharingWatch(clock=lambda: now[0])

    def look(changed: int) -> bool:
        found["waiting"] = frozenset({("b.json", "integrate/abc.fits", (4096, changed))})
        return sharing.due(ctx)

    assert look(1)                                              # it shows: a run is asked for, and cannot take it
    assert not look(1)
    for filled in (2, 3, 4):                                    # its bytes arrive
        now[0] += 15
        assert not look(filled)
    now[0] += SHARING_QUIET_S - 1
    assert not look(4)
    now[0] += 1
    assert look(4)                                              # all there, and quiet: asked for once more
    now[0] += 3600
    assert not look(4)
