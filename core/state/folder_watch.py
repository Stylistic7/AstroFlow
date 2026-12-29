"""Watching the raw data folders and the output folder's imported masters.

The operating system says when something under a folder changes (FSEvents
on macOS, inotify on Linux, ReadDirectoryChanges on Windows, through
`watchdog`); a folder that has then been quiet for its settling time is
compared with its last scan, and a real difference drains the graph and
queues a pass — exactly what the hourly check does, an hour sooner.

Two rules keep it from starting passes nobody needs:
* QUIET first: a copy or a sync in progress keeps resetting the folder's
  clock, so a pass never starts on half a batch. The imported masters wait out
  `shared_masters.SETTLED_AFTER_S`, so the files that woke it are old
  enough to be measured by the pass they start.
* A DIFFERENCE, not an event: AstroFlow's own sidecars, a file the ASIAir
  download already handed to a pass, a touch that changed nothing — all
  leave the folder equal to its last scan, and nothing happens.

Changes made by another machine on a network share raise no event here;
the hourly check (`folders_changed` too) is the fallback for those.

A sharing folder is not watched this way but looked at (`SharingWatch`):
what arrives in it was written by another machine, through a sync tool, a
network drive or a folder shared into a virtual machine, and several of
those raise no event. The look reads a few small files, so it is made
every few seconds, and other people's masters start a pass, and show on
the pages, as soon as they have arrived.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import structlog

log = structlog.get_logger()

RAW_QUIET_S = 120.0

#: How often the sharing folders are looked at for other people's masters.
SHARING_LOOK_S = 15.0

#: How long what waits in them must stay as it is before a pass that is
#: running is drained for it: a panel's masters arrive one by one.
SHARING_QUIET_S = 30.0

#: Names that never mean new data: sidecars, partial downloads, Finder litter.
_IGNORED_SUFFIXES = (".json", ".part", ".tmp", ".lock")


def meaningful(path: str) -> bool:
    name = Path(path).name
    return not (name.startswith(".") or name.lower().endswith(_IGNORED_SUFFIXES))


def raw_dirs_changed(ctx) -> bool:
    """Whether any reachable raw data folder differs from its last scan."""
    from metadata.library_scan import dir_available, load_record, scan_dir
    for folder in (ctx.input_dirs or []):
        if not dir_available(folder):
            continue
        known = load_record(folder)
        if known is None or known.fingerprint != scan_dir(folder).fingerprint:
            return True
    return False


def folders_changed(ctx) -> bool:
    from metadata.shared_masters import changed
    from shared_output import session
    from shared_output.mirror import bring_in_masters
    adopted = []
    if ctx.output_dir is not None and (ctx.sharing_folders or []):
        try:
            adopted = session.adopt()       # a new recipe moves what is carted into its folder
            bring_in_masters(session.folders(), ctx.output_dir)
        except Exception as e:
            log.warning("could not read the sharing folders", error=repr(e))
    return bool(adopted) or raw_dirs_changed(ctx) or changed(ctx.output_dir)


class SharingWatch:
    """Whether a pass is due because of the sharing folders: another
    cluster's master has arrived that this one has not brought in, or one
    it brought in is listed no longer (`mirror.masters_waiting`). Due once
    for each such state: the pass it starts brings the masters in, and
    until that has happened the same answer is not given twice. A cluster
    that is `busy` is asked only when the state has stood for
    `SHARING_QUIET_S`, so the masters of one panel, which its maker lists
    one by one, drain a running pass once and not six times."""

    def __init__(self, clock=time.monotonic):
        self._asked: frozenset = frozenset()
        self._seen: tuple = (frozenset(), 0.0)      # what waits, and since when
        self._clock = clock
        self._error = None

    def due(self, ctx, busy: bool = False) -> bool:
        from shared_output import session
        from shared_output.mirror import masters_waiting
        if ctx.output_dir is None or not (ctx.sharing_folders or []):
            return False
        try:
            waiting = masters_waiting(session.folders(), ctx.output_dir)
            self._error = None
        except Exception as e:
            if repr(e) != self._error:     # said once, not every few seconds
                self._error = repr(e)
                log.warning("could not look at the sharing folders", error=repr(e))
            return False
        now = self._clock()
        if waiting != self._seen[0]:
            self._seen = (waiting, now)
        if not waiting:
            self._asked = waiting
            return False
        if waiting == self._asked or (busy and now - self._seen[1] < SHARING_QUIET_S):
            return False
        self._asked = waiting
        return True


class OthersWork:
    """After a run that left units of work to other clusters
    (`shared_output.turns`): whether to run again now. It is time when a
    product somebody finished has arrived in a sharing folder since that
    run and the look after it found no more arriving, and in any case
    after `LOOK_AGAIN_S`, to take over what the others dropped."""

    def __init__(self, folders, clock=time.monotonic):
        from shared_output.session import LOOK_AGAIN_S
        self._folders, self._clock = list(folders), clock
        self._known = frozenset(self._finished())
        self._arriving = False
        self._latest = clock() + LOOK_AGAIN_S

    def _finished(self) -> set:
        from shared_output.mirror import finished_products
        try:
            return finished_products(self._folders, getattr(self, "_known", frozenset()))
        except OSError:
            return set(getattr(self, "_known", ()))    # a folder that cannot be read has nothing new

    def due(self) -> bool:
        if self._clock() >= self._latest:
            return True
        new = self._finished() - self._known
        self._known |= new
        if new:
            self._arriving = True       # more of the same unit may be on its way: one quiet look first
            return False
        return self._arriving


class FolderWatcher:
    """Recursive OS watches on `folders` ({path: quiet_s}); `on_settled()`
    runs (on the watcher's own thread) once every folder that saw a
    meaningful event has been quiet for its time."""

    def __init__(self, on_settled, poll_s: float = 5.0):
        from watchdog.observers import Observer
        self._on_settled = on_settled
        self._poll_s = poll_s
        self._observer = Observer()
        self._watches: dict[str, tuple] = {}      # folder -> (watch, quiet_s)
        self._last_event: dict[str, float] = {}   # folder -> monotonic time of its latest event
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._observer.start()
        self._thread = threading.Thread(target=self._loop, name="folder-watch", daemon=True)
        self._thread.start()

    def watch(self, folders: dict[str, float]) -> None:
        """Watch exactly `folders` from now on; a folder that is missing
        (an unmounted volume) is skipped until a later call finds it."""
        from watchdog.events import FileSystemEventHandler

        watcher = self

        class _Handler(FileSystemEventHandler):
            def __init__(self, folder):
                self.folder = folder

            def on_any_event(self, event):
                # A folder's "modified" only echoes a child's own event (a
                # sidecar written into it would otherwise count); opens and
                # closes change nothing.
                if event.event_type in ("opened", "closed", "closed_no_write") or (
                        event.is_directory and event.event_type == "modified") or (
                        Path(event.src_path) == Path(self.folder)):
                    return
                paths = (event.src_path, getattr(event, "dest_path", "") or "")
                if any(p and meaningful(p) for p in paths):
                    with watcher._lock:
                        watcher._last_event[self.folder] = time.monotonic()

        with self._lock:
            for folder in set(self._watches) - set(folders):
                self._observer.unschedule(self._watches.pop(folder)[0])
                self._last_event.pop(folder, None)
            for folder, quiet_s in folders.items():
                if folder in self._watches:
                    self._watches[folder] = (self._watches[folder][0], quiet_s)
                elif Path(folder).is_dir():
                    watch = self._observer.schedule(_Handler(folder), folder, recursive=True)
                    self._watches[folder] = (watch, quiet_s)
                    log.info("watching folder", folder=folder, quiet_s=quiet_s)

    def settled(self, now: float) -> bool:
        """Some folder saw events and every folder with events is quiet."""
        with self._lock:
            if not self._last_event:
                return False
            if any(now - t < self._watches[f][1] for f, t in self._last_event.items()):
                return False
            self._last_event.clear()
            return True

    def _loop(self) -> None:
        while not self._stop.wait(self._poll_s):
            if self.settled(time.monotonic()):
                try:
                    self._on_settled()
                except Exception as e:     # never let one bad check kill the watcher
                    log.warning("folder watch check raised", error=str(e))

    def stop(self) -> None:
        self._stop.set()
        self._observer.stop()
        self._observer.join(timeout=5)
