"""AstroFlow's Windows launcher: a tray icon that runs AstroFlow.

AstroFlow itself (`core/main.py`) runs as a child process, as `app/AstroFlow.py`
runs it on the Mac, with its output in %LOCALAPPDATA%\\AstroFlow\\Logs. This
process owns only the Windows side: the tray icon and its menu, opening the
dashboard once it answers, a graceful quit, and the machine's ROLE.

The role is asked once, at the first start: run everything on this PC (the
head, which is also the single-machine case), or join another computer as a
worker. A worker has no dashboard, so the tray menu is where its owner looks:
it shows which head the worker joined, or why it refused
(`core/state/worker_status.py`), and switches the role either way.

The installer runs this with the bundled Python (pythonw.exe, no console) and
puts the bundled tools on PATH through the environment below; from a
checkout, `uv run pythonw app/windows/AstroFlow.pyw`.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import pystray
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]      # the install's AstroFlow folder, or a checkout
CORE = ROOT / "core"
TOOLS = ROOT.parent / "tools"                   # the installer's, beside AstroFlow; absent from a checkout
DASHBOARD_PORT = 8000
DASHBOARD = f"http://localhost:{DASHBOARD_PORT}"
SUPPORT = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "AstroFlow"
LOGS = SUPPORT / "Logs"
LOG = LOGS / "AstroFlow.log"
# "worker" makes this PC a worker; anything else (or no file) the head.
ROLE_FILE = SUPPORT / "role"
# What the worker is doing, written by `state.worker_status` for the menu.
WORKER_STATUS = SUPPORT / "worker_status.json"
WORKER_NEEDS = ("A worker needs the head to run the same version of AstroFlow, and the head's raw "
                "and output folders to be reachable from this PC at the same paths (a shared folder "
                "by the same UNC path or drive letter on every machine).")
ICON = next((p for p in (ROOT.parent / "icon.ico", ROOT / "app" / "windows" / "icon.ico")
             if p.exists()), None)
# How long Quit waits for AstroFlow's own graceful shutdown (in-flight work
# finishing) before it interrupts it, then kills it.
GRACEFUL_QUIT_S = 600


def _dashboard_answers() -> bool:
    try:
        socket.create_connection(("localhost", DASHBOARD_PORT), timeout=1).close()
        return True
    except OSError:
        return False


def _is_head() -> bool:
    return not (ROLE_FILE.exists() and ROLE_FILE.read_text().strip() == "worker")


def _write_role(role: str) -> None:
    ROLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    ROLE_FILE.write_text(role)


def _worker_status() -> dict | None:
    try:
        return json.loads(WORKER_STATUS.read_text())
    except (OSError, ValueError):
        return None


def _worker_status_line() -> str:
    """One line from the worker's status file: the same wording as
    `state.worker_status.describe`, kept here because this process runs
    without the core on its path."""
    status = _worker_status()
    if not status:
        return "looking for a head on your network…"
    head = status.get("head") or {}
    who = head.get("host") or head.get("ip") or "the head"
    state = status.get("state")
    if state == "joined":
        return f"joined {who}"
    if state == "refused":
        return f"not joined: {(status.get('problems') or ['could not join'])[0]}"
    if state == "found":
        return f"found {who}, joining…"
    if state == "left":
        return f"left {who}; looking again…"
    return "looking for a head on your network…"


def _head_dashboard() -> str | None:
    """The head's dashboard URL, once a worker knows its head."""
    head = (_worker_status() or {}).get("head") or {}
    return f"http://{head['ip']}:{DASHBOARD_PORT}" if head.get("ip") else None


def _environment() -> dict[str, str]:
    """The bundled tools first on PATH, where the bundled data is, and the
    role; a checkout has no bundled tools and runs with the machine's own."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               ASTROFLOW_HEAD_NODE="1" if _is_head() else "0")
    paths = [str(TOOLS / "bin"), str(TOOLS / "solve-field" / "bin"), str(TOOLS / "vips" / "bin")]
    env["PATH"] = os.pathsep.join([*(p for p in paths if Path(p).is_dir()), env.get("PATH", "")])
    if (TOOLS / "vips").is_dir():
        env["VIPSHOME"] = str(TOOLS / "vips")
    return env


def _ask(title: str, text: str, buttons: tuple[str, str]) -> int:
    """A question with two labelled buttons; the index of the one chosen
    (the first when the window is closed). Tk when it is there, else the
    system box with Yes for the first answer and No for the second."""
    try:
        import tkinter as tk
    except ImportError:
        import ctypes
        yes_no, idyes = 0x04, 6
        return 0 if ctypes.windll.user32.MessageBoxW(None, text + f"\n\nYes: {buttons[0]}\nNo: {buttons[1]}",
                                                       title, yes_no) == idyes else 1
    chosen = [0]
    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)
    tk.Label(root, text=text, justify="left", wraplength=460, padx=16, pady=12).pack()
    row = tk.Frame(root, padx=16, pady=12)
    row.pack(fill="x")
    for i, label in enumerate(buttons):
        def pick(i=i):
            chosen[0] = i
            root.destroy()
        tk.Button(row, text=label, width=28, command=pick).pack(side="left", padx=4)
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.eval("tk::PlaceWindow . center")
    root.attributes("-topmost", True)
    root.mainloop()
    return chosen[0]


class Launcher:
    def __init__(self):
        self.child: subprocess.Popen | None = None
        self.quitting = False
        self.icon = pystray.Icon("AstroFlow", self._image(), "AstroFlow", menu=pystray.Menu(self._items))

    def _items(self):
        """Rebuilt each time the menu opens, so the status line is current."""
        head = _is_head()
        running = self.child is not None and self.child.poll() is None
        if head:
            line = f"Head: {'running' if running else 'stopped'}"
        else:
            line = f"Worker: {_worker_status_line() if running else 'stopped'}"
        yield pystray.MenuItem(line, None, enabled=False)
        if head:
            yield pystray.MenuItem("Open AstroFlow", lambda: webbrowser.open(DASHBOARD), default=True)
            yield pystray.MenuItem("Folders…", lambda: webbrowser.open(f"{DASHBOARD}/folders"))
        elif _head_dashboard():
            yield pystray.MenuItem("Open the Head's Dashboard", lambda: webbrowser.open(_head_dashboard()), default=True)
        yield pystray.MenuItem("Show Log", lambda: os.startfile(LOG))
        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem("Head: Run Everything on This PC", lambda: self._switch_role("head"), checked=lambda _: head)
        yield pystray.MenuItem("Worker: Join Another Computer", lambda: self._switch_role("worker"), checked=lambda _: not head)
        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem("Quit AstroFlow", self._quit)

    @staticmethod
    def _image() -> Image.Image:
        return Image.open(ICON) if ICON else Image.new("RGB", (64, 64), (30, 60, 120))

    def run(self):
        if _dashboard_answers():
            webbrowser.open(DASHBOARD)      # already running (from a terminal): just open it
            return
        if not ROLE_FILE.exists():
            self._ask_role()
        self._start_child()
        self.icon.run()

    def _ask_role(self):
        """The first start's one question. Both answers write the role file,
        so it is asked once; the tray menu changes it later."""
        choice = _ask(
            "How should this PC run AstroFlow?",
            "On its own, or as the head of a cluster: it runs the dashboard and does the work, and other "
            "computers can join it later.\n\nAs a worker: it has no dashboard and takes a share of another "
            f"computer's work. {WORKER_NEEDS}\n\nYou can change this later from the tray icon's menu.",
            ("Run everything here", "Join another computer as a worker"))
        _write_role("head" if choice == 0 else "worker")

    def _switch_role(self, role: str):
        if (role == "head") == _is_head():
            return
        if role == "worker":
            title, text = "Run this PC as a worker?", (
                "A worker has no dashboard: it joins the head on your network and takes a share of its "
                f"work. {WORKER_NEEDS} The tray menu will show whether it joined.")
        else:
            title, text = "Run this PC as the head?", "The head runs the dashboard and hands work to any workers."
        if _ask(title, text, ("Switch", "Cancel")) != 0:
            return
        _write_role(role)
        threading.Thread(target=self._restart_child, daemon=True).start()

    def _start_child(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        if LOG.exists():
            LOG.replace(LOG.with_suffix(".previous.log"))
        # Its own process group: Quit sends it Ctrl-Break (main.py quits on
        # SIGBREAK as on Ctrl-C), and a console Ctrl-C never reaches it.
        with open(LOG, "ab") as log:
            self.child = subprocess.Popen(
                [sys.executable.replace("pythonw.exe", "python.exe"), "main.py"], cwd=CORE,
                env=_environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
        threading.Thread(target=self._watch_child, args=(self.child,), daemon=True).start()
        if _is_head():
            threading.Thread(target=self._open_dashboard_when_up, args=(self.child,), daemon=True).start()

    def _watch_child(self, child):
        code = child.wait()
        if not self.quitting and child is self.child:
            self.icon.notify(f"AstroFlow stopped unexpectedly (exit {code}). See Show Log.", "AstroFlow")

    def _open_dashboard_when_up(self, child):
        # A cold start (Ray, the web servers, the library scan) can take minutes.
        while child.poll() is None:
            if _dashboard_answers():
                webbrowser.open(DASHBOARD)
                return
            time.sleep(1)

    def _stop_child(self):
        """AstroFlow's graceful shutdown (one Ctrl-Break), then its forced
        one (a second), then the kill."""
        child = self.child
        if child is None or child.poll() is not None:
            return
        for wait in (GRACEFUL_QUIT_S, 60):
            child.send_signal(signal.CTRL_BREAK_EVENT)
            try:
                child.wait(wait)
                return
            except subprocess.TimeoutExpired:
                pass
        child.kill()

    def _restart_child(self):
        self._stop_child()
        self._start_child()

    def _quit(self):
        self.quitting = True
        threading.Thread(target=lambda: (self._stop_child(), self.icon.stop()), daemon=True).start()


if __name__ == "__main__":
    Launcher().run()
