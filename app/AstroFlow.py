"""AstroFlow.app's main program: a Dock icon that runs AstroFlow.

AstroFlow itself (`core/main.py`) runs as a child process, exactly as
`make start` runs it, with its output in ~/Library/Logs/AstroFlow. This
process only owns the Mac side: the Dock icon and menus, opening the
dashboard once it answers, a graceful shutdown on Quit, and the Mac's ROLE.

The role is asked once, at the first start: run everything on this Mac (the
head, which is also the single-Mac case), or join another Mac as a worker. A
worker has no dashboard, so the Dock icon's menu (right-click, or click and
hold) is where its owner looks: it shows which head the worker joined, or why
it refused (`core/state/worker_status.py`), and switches the role either way.

What the bundle ships beside the code (`app/build_app.sh`): Python with every
package, GraXpert, solve-field and libvips (`Resources/tools`,
`Resources/lib`); the index files and the Gaia catalogue the app fetches at
first start (core/refdata). Nothing comes from Homebrew.

The app bundle (`app/build_app.sh`) runs this with its own Python; from a
checkout, `uv run --with pyobjc-framework-Cocoa python app/AstroFlow.py`.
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

from AppKit import (
    NSAlert,
    NSAlertFirstButtonReturn,
    NSAlertSecondButtonReturn,
    NSApp,
    NSApplication,
    NSApplicationActivationPolicyRegular,
    NSImage,
    NSMenu,
    NSMenuItem,
    NSWorkspace,
)
from Foundation import NSBundle, NSObject, NSURL
from PyObjCTools import AppHelper
import objc

ROOT = Path(__file__).resolve().parent.parent  # the bundle's Resources/AstroFlow, or a checkout
CORE = ROOT / "core"
RESOURCES = ROOT.parent  # the bundle's Resources (from a checkout, none of the below exist)
TOOLS_BIN = RESOURCES / "tools" / "bin"
VIPS_HOME = RESOURCES / "tools" / "vips"
ICON = next((p for p in (ROOT.parent / "icon.icns", ROOT / "app" / "icon.icns") if p.exists()), None)
DASHBOARD_PORT = 8000
DASHBOARD = f"http://localhost:{DASHBOARD_PORT}"
LOG = Path.home() / "Library" / "Logs" / "AstroFlow" / "AstroFlow.log"
# The bundle's own tools, then the system's: never Homebrew's, so every Mac in
# a cluster runs the same versions whatever else it has installed.
PATH = ":".join([str(TOOLS_BIN), "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
SUPPORT = Path.home() / "Library" / "Application Support" / "AstroFlow"
# "worker" makes this Mac a worker; anything else (or no file) a head. A file,
# not NSUserDefaults: the process is the bundled Python, with no bundle id.
ROLE_FILE = SUPPORT / "role"
# What the worker is doing, written by `state.worker_status` for the menu.
WORKER_STATUS = SUPPORT / "worker_status.json"
WORKER_NEEDS = ("A worker needs the head Mac to run the same version of AstroFlow, and the "
                "head's raw and output folders to be reachable on this Mac at the same paths "
                "(share them from the head or a NAS and mount them here).")
# How long Quit waits for AstroFlow's own graceful shutdown (in-flight work
# finishing) before it interrupts it.
GRACEFUL_QUIT_S = 600

NSTerminateNow, NSTerminateCancel, NSTerminateLater = 1, 0, 2


def _dashboard_answers() -> bool:
    try:
        socket.create_connection(("localhost", DASHBOARD_PORT), timeout=1).close()
        return True
    except OSError:
        return False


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


def _menu_item(title, action, key="", target=None):
    item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
    if target is not None:
        item.setTarget_(target)
    return item


class AppDelegate(NSObject):
    child = None
    quitting = False
    restarting = False

    # --- lifecycle -------------------------------------------------------

    def applicationDidFinishLaunching_(self, _note):
        self._build_main_menu()
        NSApp.activateIgnoringOtherApps_(True)
        if _dashboard_answers():
            self._alert("AstroFlow is already running",
                        "It was started outside this app (from Terminal). Opening its dashboard.")
            webbrowser.open(DASHBOARD)
            NSApp.terminate_(None)
            return
        if not ROLE_FILE.exists():
            self._ask_role()
        self._start_child()

    @objc.python_method
    def _ask_role(self):
        """The first start's one question. Both answers write the role file,
        so it is asked once; the Dock menu changes it later."""
        choice = self._alert(
            "How should this Mac run AstroFlow?",
            "On its own, or as the head of a cluster: it runs the dashboard and does the work, and other "
            "Macs can join it later.\n\nAs a worker: it has no dashboard and takes a share of another Mac's "
            f"work. {WORKER_NEEDS}\n\nYou can change this later from the Dock icon's menu.",
            buttons=("Run everything here", "Join another Mac as a worker"))
        _write_role("head" if choice == NSAlertFirstButtonReturn else "worker")

    def applicationShouldTerminate_(self, _app):
        if self.child is None or self.child.poll() is not None:
            return NSTerminateNow
        self.quitting = True
        threading.Thread(target=self._stop_child_then_reply, daemon=True).start()
        return NSTerminateLater

    def applicationShouldHandleReopen_hasVisibleWindows_(self, _app, _flag):
        self.openDashboard_(None)
        return False

    # --- the AstroFlow process ------------------------------------------

    @objc.python_method
    def _is_head(self) -> bool:
        return not (ROLE_FILE.exists() and ROLE_FILE.read_text().strip() == "worker")

    @objc.python_method
    def _start_child(self):
        LOG.parent.mkdir(parents=True, exist_ok=True)
        if LOG.exists():
            LOG.replace(LOG.with_suffix(".previous.log"))
        env = dict(os.environ, PATH=PATH,
                   PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   ASTROFLOW_HEAD_NODE="1" if self._is_head() else "0")
        # libvips loads its plugins from here: an empty folder, never Homebrew's
        if VIPS_HOME.is_dir():
            env["VIPSHOME"] = str(VIPS_HOME)
        with open(LOG, "ab") as log:
            self.child = subprocess.Popen(
                [sys.executable, "main.py"], cwd=CORE, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        threading.Thread(target=self._watch_child, args=(self.child,), daemon=True).start()
        if self._is_head():
            threading.Thread(target=self._open_dashboard_when_up, args=(self.child,), daemon=True).start()

    @objc.python_method
    def _watch_child(self, child):
        child.wait()
        if not (self.quitting or self.restarting):
            self.performSelectorOnMainThread_withObject_waitUntilDone_("childDied:", None, False)

    def childDied_(self, _):
        choice = self._alert(
            "AstroFlow stopped unexpectedly",
            f"It exited with status {self.child.returncode}. The log has the details.",
            buttons=("Restart", "Show Log", "Quit"))
        if choice == NSAlertFirstButtonReturn:
            self._start_child()
        elif choice == NSAlertSecondButtonReturn:
            self.showLog_(None)
            self.childDied_(None)
        else:
            NSApp.terminate_(None)

    @objc.python_method
    def _open_dashboard_when_up(self, child):
        # A cold start (Ray, the web servers, the library scan) can take minutes.
        while child.poll() is None:
            if _dashboard_answers():
                webbrowser.open(DASHBOARD)
                return
            time.sleep(1)

    @objc.python_method
    def _stop_child(self):
        """AstroFlow's graceful shutdown, then its forced one: its Ctrl-C
        handling, where the first SIGINT enqueues the quit and a second runs
        its cleanup and exits. Never SIGTERM: Ray's crash handler owns SIGTERM
        in that process and kills it on the spot, leaving the web servers and
        Ray's agents running (2026-10-16)."""
        child = self.child
        if child is None or child.poll() is not None:
            return
        child.send_signal(signal.SIGINT)
        try:
            child.wait(GRACEFUL_QUIT_S)
            return
        except subprocess.TimeoutExpired:
            pass
        child.send_signal(signal.SIGINT)
        try:
            child.wait(60)
        except subprocess.TimeoutExpired:
            child.kill()

    @objc.python_method
    def _stop_child_then_reply(self):
        self._stop_child()
        self.performSelectorOnMainThread_withObject_waitUntilDone_("replyTerminate:", None, False)

    def replyTerminate_(self, _):
        NSApp.replyToApplicationShouldTerminate_(True)

    @objc.python_method
    def _restart_child(self):
        self.restarting = True
        self._stop_child()
        self.restarting = False
        self.performSelectorOnMainThread_withObject_waitUntilDone_("startChild:", None, False)

    def startChild_(self, _):
        self._start_child()

    # --- menus -----------------------------------------------------------

    @objc.python_method
    def _build_main_menu(self):
        app_menu = NSMenu.alloc().initWithTitle_("AstroFlow")
        app_menu.addItem_(_menu_item("About AstroFlow", "orderFrontStandardAboutPanel:"))
        app_menu.addItem_(NSMenuItem.separatorItem())
        app_menu.addItem_(_menu_item("Open AstroFlow", "openDashboard:", "o", self))
        app_menu.addItem_(_menu_item("Folders…", "openFolders:", ",", self))
        app_menu.addItem_(_menu_item("Show Log", "showLog:", "l", self))
        app_menu.addItem_(NSMenuItem.separatorItem())
        app_menu.addItem_(_menu_item("Hide AstroFlow", "hide:", "h"))
        app_menu.addItem_(_menu_item("Quit AstroFlow", "terminate:", "q"))
        root = _menu_item("AstroFlow", None)
        root.setSubmenu_(app_menu)
        bar = NSMenu.alloc().init()
        bar.addItem_(root)
        NSApp.setMainMenu_(bar)

    def applicationDockMenu_(self, _sender):
        """Rebuilt each time the menu opens: the status line is current."""
        menu = NSMenu.alloc().init()
        head = self._is_head()
        running = self.child is not None and self.child.poll() is None
        if head:
            line = f"Head: {'running' if running else 'stopped'}"
        else:
            line = f"Worker: {_worker_status_line() if running else 'stopped'}"
        status = _menu_item(line, None)
        status.setEnabled_(False)
        menu.addItem_(status)
        if head:
            menu.addItem_(_menu_item("Open AstroFlow", "openDashboard:", "", self))
            menu.addItem_(_menu_item("Folders…", "openFolders:", "", self))
        elif _head_dashboard():
            menu.addItem_(_menu_item("Open the Head's Dashboard", "openHeadDashboard:", "", self))
        menu.addItem_(_menu_item("Show Log", "showLog:", "", self))
        menu.addItem_(NSMenuItem.separatorItem())
        as_head = _menu_item("Head: Run Everything on This Mac", "becomeHead:", "", self)
        as_worker = _menu_item("Worker: Join Another Mac", "becomeWorker:", "", self)
        (as_head if head else as_worker).setState_(1)
        menu.addItem_(as_head)
        menu.addItem_(as_worker)
        return menu

    def openDashboard_(self, _sender):
        if self._is_head():
            webbrowser.open(DASHBOARD)

    def openFolders_(self, _sender):
        if self._is_head():
            webbrowser.open(f"{DASHBOARD}/folders")

    def showLog_(self, _sender):
        NSWorkspace.sharedWorkspace().openURL_(NSURL.fileURLWithPath_(str(LOG)))

    def openHeadDashboard_(self, _sender):
        url = _head_dashboard()
        if url:
            webbrowser.open(url)

    def becomeHead_(self, _sender):
        if not self._is_head():
            self._switch_role("head")

    def becomeWorker_(self, _sender):
        if self._is_head():
            self._switch_role("worker")

    @objc.python_method
    def _switch_role(self, role):
        if role == "worker":
            title, text = "Run this Mac as a worker?", (
                "A worker has no dashboard: it joins the head Mac on your network and takes a share of "
                f"its work. {WORKER_NEEDS} This menu will show whether it joined.")
        else:
            title, text = "Run this Mac as the head?", "The head runs the dashboard and hands work to any workers."
        if self._alert(title, text, buttons=("Switch", "Cancel")) != NSAlertFirstButtonReturn:
            return
        _write_role(role)
        threading.Thread(target=self._restart_child, daemon=True).start()

    @objc.python_method
    def _alert(self, title, text, buttons=("OK",)):
        alert = NSAlert.alloc().init()
        alert.setMessageText_(title)
        alert.setInformativeText_(text)
        for b in buttons:
            alert.addButtonWithTitle_(b)
        NSApp.activateIgnoringOtherApps_(True)
        return alert.runModal()


def main():
    # Run from the bundle, this process is the bundled Python: give the menu
    # bar and the Dock the app's own name and icon.
    NSBundle.mainBundle().infoDictionary()["CFBundleName"] = "AstroFlow"
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    if ICON:
        app.setApplicationIconImage_(NSImage.alloc().initWithContentsOfFile_(str(ICON)))
    delegate = AppDelegate.alloc().init()
    app.setDelegate_(delegate)
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
