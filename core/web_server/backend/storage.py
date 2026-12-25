"""Where AstroFlow reads raw frames from and writes everything it makes.

The folders are the user's choice, kept in the durable store
(`context.input_dirs`, `context.scratch_dir`, `context.output_dir`). Until
all three are set nothing is scanned or built (`state/actor.py`). Changing
them re-runs the graph: a new input folder is scanned, and a new output
folder is rebuilt, because every product is filed under the output folder.
The scratch folder holds working files that can be deleted at any time
(`file_io/scratch.py`). The private folder keeps what the steps before a
master make (`file_io/private.py`); it has a place of its own until the
user chooses another.
"""
import subprocess
import sys
from itertools import combinations
from pathlib import Path

from flask import Blueprint, abort, jsonify, request

from context import local_context as context

storage_bp = Blueprint("storage", __name__)


def _current() -> dict:
    from file_io.private import default
    scratch, output = context.scratch_dir, context.output_dir
    return {
        "input_dirs": [str(d) for d in (context.input_dirs or [])],
        "scratch_dir": str(scratch) if scratch else None,
        "output_dir": str(output) if output else None,
        "private_dir": str(context.private_dir or default()),
        "shared_dirs": [str(d) for d in (context.shared_dirs or [])],
    }


def for_nodes() -> dict:
    """The folders as every machine of the cluster must see them: the
    choices, and the private folder's mark (`file_io.private.mark`)."""
    from file_io.private import mark
    folders = _current()
    try:
        Path(folders["private_dir"]).mkdir(parents=True, exist_ok=True)
        return {**folders, "private_mark": mark(folders["private_dir"], make=True)}
    except OSError:
        return {**folders, "private_mark": None}


def _folder(raw, what: str) -> Path:
    path = Path(str(raw or "").strip()).expanduser()
    if not path.is_absolute():
        abort(400, description=f"{what} must be a full path, like /Volumes/Astro/Raw")
    if not path.is_dir():
        abort(400, description=f"{what} {path} is not a folder this Mac can see")
    return path


@storage_bp.route("/api/storage", methods=["GET"])
def get_storage():
    return jsonify(for_nodes())


@storage_bp.route("/api/storage", methods=["PUT"])
def put_storage():
    from state.actor import state

    body = request.get_json(force=True)
    inputs = [_folder(d, "Raw data folder") for d in body.get("input_dirs") or []]
    if not inputs:
        abort(400, description="Add at least one raw data folder")
    scratch = _folder(body.get("scratch_dir"), "Scratch folder")
    output = _folder(body.get("output_dir"), "Output folder")
    from file_io.private import default
    if not str(body.get("private_dir") or "").strip() or Path(body["private_dir"]).expanduser() == default():
        default().mkdir(parents=True, exist_ok=True)
    private = _folder(body.get("private_dir") or default(), "Private folder")
    # Shared master folders: a group's synced folder of calibrated masters
    # (`metadata.shared_masters`, `stacks.publish_shared`).
    shared = [_folder(d, "Shared master folder") for d in body.get("shared_dirs") or []]
    # Every folder stands apart from every other. Each is treated in its own
    # way: raw folders are scanned and never written, scratch is emptied,
    # the output folder may be shared whole, the private folder never is, a
    # shared folder is synced with other people. One inside another would
    # get both treatments.
    named = [*(("raw data folder", d) for d in inputs), ("scratch folder", scratch),
             ("output folder", output), ("private folder", private),
             *(("shared master folder", d) for d in shared)]
    for (what_a, a), (what_b, b) in combinations(named, 2):
        if a == b:
            abort(400, description=f"{a} is given twice, as a {what_a} and as a {what_b}. Each folder has one use")
        if a.is_relative_to(b) or b.is_relative_to(a):
            inner, outer = ((what_a, a), (what_b, b)) if a.is_relative_to(b) else ((what_b, b), (what_a, a))
            abort(400, description=f"The {inner[0]} {inner[1]} is inside the {outer[0]} {outer[1]}. "
                                   "No folder may be inside another")

    changed = (inputs != list(context.input_dirs or []) or scratch != context.scratch_dir
               or output != context.output_dir or shared != list(context.shared_dirs or [])
               or private != Path(_current()["private_dir"]))
    context.input_dirs = inputs
    context.scratch_dir = scratch
    context.output_dir = output
    context.private_dir = private
    context.shared_dirs = shared
    if changed:
        state.drain_and_restart()
    return jsonify(_current())


@storage_bp.route("/api/storage/choose_folder", methods=["POST"])
def choose_folder():
    """The machine's own folder picker, opened where AstroFlow runs. A
    browser can't hand a page a folder's path, so the server asks.
    `{"file": true}` picks a file instead. Returns {"path": null} when the
    user cancels."""
    body = request.get_json(silent=True) or {}
    prompt = str(body.get("prompt") or "Choose a folder")
    return jsonify({"path": _pick("file" if body.get("file") else "folder", prompt)})


def _pick(kind: str, prompt: str) -> str | None:
    """AppleScript's `choose folder` on the Mac, Windows Forms' dialogs
    through PowerShell on Windows (the dialogs need an STA thread); None
    when the user cancels (osascript -128, or our own exit 1)."""
    if sys.platform == "win32":
        dialog, title, chosen = (("OpenFileDialog", "Title", "FileName") if kind == "file"
                                 else ("FolderBrowserDialog", "Description", "SelectedPath"))
        script = (f"Add-Type -AssemblyName System.Windows.Forms; "
                  f"$d = New-Object System.Windows.Forms.{dialog}; $d.{title} = '{prompt.replace("'", "''")}'; "
                  f"if ($d.ShowDialog() -eq 'OK') {{ [Console]::Out.Write($d.{chosen}) }} else {{ exit 1 }}")
        command = ["powershell", "-NoProfile", "-STA", "-Command", script]
    else:
        command = ["/usr/bin/osascript", "-e",
                   f'POSIX path of (choose {kind} with prompt {_applescript_str(prompt)})']
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    path = result.stdout.strip()
    return path if sys.platform == "win32" else (path.rstrip("/") or "/")


def _applescript_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
