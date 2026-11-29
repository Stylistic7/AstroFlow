"""The files behind the Pipelines and Finishes pages: a listed file's source,
read-only, to copy into a forum post; pasted code imported into the user's
folder; and the allowances that let a file reaching beyond AstroFlow load
(`extension_safety`). Editing happens in the user's own editor, never here.
"""
from __future__ import annotations

import ast
import datetime
import re
from pathlib import Path

from flask import Blueprint, abort, jsonify, request

import extension_safety

extensions_bp = Blueprint("extensions", __name__)

KINDS = {"pipelines": "pipeline", "finishes": "finish"}


def _user_dir(kind: str) -> Path:
    return Path.home() / "AstroFlow" / kind


def _readable(kind: str, location: str) -> Path | None:
    """The file a listing's `location` names, if it is one of ours to show: a
    built-in under core/, or a file in the user's folder for `kind`."""
    if kind not in KINDS or not location:
        return None
    head, _, tail = location.rpartition(":")
    path = Path(head if head and tail.isdigit() else location).resolve()
    inside = path.is_relative_to(extension_safety._CORE) or path.is_relative_to(_user_dir(kind).resolve())
    return path if inside and path.is_file() and path.suffix == ".py" else None


@extensions_bp.route("/api/registry/<kind>/source")
def source(kind):
    """A listed file's text, with what it reaches for and whether it may load."""
    path = _readable(kind, request.args.get("location", ""))
    if path is None:
        abort(404)
    builtin = path.is_relative_to(extension_safety._CORE)
    return jsonify({"path": str(path), "builtin": builtin,
                    "source": path.read_text(encoding="utf-8", errors="replace"),
                    **extension_safety.file_status(path, builtin)})


@extensions_bp.route("/api/registry/allow_unsafe", methods=["GET", "POST"])
def allow_unsafe():
    """The global switch: load every installed file without asking."""
    if request.method == "POST":
        extension_safety.set_allow_all(bool((request.get_json(silent=True) or {}).get("allow_unsafe")))
    return jsonify({"allow_unsafe": extension_safety.allow_all()})


@extensions_bp.route("/api/registry/<kind>/allow", methods=["POST"])
def allow_file(kind):
    """Allow (or stop allowing) a file by its content hash."""
    body = request.get_json(silent=True) or {}
    content_hash = str(body.get("hash") or "")
    if kind not in KINDS or not content_hash:
        abort(400, "a file's hash is required")
    extension_safety.set_allowed(content_hash, bool(body.get("allowed")))
    return jsonify({"hash": content_hash, "allowed": extension_safety.is_allowed(content_hash)})


def suggested_filename(code: str, kind: str) -> str:
    """A file name from the name the code registers: `PIPELINE = "…"`, the
    first argument or `name=` of a `pipeline`, `register` or `finish` call."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return f"imported_{KINDS[kind]}.py"
    name = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PIPELINE" for t in node.targets) \
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            name = node.value.value
            break
        if isinstance(node, ast.Call):
            f = node.func
            called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if called in ("pipeline", "register", "finish"):
                arg = next((k.value for k in node.keywords if k.arg == "name"),
                           node.args[0] if node.args else None)
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    name = arg.value
                    break
    slug = re.sub(r"[^a-z0-9]+", "_", (name or f"imported {KINDS[kind]}").lower()).strip("_")
    return f"{slug or 'imported'}.py"


@extensions_bp.route("/api/registry/<kind>/import", methods=["POST"])
def import_file(kind):
    """Save pasted code as a file in the user's folder for `kind`. With
    `dry_run`, only say what it is: what it reaches for, the file name it
    would get, and whether that file exists. The file loads at the next
    start, like every installed file."""
    body = request.get_json(silent=True) or {}
    code = body.get("code")
    if kind not in KINDS or not isinstance(code, str) or not code.strip():
        abort(400, "code is required")
    verdict = extension_safety.classify(code)
    if verdict.error is not None:
        return jsonify({"error": f"This is not Python that parses ({verdict.error})."}), 400
    filename = re.sub(r"[^A-Za-z0-9_.-]", "_", str(body.get("filename") or "")) or suggested_filename(code, kind)
    if not filename.endswith(".py"):
        filename += ".py"
    path = _user_dir(kind) / filename
    status = {"filename": filename, "path": str(path), "exists": path.exists(),
              "reaches": list(verdict.reaches), "hash": verdict.hash,
              "allowed": verdict.keeps_to_astroflow or extension_safety.allow_all()
              or extension_safety.is_allowed(verdict.hash)}
    if body.get("dry_run"):
        return jsonify(status)
    if path.exists() and not body.get("overwrite"):
        return jsonify({**status, "error": f"{filename} already exists in {path.parent}; choose another name "
                                           f"or allow overwriting."}), 409
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    path.write_text(f"# Imported into AstroFlow on {stamp} from pasted code. It loads at the next start.\n" + code,
                    encoding="utf-8")
    return jsonify({**status, "exists": True, "loads": "at the next start"})
