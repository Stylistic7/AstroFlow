"""What a user's pipeline or finish file reaches for beyond AstroFlow, and
whether it may load.

A file in `~/AstroFlow/pipelines/` or `~/AstroFlow/finishes/` is Python that
runs as the user. Most such files compose AstroFlow's framework and nothing
else. One that runs other programs, reads or writes files on its own, uses
the network, loads code dynamically or imports a package AstroFlow does not
ship is doing something a pipeline never needs by itself, and may be a pasted
forum post. `classify` names what a file reaches for, from its source alone,
and the registries load such a file only when the user has allowed it: that
file by its content (an edit revokes the allowance), or every file at once
(the global switch, for people who run their own software and know it).

A tripwire, not a sandbox: it reads the file's own code, and AstroFlow's own
framework can do every one of these things on a file's behalf. Built-in files
are trusted and never gated; they are classified only so the viewer can show
what they use.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

_CORE = Path(__file__).resolve().parent
NS = "extensions"

#: AstroFlow's own packages and modules: the framework a file is expected to
#: use. A package here may have no __init__.py (decisions, for one).
ASTROFLOW_MODULES = frozenset(
    {p.stem for p in _CORE.iterdir()
     if (p.is_dir() and any(p.glob("*.py"))) or (p.suffix == ".py" and not p.name.startswith("test_"))})

#: Packages a pipeline or finish may compute with, and the harmless standard library.
TRUSTED_MODULES = frozenset({
    "numpy", "scipy", "astropy", "skimage", "cv2", "pyvips", "PIL", "ray", "frozendict", "beartype", "structlog",
    "pandas",
    "math", "cmath", "dataclasses", "typing", "functools", "itertools", "collections", "re", "json", "datetime",
    "enum", "statistics", "fractions", "decimal", "operator", "string", "textwrap", "copy", "abc", "numbers",
    "random", "time", "warnings", "contextlib", "inspect", "logging", "uuid", "hashlib", "base64", "struct",
    "array", "bisect", "heapq", "zoneinfo", "calendar", "unicodedata", "difflib", "pprint", "types", "weakref",
    "pathlib", "__future__",      # naming a path is harmless; reading or writing one is caught at the call
})

#: Modules whose import means a capability, and the sentence that names it.
CAPABILITIES = {
    "runs other programs": {"subprocess", "pty", "multiprocessing", "concurrent", "asyncio", "signal"},
    "reaches into the operating system or the interpreter": {"os", "sys", "platform", "resource", "atexit", "gc",
                                                             "builtins"},
    "reads or writes files on its own": {"shutil", "tempfile", "glob", "fnmatch", "io", "fileinput", "zipfile",
                                         "tarfile", "gzip", "bz2", "lzma", "sqlite3", "dbm", "shelve", "csv",
                                         "configparser", "tomllib", "mmap", "fcntl"},
    "uses the network": {"socket", "http", "urllib", "requests", "ftplib", "smtplib", "ssl", "httpx", "aiohttp",
                         "websocket", "websockets", "paramiko", "xmlrpc", "imaplib", "poplib", "telnetlib", "email",
                         "ipaddress", "selectors"},
    "loads code dynamically": {"importlib", "ctypes", "pickle", "marshal", "runpy", "code", "codeop", "shlex",
                               "pkgutil", "zipimport", "cffi"},
}
_CALLS = {"open": "reads or writes files on its own", "exec": "loads code dynamically",
          "eval": "loads code dynamically", "compile": "loads code dynamically",
          "__import__": "loads code dynamically", "breakpoint": "reaches into the operating system or the interpreter"}
_METHODS = {"write_text", "write_bytes", "read_text", "read_bytes", "unlink", "rmdir", "rmtree", "mkdir", "touch",
            "open", "remove", "removedirs", "rename", "renames", "system", "popen", "spawn", "run", "call",
            "check_output", "check_call", "urlopen", "connect", "listen", "download", "fetch"}


@dataclass(frozen=True)
class Verdict:
    """What a file reaches for: sentences, each naming the capability and the
    modules or calls behind it; none when the file keeps to AstroFlow."""
    reaches: tuple[str, ...]
    hash: str                     # the structural hash of the source; "" when it does not parse
    error: str | None = None      # why it does not parse

    @property
    def keeps_to_astroflow(self) -> bool:
        return not self.reaches and self.error is None


def classify(source: str) -> Verdict:
    """Read `source` without running it and say what it reaches for."""
    from hashing.structural_hash import structural_text_hash
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return Verdict((), "", f"line {e.lineno}: {e.msg}")
    found: dict[str, set[str]] = {}

    def note(capability: str, what: str) -> None:
        found.setdefault(capability, set()).add(what)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                note("imports a neighbouring file, which is not checked", "." * node.level + (node.module or ""))
                continue
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for dotted in names:
                top = dotted.split(".")[0]
                if top in ASTROFLOW_MODULES or top in TRUSTED_MODULES:
                    continue
                capability = next((c for c, mods in CAPABILITIES.items() if top in mods), None)
                note(capability or "imports a package AstroFlow does not ship", top)
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in _CALLS:
                note(_CALLS[f.id], f"{f.id}()")
            elif isinstance(f, ast.Attribute) and f.attr in _METHODS:
                owner = f.value.id if isinstance(f.value, ast.Name) else "…"
                capability = ("runs other programs" if f.attr in ("system", "popen", "spawn", "run", "call",
                                                                 "check_output", "check_call")
                              else "uses the network" if f.attr in ("urlopen", "connect", "listen", "download", "fetch")
                              else "reads or writes files on its own")
                note(capability, f"{owner}.{f.attr}()")
    reaches = tuple(f"{capability} ({', '.join(sorted(whats))})" for capability, whats in sorted(found.items()))
    return Verdict(reaches, structural_text_hash(source))


# ── the allowances, in the durable store ─────────────────────────────────

def _store():
    from context.cache import get_durable_cache
    return get_durable_cache()


def allow_all() -> bool:
    """The global switch: load every installed file without asking."""
    return bool(_store().get((NS, "allow_unsafe")))


def set_allow_all(flag: bool) -> None:
    _store().set((NS, "allow_unsafe"), bool(flag))


def is_allowed(content_hash: str) -> bool:
    """Whether the user allowed a file with exactly this content."""
    return bool(content_hash) and bool(_store().get((NS, "allowed", content_hash)))


def set_allowed(content_hash: str, flag: bool) -> None:
    key = (NS, "allowed", content_hash)
    if flag:
        _store().set(key, True)
    else:
        _store().delete(key)


def may_load(path: Path) -> tuple[Verdict, bool]:
    """A user file's verdict, and whether the registry may import it now."""
    verdict = classify(Path(path).read_text(encoding="utf-8", errors="replace"))
    if verdict.error is not None:
        return verdict, False
    return verdict, verdict.keeps_to_astroflow or allow_all() or is_allowed(verdict.hash)


def file_status(path: Path, builtin: bool) -> dict:
    """The listing's view of one file: what it reaches for, and whether it is
    allowed to load (a built-in always is)."""
    verdict = classify(Path(path).read_text(encoding="utf-8", errors="replace"))
    return {
        "reaches": list(verdict.reaches),
        "hash": verdict.hash,
        "parse_error": verdict.error,
        "allowed": builtin or verdict.keeps_to_astroflow or allow_all() or is_allowed(verdict.hash),
    }


def gated_row(path: Path, verdict: Verdict) -> dict:
    """A listing row for an installed file the registry did not load."""
    doc = None
    if verdict.error is None:
        try:
            doc = ast.get_docstring(ast.parse(Path(path).read_text(encoding="utf-8", errors="replace")))
        except SyntaxError:
            doc = None
    from extension_info import first_paragraph
    return {
        "name": Path(path).stem, "origin": "installed", "loaded": False,
        "author": None, "version": None, "description": first_paragraph(doc),
        "location": str(Path(path).resolve()),
        "reaches": list(verdict.reaches), "hash": verdict.hash, "parse_error": verdict.error, "allowed": False,
    }
