"""Finish discovery — mirror of pipelines/registry.py.

Stock finishes come from `finishes.stock` (reloaded on refresh so the
decorator side-effects re-run after a registry clear); user finishes from
`~/AstroFlow/finishes/*.py`, loaded by file location under a synthetic
package so they can't collide with real modules. One broken user file logs
a warning and never aborts the scan. Re-registration silently overrides —
a user file replaces a stock finish by reusing its name + primary input.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import structlog

log = structlog.get_logger()

# (name, primary_input) → Finish
_REGISTRY: dict = {}
_DISCOVERED = False


def register_finish(f) -> None:
    _REGISTRY[(f.name, f.inputs[0])] = f


def _discover_builtin() -> None:
    mod = "finishes.stock"
    if mod in sys.modules:
        importlib.reload(sys.modules[mod])
    else:
        importlib.import_module(mod)


_GATED: dict[str, object] = {}     # user files not loaded: path -> extension_safety.Verdict


def _discover_user() -> None:
    import extension_safety
    _GATED.clear()
    user_dir = Path.home() / "AstroFlow" / "finishes"
    if not user_dir.is_dir():
        return
    for path in sorted(user_dir.glob("*.py")):
        if path.name.startswith("_") or path.name.startswith("test_"):
            continue
        # A file that reaches beyond AstroFlow loads only once the user has
        # allowed it, in the Finishes page; see extension_safety.
        verdict, ok = extension_safety.may_load(path)
        if not ok:
            _GATED[str(path)] = verdict
            log.warning("User finish file held back until allowed", path=str(path),
                        reaches=list(verdict.reaches), error=verdict.error)
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                f"_user_finishes.{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            log.info("Loaded user finish file", path=str(path))
        except Exception as e:
            log.warning("Failed to import user finish file",
                        path=str(path), error=str(e))


def discover_finishes() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    _discover_builtin()
    _discover_user()
    _DISCOVERED = True


def refresh_finishes() -> None:
    """Re-scan everything — the author edit loop (`?refresh=1` on the
    endpoint). User files always re-exec (loaded by location); the stock
    module is explicitly reloaded."""
    global _DISCOVERED
    _REGISTRY.clear()
    _DISCOVERED = False
    discover_finishes()


def all_finishes() -> list:
    """Every registration, in registration order — the preference order
    the catalog resolves in (a user override keeps its stock position)."""
    discover_finishes()
    return list(_REGISTRY.values())


def finish_specs() -> list:
    return [f.spec() for f in all_finishes()]


def get_finish(name: str, primary: "str | None" = None):
    """Look up by name (+ primary input when disambiguating alt-primary
    copies). Returns None when absent."""
    discover_finishes()
    if primary is not None:
        return _REGISTRY.get((name, primary))
    for (n, _), f in _REGISTRY.items():
        if n == name:
            return f
    return None


def finish_listing() -> list[dict]:
    """One row per finish name for the Finishes page, in registration
    order: author, version, description, built-in or installed, the
    defining file:line, the role (channel finishes), and the primary taps
    it can read, in preference order."""
    import extension_safety
    rows: dict[str, dict] = {}
    for f in all_finishes():
        if f.name not in rows:
            location = Path(f.about["location"].rsplit(":", 1)[0])
            rows[f.name] = {"name": f.name, **f.about, "role": f.role, "reads": [], "loaded": True,
                            **extension_safety.file_status(location, f.about["origin"] == "built-in")}
        if f.inputs[0] not in rows[f.name]["reads"]:
            rows[f.name]["reads"].append(f.inputs[0])
    held = [{**extension_safety.gated_row(Path(p), v), "role": None, "reads": []} for p, v in sorted(_GATED.items())]
    return list(rows.values()) + held
