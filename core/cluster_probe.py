"""Asking every node in the cluster about itself: who it is, and what it sees.

The Third-Party Tools page tries every program on every node; the Folders page
asks every node whether it reads the raw folders and writes the output folder
at the same paths the head uses. Both go through `on_every_node`: one probe
function, run once per live Ray node under a hard affinity, the head first, one
result per node. A node that does not answer in time is a result too, carrying
the error, so a page can show the machine that went quiet. Every result starts
with `describe_this_node`, what a node knows about itself: its name, model,
chip, cores and memory. Ray advertises only an address and resource counts.

The folder check is also the worker's join fence (`state.worker_sync`): a
worker that cannot see the head's folders at the same paths refuses to join,
because a blind worker looks healthy to the scheduler and fails every
file-touching task it is handed.
"""
import json
import os
import platform
import shutil
import socket
import subprocess
import tempfile
import threading
from pathlib import Path

_PROBE_TIMEOUT_S = 150
_LISTDIR_TIMEOUT_S = 5.0
_description: dict | None = None


def describe_this_node() -> dict:
    """{"host", "model", "chip", "cores", "memory_gb", "os", "summary"} for
    the machine this runs on, computed once per process. Every field but
    `host` and `cores` may be "" when the platform does not say."""
    global _description
    if _description is None:
        host = socket.gethostname().removesuffix(".local")
        cores = os.cpu_count() or 0
        model = chip = ""
        memory_gb = 0.0
        try:
            if platform.system() == "Darwin":
                model, chip, memory_gb = _mac_hardware()
            elif platform.system() == "Windows":
                model, chip, memory_gb = _windows_hardware()
            else:
                model, chip, memory_gb = _linux_hardware()
        except Exception:
            pass
        if not memory_gb:
            try:
                import psutil
                memory_gb = round(psutil.virtual_memory().total / 2**30)
            except Exception:
                pass
        parts = [p for p in (model, chip) if p]
        parts.append(f"{cores} cores" if cores else "")
        if memory_gb:
            parts.append(f"{memory_gb:g} GB")
        _description = {"host": host, "model": model, "chip": chip, "cores": cores, "memory_gb": memory_gb,
                        "os": f"{platform.system()} {platform.release()}".strip(),
                        "summary": " · ".join(p for p in parts if p)}
    return dict(_description)


def _mac_hardware() -> tuple[str, str, float]:
    out = subprocess.run(["system_profiler", "SPHardwareDataType", "-json"],
                         capture_output=True, text=True, timeout=30).stdout
    hw = json.loads(out)["SPHardwareDataType"][0]
    memory = hw.get("physical_memory", "")  # "64 GB"
    gb = float(memory.split()[0]) if memory.split() and memory.split()[0].replace(".", "", 1).isdigit() else 0.0
    return hw.get("machine_name", ""), hw.get("chip_type") or hw.get("cpu_type", ""), gb


def _windows_hardware() -> tuple[str, str, float]:
    script = ("$c = Get-CimInstance Win32_ComputerSystem; $p = Get-CimInstance Win32_Processor | Select-Object -First 1; "
              "@{model = ($c.Manufacturer + ' ' + $c.Model).Trim(); chip = $p.Name.Trim(); "
              "memory = $c.TotalPhysicalMemory} | ConvertTo-Json -Compress")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                         capture_output=True, text=True, timeout=60).stdout
    hw = json.loads(out)
    return hw.get("model", ""), hw.get("chip", ""), round(int(hw.get("memory") or 0) / 2**30)


def _linux_hardware() -> tuple[str, str, float]:
    model = Path("/sys/class/dmi/id/product_name").read_text().strip() if Path("/sys/class/dmi/id/product_name").exists() else ""
    chip = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            chip = line.split(":", 1)[1].strip()
            break
    return model, chip, round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)


def _listing_within(path: Path, seconds: float) -> list[str] | None | OSError:
    """The folder's entries, None when the listing does not come back within
    `seconds` (a dead network mount often hangs rather than erroring), or the
    OSError the listing raised."""
    result: list = []

    def _probe():
        try:
            result.append(os.listdir(path))
        except OSError as e:
            result.append(e)

    t = threading.Thread(target=_probe, daemon=True)
    t.start()
    t.join(seconds)
    return result[0] if result else None


def _free_gb(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(path).free / 1e9, 1)
    except OSError:
        return None


def check_folder(path: str, *, write: bool = False, must_hold_files: bool = True) -> dict:
    """One folder as this node sees it: {"path", "ok", "problem", "free_gb"}.
    `problem` is one sentence for the page, "" when the folder is usable.

    An unmounted mount point is a bare, empty directory, which is how a blind
    worker once slipped past a check that only tested existence (2026-08-22):
    a raw folder that reads as empty is a problem unless `must_hold_files`
    is off."""
    p = Path(path)
    if not p.is_dir():
        return {"path": path, "ok": False, "problem": "Not found at this path on this machine", "free_gb": None}
    listing = _listing_within(p, _LISTDIR_TIMEOUT_S)
    if listing is None:
        return {"path": path, "ok": False, "problem": "Does not answer: the disk or share behind it is not responding",
                "free_gb": None}
    if isinstance(listing, OSError):
        return {"path": path, "ok": False, "free_gb": _free_gb(p),
                "problem": f"Cannot be read from AstroFlow's process ({listing.strerror or listing}); "
                           "grant it access to the disk, or start it from Terminal"}
    free = _free_gb(p)
    if must_hold_files and not listing:
        return {"path": path, "ok": False, "free_gb": free,
                "problem": "Empty: if a disk or share should be here, it is not mounted"}
    if write:
        try:
            with tempfile.NamedTemporaryFile(dir=p, prefix=".astroflow-write-check-"):
                pass
        except OSError as e:
            return {"path": path, "ok": False, "free_gb": free,
                    "problem": f"Cannot be written to ({e.strerror or e})"}
    return {"path": path, "ok": True, "problem": "", "free_gb": free}


def _private_here(folders: dict) -> dict | None:
    """The private folder as this node sees it. Its default is inside the
    user's own Pictures folder, which every machine has: a worker that
    finds a folder there has found its own, not the head's, unless the
    head's mark is in it (`file_io.private.mark`)."""
    from file_io.private import mark
    private = folders.get("private_dir")
    if not private:
        return None
    seen = check_folder(private, write=True, must_hold_files=False)
    if seen["ok"] and mark(private) != folders.get("private_mark"):
        return {**seen, "ok": False,
                "problem": "A different folder from the head's, at the same path. Choose a private folder "
                           "on a disk every machine of the cluster reaches at this path"}
    return seen


def folders_here(folders: dict) -> dict:
    """The head's chosen folders as this node sees them: `folders` is the
    Folders page's `{"input_dirs", "scratch_dir", "output_dir", "private_dir", "shared_dirs"}`; the result
    has the same keys with a `check_folder` result per folder."""
    scratch, output = folders.get("scratch_dir"), folders.get("output_dir")
    return {
        "private_dir": _private_here(folders),
        "input_dirs": [check_folder(d) for d in folders.get("input_dirs") or []],
        "scratch_dir": check_folder(scratch, write=True, must_hold_files=False) if scratch else None,
        "output_dir": check_folder(output, write=True, must_hold_files=False) if output else None,
        "shared_dirs": [check_folder(d, must_hold_files=False) for d in folders.get("shared_dirs") or []],
    }


def folder_problems(seen: dict) -> list[str]:
    """One sentence per folder that is not usable in a `folders_here` result."""
    checks = [*seen["input_dirs"], *(c for c in (seen["scratch_dir"], seen["output_dir"], seen.get("private_dir")) if c),
              *seen["shared_dirs"]]
    return [f"{c['path']}: {c['problem']}" for c in checks if not c["ok"]]


def _with_description(fn, *args) -> dict:
    return {"node": describe_this_node(), **fn(*args)}


def on_every_node(fn, *args, timeout_s: float = _PROBE_TIMEOUT_S) -> list[dict]:
    """`fn(*args)` on every live node, the head first; one dict per node:
    {"ip", "head", "node": describe_this_node(), **fn(*args)}, or
    {"ip", "head", "error"} for a node that raised or did not answer."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from ray_infra.ray_init import connect_to_ray_cluster
    connect_to_ray_cluster()  # a web worker connects on first use
    remote = ray.remote(num_cpus=0)(_with_description)
    head = ray.get_runtime_context().get_node_id()
    nodes = sorted((n for n in ray.nodes() if n.get("Alive")), key=lambda n: n["NodeID"] != head)
    refs = [remote.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False)).remote(fn, *args)
            for n in nodes]
    out = []
    for n, ref in zip(nodes, refs):
        base = {"ip": n["NodeManagerAddress"], "head": n["NodeID"] == head}
        try:
            out.append({**base, **ray.get(ref, timeout=timeout_s)})
        except Exception as e:
            out.append({**base, "node": {"host": n.get("NodeManagerHostname", "").removesuffix(".local"), "summary": ""},
                        "error": f"{type(e).__name__}: {e}"})
    return out
