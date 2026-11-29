"""The node behind Siril functions called on a master in a pipeline file:
one Siril session running every deferred command on the master.

    master = siril.subsky(master, "-rbf")
    master = siril.rmgreen(master)

records, when something needs the result, `siril_session(config, master,
lines)` with the command lines the author's calls made (`siril` module,
`dependency_graph.deferred`). The node owns the session: the version guard,
the FITS extension, the CPU and memory budget, loading the master (converted
to FITS when it is XISF) and saving the result; a failing line comes back
as Siril's own "Error in line N". The lines are part of the product's
identity and of its pipeline stamp.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from decisions.settings import ProcessingConfig
from decorators import node
from file_io.types import FitsFilePath, Produced
from metadata.classes import ImageMetadata
from stacks.stacking.siril import SIRIL_CPUS, SIRIL_THREADS, _as_fits, _run_siril, _scratch_parent, siril_cli

#: Commands the session issues itself; not for a recipe to call.
SESSION_COMMANDS = frozenset({"requires", "setext", "setcpu", "setmem", "set", "cd", "load", "load_seq", "save",
                              "savebmp", "savejpg", "savejxl", "savepng", "savepnm", "savetif", "savetif32", "savetif8",
                              "close", "exit", "clear", "help"})
_NOT_COMMANDS = frozenset({"log", "running", "closing", "welcome", "supported", "setting", "parallel", "color", "jpeg",
                           "questionable", "warning", "error"})


@lru_cache(maxsize=1)
def commands() -> frozenset[str]:
    """The command names the installed Siril answers `help` with."""
    with tempfile.TemporaryDirectory(prefix="siril_help_") as tmp:
        script = Path(tmp) / "help.ssf"
        script.write_text("requires 1.0.0\nhelp\n")
        r = subprocess.run([siril_cli(), "-s", str(script)], capture_output=True, text=True, timeout=120, cwd=tmp)
    names = set()
    for line in (r.stdout + r.stderr).splitlines():
        line = line.removeprefix("log: ").strip()
        word = line.split(" ", 1)[0]
        if word and word[0].islower() and word.replace("_", "").isalnum() and "..." not in line.split(" ", 2)[1:2]:
            names.add(word)
    return frozenset(names - _NOT_COMMANDS)


def script(tmp: Path, source: Path, lines: tuple[str, ...], mem_gb: float) -> str:
    """The session: the guard and settings, the master, the lines, the save."""
    assert " " not in str(tmp), tmp
    return "\n".join([
        "requires 1.4.0", "setext fit", f"setcpu {SIRIL_THREADS}", "set core.mem_mode=1",
        f"set core.mem_amount={mem_gb:.1f}", f"cd {tmp}", f"load {source.name}", *lines, "save out", "close",
    ]) + "\n"


def _memory_budget_gb() -> float:
    import psutil
    try:
        import ray
        reserved = ray.get_runtime_context().get_assigned_resources().get("memory")
    except Exception:
        reserved = None
    free = psutil.virtual_memory().available
    return max(1.0, ((reserved or free / 4) - psutil.Process().memory_info().rss) / 1024 ** 3)


@node(display="Siril", num_cpus=SIRIL_CPUS, resources={"Siril": 0.001}, auto_memory=True)
def siril_session(config: ProcessingConfig, master: ImageMetadata, lines: tuple, *, out: FitsFilePath) -> Produced:
    """`master` through `lines` in one Siril session, saved as 32-bit FITS."""
    source = Path(master.filename)
    tmp = Path(tempfile.mkdtemp(prefix="siril_session_", dir=_scratch_parent(Path(out), 4 * source.stat().st_size)))
    try:
        _run_siril(tmp, "session.ssf", script(tmp, _as_fits(source, tmp / "in.fit"), tuple(lines), _memory_budget_gb()))
        result = tmp / "out.fit"
        if not result.exists():
            raise RuntimeError(f"Siril ran every line but wrote no {result.name}")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(result, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return Produced(out)
