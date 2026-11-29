"""Siril commands as a pipeline step: one node that loads a master, runs a
list of Siril commands on it in one session, and saves it.

    from siril_steps import siril_steps

    def post_processed_master(stack, config):
        master = raw_master(stack, config)
        return siril_steps(stack, config, master, ("subsky -rbf", "rmgreen"))

The steps are Siril's own command lines, as its documentation writes them
(`help` in Siril lists them with their arguments). The node owns the
session: the version guard, the FITS extension, the CPU and memory budget,
loading the master (converted to FITS when it is XISF) and saving the
result; it refuses a step the installed Siril does not know, naming it,
before anything runs, and a failing step comes back as Siril's own "Error
in line N" message. The steps are part of the product's identity and of its
pipeline stamp.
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
from stacks.composite_stack import BaseStack
from stacks.stacking.siril import SIRIL_CPUS, SIRIL_THREADS, _as_fits, _run_siril, _scratch_parent, siril_cli

#: Commands the node issues itself; a step may not.
SESSION_COMMANDS = frozenset({"requires", "setext", "setcpu", "setmem", "set", "cd", "load", "load_seq", "save",
                              "savebmp", "savejpg", "savejxl", "savepng", "savepnm", "savetif", "savetif32", "savetif8",
                              "close", "exit", "clear"})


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
    return frozenset(names - {"log", "running", "closing", "welcome", "supported", "setting", "parallel", "color", "jpeg",
                              "questionable", "warning", "error"})


def check_steps(steps: tuple[str, ...], known: frozenset[str] | None = None) -> None:
    """Refuse, by name, a step whose command the installed Siril does not
    have, and a session command the node issues itself."""
    known = commands() if known is None else known
    problems = []
    for step in steps:
        word = step.strip().split(" ", 1)[0]
        if not word:
            problems.append("an empty step")
        elif word in SESSION_COMMANDS:
            problems.append(f"{word!r}: the node loads, saves and sets up the session itself")
        elif word not in known:
            import difflib
            close = difflib.get_close_matches(word, known, n=2)
            problems.append(f"{word!r}: not a command of the installed Siril" + (f" (close: {', '.join(close)})" if close else ""))
    if problems:
        raise ValueError("siril_steps: " + "; ".join(problems))


def script(tmp: Path, source: Path, steps: tuple[str, ...], mem_gb: float) -> str:
    """The session: the guard and settings, the master, the steps, the save."""
    assert " " not in str(tmp), tmp
    return "\n".join([
        "requires 1.4.0", "setext fit", f"setcpu {SIRIL_THREADS}", "set core.mem_mode=1",
        f"set core.mem_amount={mem_gb:.1f}", f"cd {tmp}", f"load {source.name}", *steps, "save out", "close",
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


@node(display="Siril Steps", num_cpus=SIRIL_CPUS, resources={"Siril": 0.001}, auto_memory=True)
def siril_steps(
    stack: BaseStack, config: ProcessingConfig, master: ImageMetadata, steps: tuple[str, ...], *, out: FitsFilePath,
) -> Produced:
    """`master` through `steps`, Siril command lines, in one session; the
    result saved as 32-bit FITS."""
    check_steps(tuple(steps))
    source = Path(master.filename)
    tmp = Path(tempfile.mkdtemp(prefix="siril_steps_", dir=_scratch_parent(Path(out), 4 * source.stat().st_size)))
    try:
        _run_siril(tmp, "steps.ssf", script(tmp, _as_fits(source, tmp / "in.fit"), tuple(steps), _memory_budget_gb()))
        result = tmp / "out.fit"
        if not result.exists():
            raise RuntimeError(f"Siril ran every step but wrote no {result.name}")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(result, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return Produced(out)
