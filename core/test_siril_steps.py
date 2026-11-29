"""Siril commands as a pipeline step: the session script, and the refusal of
steps the installed Siril would not run."""
from pathlib import Path

import pytest

import siril_steps as ss

KNOWN = frozenset({"subsky", "rmgreen", "autostretch", "unsharp", "pm", "stat"})


def test_the_script_wraps_the_steps_in_one_session(tmp_path):
    text = ss.script(tmp_path, tmp_path / "in.fit", ("subsky -rbf", "rmgreen"), 12.34)
    lines = text.splitlines()
    assert lines[0] == "requires 1.4.0" and "setext fit" in lines and f"cd {tmp_path}" in lines
    assert "set core.mem_amount=12.3" in lines
    assert lines[-4:] == ["subsky -rbf", "rmgreen", "save out", "close"]
    assert "load in.fit" in lines


def test_unknown_commands_and_session_commands_are_refused_by_name():
    ss.check_steps(("subsky -rbf", "rmgreen"), KNOWN)
    with pytest.raises(ValueError, match="'rmgren': not a command of the installed Siril \\(close: rmgreen\\)"):
        ss.check_steps(("rmgren",), KNOWN)
    with pytest.raises(ValueError, match="'load': the node loads, saves and sets up the session itself"):
        ss.check_steps(("load other.fit",), KNOWN)
    with pytest.raises(ValueError, match="an empty step"):
        ss.check_steps(("",), KNOWN)


def test_the_installed_sirils_commands_are_read_from_help():
    """Needs siril-cli; the command list is what `help` prints."""
    try:
        names = ss.commands()
    except Exception as e:
        pytest.skip(f"no Siril here: {e}")
    assert {"subsky", "rmgreen", "stack", "register", "platesolve", "pm", "seqapplyreg"} <= names
    assert "log" not in names and "running" not in names
