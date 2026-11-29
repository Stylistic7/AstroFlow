"""The Siril session: its script, and the installed Siril's command list."""
import pytest

import siril_session as ss


def test_the_script_wraps_the_lines_in_one_session(tmp_path):
    text = ss.script(tmp_path, tmp_path / "in.fit", ("subsky -rbf", "rmgreen"), 12.34)
    lines = text.splitlines()
    assert lines[0] == "requires 1.4.0" and "setext fit" in lines and f"cd {tmp_path}" in lines
    assert "set core.mem_amount=12.3" in lines and "load in.fit" in lines
    assert lines[-4:] == ["subsky -rbf", "rmgreen", "save out", "close"]


def test_the_installed_sirils_commands_are_read_from_help():
    try:
        names = ss.commands()
    except Exception as e:
        pytest.skip(f"no Siril here: {e}")
    assert {"subsky", "rmgreen", "stack", "register", "platesolve", "pm", "seqapplyreg"} <= names
    assert "log" not in names and "running" not in names
