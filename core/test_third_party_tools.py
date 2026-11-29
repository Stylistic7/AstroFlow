"""Finding the programs AstroFlow runs, and their trials (`third_party_tools`)."""
import pytest

import third_party_tools as tools


@pytest.fixture
def settings(monkeypatch):
    s = {}
    monkeypatch.setattr(tools.node_settings, "read", lambda: s)
    return s


def test_a_location_set_on_the_page_wins_over_the_usual_place(settings, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda _: "/usr/local/bin/rc-astro")
    assert tools.tool_path("rc-astro") == "/usr/local/bin/rc-astro"
    settings["tool_paths"] = {"rc-astro": "/opt/rc/rc-astro"}
    assert tools.tool_path("rc-astro") == "/opt/rc/rc-astro"


def test_rc_astro_is_found_where_its_installer_puts_it_off_the_apps_path(settings, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda _: None)
    monkeypatch.setattr(tools.Path, "exists", lambda self: str(self) == "/Applications/RC-Astro/CLI/rc-astro")
    assert tools.tool_path("rc-astro") == "/Applications/RC-Astro/CLI/rc-astro"


def test_a_missing_tool_says_where_to_set_it(settings, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda _: None)
    monkeypatch.setattr(tools.Path, "exists", lambda self: False)
    with pytest.raises(tools.ToolNotFoundError, match="Third-Party Tools page"):
        tools.tool_path("rc-astro")
    result = tools.check("rc-astro")
    assert not result["ok"] and "rc-astro.com" in result["detail"]


def test_pixinsight_paths_are_inside_its_folder(settings):
    settings["tool_paths"] = {"pixinsight": "/Volumes/Apps/PixInsight"}
    assert tools.pixinsight("src", "scripts", "AdP", "ImageSolver.js") == \
        "/Volumes/Apps/PixInsight/src/scripts/AdP/ImageSolver.js"


def _rc_astro_help(rows: str, version: str = "2.6.11 (build 769, gb83d408e, 2026-11-06)") -> str:
    return f"""Astronomical image processing tools
Version {version}

Products:
  +-----+------------------+------------------------------------------+
{rows}
  +-----+------------------+------------------------------------------+
"""


def _fake_run(stdout):
    return lambda argv, **kw: tools.subprocess.CompletedProcess(argv, 0, stdout, "")


def test_rc_astro_passes_when_every_product_is_licensed(monkeypatch):
    monkeypatch.setattr(tools.subprocess, "run", _fake_run(_rc_astro_help(
        "  | bxt | BlurXTerminator  | Permanently licensed through ML5 on a |\n"
        "  | sxt | StarXTerminator  | Permanently licensed through ML11 on a |\n"
        "  | nxt | NoiseXTerminator | Permanently licensed through ML3 on a |")))
    assert tools._trial_rc_astro("rc-astro") == "rc-astro 2.6.11; BXT, SXT and NXT licensed"


_LICENSED = ("  | bxt | BlurXTerminator  | Permanently licensed through ML5 on a |\n"
             "  | sxt | StarXTerminator  | Permanently licensed through ML11 on a |\n"
             "  | nxt | NoiseXTerminator | Permanently licensed through ML3 on a |")


@pytest.mark.parametrize("version", ["2.6.7 (build 687, g866e915e, 2026-08-31)", "2.6.10 (build 740)", "1.9.99"])
def test_rc_astro_older_than_the_minimum_fails_even_when_licensed(monkeypatch, version):
    monkeypatch.setattr(tools.subprocess, "run", _fake_run(_rc_astro_help(_LICENSED, version)))
    with pytest.raises(RuntimeError, match="too old: AstroFlow needs 2.6.11"):
        tools._trial_rc_astro("rc-astro")


@pytest.mark.parametrize("version", ["2.6.12", "2.7.0 (build 800)", "3.0.0"])
def test_rc_astro_newer_than_the_minimum_passes(monkeypatch, version):
    monkeypatch.setattr(tools.subprocess, "run", _fake_run(_rc_astro_help(_LICENSED, version)))
    assert tools._trial_rc_astro("rc-astro").startswith(f"rc-astro {version.split()[0]};")


def test_rc_astro_without_a_version_fails(monkeypatch):
    monkeypatch.setattr(tools.subprocess, "run", _fake_run("Products:\n" + _LICENSED))
    with pytest.raises(RuntimeError, match="reports no version"):
        tools._trial_rc_astro("rc-astro")


def test_rc_astro_names_the_unlicensed_products(monkeypatch):
    monkeypatch.setattr(tools.subprocess, "run", _fake_run(_rc_astro_help(
        "  | bxt | BlurXTerminator  | Permanently licensed through ML5 on a |\n"
        "  | sxt | StarXTerminator  | Not licensed |\n"
        "  | nxt | NoiseXTerminator | Unlicensed |")))
    with pytest.raises(RuntimeError) as e:
        tools._trial_rc_astro("rc-astro")
    assert "sxt: Not licensed" in str(e.value) and "nxt: Unlicensed" in str(e.value)
    assert "bxt" not in str(e.value)


def test_solve_field_counts_the_apps_index_files_and_the_extra_ones(settings, monkeypatch, tmp_path):
    import refdata.fetch
    monkeypatch.setattr(tools.subprocess, "run", _fake_run("0.97\n"))
    monkeypatch.delenv("ASTROFLOW_INDEX_DIR", raising=False)
    # Not this Mac's fetched reference data: the test wants a node with none.
    monkeypatch.setattr(refdata.fetch, "data_dir", lambda: tmp_path / "refdata")
    with pytest.raises(RuntimeError, match="no index folder"):
        tools._trial_solve_field("solve-field")
    bundled, extra = tmp_path / "bundled", tmp_path / "extra"
    bundled.mkdir(), extra.mkdir()
    (bundled / "index-4119.fits").touch()
    monkeypatch.setenv("ASTROFLOW_INDEX_DIR", str(bundled))
    assert tools._trial_solve_field("solve-field") == f"0.97; 1 index files in {bundled}"
    settings["astrometry_index_dir"] = str(extra)
    with pytest.raises(RuntimeError, match=f"no index files in {extra}"):
        tools._trial_solve_field("solve-field")
    (extra / "index-5200-00.fits").touch()
    assert tools._trial_solve_field("solve-field") == \
        f"0.97; 1 index files in {bundled}, 1 index files in {extra}"


def test_pixinsight_names_the_mars_database_registered_in_it(monkeypatch, tmp_path):
    import pix.tasks.multiscale_gradient_correction as mgc
    app = tmp_path / "PixInsight" / "PixInsight.app" / "Contents"
    (app / "MacOS").mkdir(parents=True)
    (app / "MacOS" / "PixInsight").touch()
    (app / "Info.plist").write_bytes(tools.plistlib.dumps({"CFBundleShortVersionString": "1.9.4"}))
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    monkeypatch.setattr(mgc, "_PI_SETTINGS", settings_dir)
    with pytest.raises(RuntimeError, match="no MARS database registered"):
        tools._trial_pixinsight(str(tmp_path / "PixInsight"))
    mars = tmp_path / "MARS & co.xmars"
    mars.touch()
    (settings_dir / "core-001-pxi.settings").write_text(
        '<i k="MultiscaleProcessing"><v k="MARSDatabaseFilePath000" t="s">'
        f'{str(mars).replace("&", "&amp;")}</v><v k="MARSDatabaseFilePath001" t="s">/gone.xmars</v></i>')
    assert tools._trial_pixinsight(str(tmp_path / "PixInsight")) == f"PixInsight 1.9.4; MARS: {mars}"


def test_a_failing_program_reports_its_own_last_lines(monkeypatch):
    monkeypatch.setattr(tools.subprocess, "run", lambda argv, **kw: tools.subprocess.CompletedProcess(
        argv, 1, "", "line 1\nImportError: Python version mismatch"))
    with pytest.raises(RuntimeError, match="exited 1:\nline 1\nImportError: Python version mismatch"):
        tools._run(["graxpert"])

def test_graxpert_is_found_in_the_uv_tool_folder_when_not_on_path(monkeypatch):
    import os
    import stat
    import tempfile
    from pathlib import Path

    import third_party_tools

    home = Path(tempfile.mkdtemp())
    tool = home / ".local" / "bin" / "graxpert"
    tool.parent.mkdir(parents=True)
    tool.write_text("#!/bin/sh\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(os, "environ", {**os.environ, "PATH": str(home)})   # nothing on PATH
    assert third_party_tools._graxpert() == str(tool)
