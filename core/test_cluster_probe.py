"""A node describing itself and checking the head's folders (`cluster_probe`).
Real folders under tmp_path; no Ray."""
import os
import stat
import sys

import pytest

import cluster_probe as cp


def test_a_node_describes_itself_with_a_summary_people_can_read(monkeypatch):
    monkeypatch.setattr(cp, "_description", None)
    monkeypatch.setattr(cp, "_mac_hardware", lambda: ("Mac Studio", "Apple M2 Ultra", 64.0))
    monkeypatch.setattr(cp, "_windows_hardware", lambda: ("Mac Studio", "Apple M2 Ultra", 64.0))
    monkeypatch.setattr(cp, "_linux_hardware", lambda: ("Mac Studio", "Apple M2 Ultra", 64.0))
    monkeypatch.setattr(cp.os, "cpu_count", lambda: 24)
    d = cp.describe_this_node()
    assert d["host"] and d["model"] == "Mac Studio" and d["cores"] == 24
    assert d["summary"] == "Mac Studio · Apple M2 Ultra · 24 cores · 64 GB"
    monkeypatch.setattr(cp, "_description", None)


def test_a_node_whose_hardware_report_fails_still_describes_itself(monkeypatch):
    def boom():
        raise RuntimeError("no system_profiler here")
    monkeypatch.setattr(cp, "_description", None)
    for name in ("_mac_hardware", "_windows_hardware", "_linux_hardware"):
        monkeypatch.setattr(cp, name, boom)
    d = cp.describe_this_node()
    assert d["host"] and d["cores"] > 0 and "cores" in d["summary"]
    monkeypatch.setattr(cp, "_description", None)


def test_folders_here_reports_each_folder_as_this_machine_sees_it(tmp_path):
    raw = tmp_path / "Raw"; raw.mkdir(); (raw / "a.fit").touch()
    out = tmp_path / "Out"; out.mkdir()
    empty = tmp_path / "Empty"; empty.mkdir()
    seen = cp.folders_here({"input_dirs": [str(raw), str(empty), str(tmp_path / "gone")],
                            "output_dir": str(out), "shared_dirs": [str(empty)]})
    fine, empty_raw, missing = seen["input_dirs"]
    assert fine["ok"] and fine["problem"] == "" and fine["free_gb"] > 0
    assert not empty_raw["ok"] and "not mounted" in empty_raw["problem"]
    assert not missing["ok"] and "Not found" in missing["problem"]
    assert seen["output_dir"]["ok"]                      # writable, and allowed to be empty
    assert seen["shared_dirs"][0]["ok"]                  # a shared folder may be empty too
    assert cp.folder_problems(seen) == [
        f"{empty}: Empty: if a disk or share should be here, it is not mounted",
        f"{tmp_path / 'gone'}: Not found at this path on this machine",
    ]


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="permission bits")
def test_an_output_folder_this_machine_cannot_write_is_a_problem(tmp_path):
    out = tmp_path / "Out"; out.mkdir()
    out.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        check = cp.check_folder(str(out), write=True, must_hold_files=False)
    finally:
        out.chmod(stat.S_IRWXU)
    assert not check["ok"] and "Cannot be written" in check["problem"]


def test_no_output_folder_chosen_yet_is_simply_absent(tmp_path):
    seen = cp.folders_here({"input_dirs": [], "scratch_dir": None, "output_dir": None, "shared_dirs": []})
    assert seen == {"input_dirs": [], "scratch_dir": None, "output_dir": None, "private_dir": None, "shared_dirs": []}
    assert cp.folder_problems(seen) == []


def test_a_private_folder_of_its_own_is_not_the_heads(tmp_path):
    from file_io.private import mark
    folders = {"input_dirs": [], "shared_dirs": [], "private_dir": str(tmp_path), "private_mark": "the head's"}
    seen = cp.folders_here(folders)
    assert not seen["private_dir"]["ok"] and "different folder" in seen["private_dir"]["problem"]
    assert len(cp.folder_problems(seen)) == 1
    seen = cp.folders_here({**folders, "private_mark": mark(tmp_path, make=True)})
    assert seen["private_dir"]["ok"] and cp.folder_problems(seen) == []


def test_a_folder_that_never_answers_is_reported_not_waited_for(monkeypatch, tmp_path):
    monkeypatch.setattr(cp, "_LISTDIR_TIMEOUT_S", 0.2)
    import threading
    monkeypatch.setattr(cp.os, "listdir", lambda p: threading.Event().wait())   # hangs forever
    check = cp.check_folder(str(tmp_path))
    assert not check["ok"] and "not responding" in check["problem"]
