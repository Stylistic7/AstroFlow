"""`link_or_copy`: a symlink where allowed, else a hard link, else a copy;
`clone_or_copy`: an APFS clone where the volume offers one, else a copy."""
import os
import tempfile
from pathlib import Path

from file_io import links
from file_io.links import clone_or_copy, link_or_copy


def _src() -> Path:
    d = Path(tempfile.mkdtemp())
    src = d / "frame.fits"
    src.write_bytes(b"pixels")
    return src


def test_a_symlink_where_the_platform_allows_one():
    src = _src()
    dst = src.with_name("linked.fits")
    link_or_copy(src, dst)
    assert dst.is_symlink() and dst.read_bytes() == b"pixels"


def test_a_hard_link_when_symlinks_are_refused(monkeypatch):
    def refused(*a, **k):
        raise OSError("A required privilege is not held by the client")
    monkeypatch.setattr(os, "symlink", refused)
    src = _src()
    dst = src.with_name("linked.fits")
    link_or_copy(src, dst)
    assert not dst.is_symlink() and dst.stat().st_ino == src.stat().st_ino


def test_a_copy_when_neither_link_is_possible(monkeypatch):
    def refused(*a, **k):
        raise OSError("different volumes")
    monkeypatch.setattr(os, "symlink", refused)
    monkeypatch.setattr(os, "link", refused)
    src = _src()
    dst = src.with_name("linked.fits")
    link_or_copy(src, dst)
    assert not dst.is_symlink() and dst.stat().st_ino != src.stat().st_ino
    assert dst.read_bytes() == b"pixels"


def test_a_clone_is_its_own_file_with_the_source_bytes():
    src = _src()
    dst = src.with_name("cloned.fits")
    clone_or_copy(src, dst)
    assert dst.read_bytes() == b"pixels" and dst.stat().st_ino != src.stat().st_ino
    dst.write_bytes(b"stamped")                        # writing the clone leaves the source alone
    assert src.read_bytes() == b"pixels"


def test_a_copy_where_the_volume_offers_no_clone(monkeypatch):
    monkeypatch.setattr(links, "_clone", lambda src, dst: False)
    src = _src()
    dst = src.with_name("cloned.fits")
    clone_or_copy(src, dst)
    assert dst.read_bytes() == b"pixels" and dst.stat().st_ino != src.stat().st_ino
