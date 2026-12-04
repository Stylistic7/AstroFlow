"""`update_xisf_header` patches a keyword's value in place when it fits, and
only then: the data blocks keep their bytes and their offsets, so a clone of
the file goes on sharing them."""
import struct
import tempfile
from pathlib import Path

import numpy as np

from file_io.links import clone_or_copy
from file_io.xisf_file_io import read_xisf_header, update_xisf_header, write_xisf_image


def _master() -> Path:
    path = Path(tempfile.mkdtemp()) / "master.xisf"
    write_xisf_image(path, np.arange(12 * 19, dtype=np.float32).reshape(12, 19, 1),
                     {"IMAGETYP": "Master light", "CALLHASH": "0123456789abcdef", "PIPEHASH": "fedcba9876543210",
                      "OBJECT": "LBN 522"})
    return path


def _split(path: Path) -> tuple[int, bytes, bytes]:
    data = path.read_bytes()
    length = struct.unpack("<I", data[8:12])[0]
    return length, data[16:16 + length], data[16 + length:]


def test_a_value_of_the_same_length_is_patched_in_place():
    path = _master()
    length, _, blocks = _split(path)
    update_xisf_header(path, {"CALLHASH": "ffffffffffffffff", "PIPEHASH": "00000000000000ab"})
    after_length, header, after_blocks = _split(path)
    assert (after_length, after_blocks) == (length, blocks)
    assert b"</xisf>" in header and len(header) == length
    assert read_xisf_header(path)["CALLHASH"] == "ffffffffffffffff"
    assert read_xisf_header(path)["PIPEHASH"] == "00000000000000ab"
    assert read_xisf_header(path)["OBJECT"] == "LBN 522"


def test_a_shorter_value_pads_the_header_to_its_old_length():
    path = _master()
    length, _, blocks = _split(path)
    update_xisf_header(path, {"OBJECT": "LBN 5"})
    after_length, header, after_blocks = _split(path)
    assert (after_length, after_blocks) == (length, blocks)
    assert read_xisf_header(path)["OBJECT"] == "LBN 5"


def test_a_new_or_longer_keyword_rewrites_the_file():
    path = _master()
    update_xisf_header(path, {"STBLHASH": "7098021b417fef5c"})          # new keyword: no room
    header = read_xisf_header(path)
    assert header["STBLHASH"] == "7098021b417fef5c" and header["CALLHASH"] == "0123456789abcdef"
    update_xisf_header(path, {"OBJECT": "a value longer than any slack the header has " * 4})
    assert read_xisf_header(path)["OBJECT"].startswith("a value longer than any slack")


def test_a_stamped_clone_leaves_its_source_untouched():
    src = _master()
    before = src.read_bytes()
    clone = src.with_name("channel.xisf")
    clone_or_copy(src, clone)
    update_xisf_header(clone, {"CALLHASH": "ffffffffffffffff"})
    assert src.read_bytes() == before
    assert _split(clone)[2] == _split(src)[2]                           # the data blocks are the same bytes
    assert read_xisf_header(clone)["CALLHASH"] == "ffffffffffffffff"
