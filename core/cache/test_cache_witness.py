"""An op whose result is not a file of its own stamps the call hash it ran
under into its image's sidecar; a cache hit is valid only while that stamp is
there. A file re-made under the same call has a fresh sidecar, so the entry
for the old pixels is a miss (661 masters, 2026-12-10)."""
import inspect
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from cache.cached_decorator import (
    _witness_carrier, _witness_missing, _write_witness, make_cached_decorator,
)
from file_io.sidecar import get_section, set_section, sidecar_path_for


def _bound(fn, *args) -> inspect.BoundArguments:
    return inspect.signature(fn).bind(*args)


def _remade(path: Path) -> None:
    """A fresh sidecar, as the producer writes after re-making `path`."""
    sidecar_path_for(path).unlink()
    set_section(path, "image_metadata", {"header": {}})


def test_the_witness_belongs_to_the_result_or_else_the_first_argument(tmp_path):
    a, b = tmp_path / "a.fits", tmp_path / "b.fits"

    def op(image, donor):
        ...

    assert _witness_carrier(SimpleNamespace(filename=a), _bound(op, SimpleNamespace(filename=b), None)) == a
    assert _witness_carrier({"psf": 1.0}, _bound(op, SimpleNamespace(filename=str(b)), None)) == b
    assert _witness_carrier({"psf": 1.0}, _bound(op, None, None)) is None


def test_a_stamp_is_written_on_a_miss_and_checked_on_a_hit(tmp_path):
    master = tmp_path / "m.fits"
    master.write_bytes(b"x")

    def analyze(m):
        ...

    bound = _bound(analyze, SimpleNamespace(filename=master))
    record = {"noise": 1.0}
    assert _witness_missing("analyze", record, bound, "abc") == master      # never stamped
    _write_witness("analyze", record, bound, "abc")
    assert get_section(master, "witness:analyze") == {"call_hashes": ["abc"]}
    assert _witness_missing("analyze", record, bound, "abc") is None
    assert _witness_missing("analyze", record, bound, "def") == master      # another call's stamp
    _remade(master)
    assert _witness_missing("analyze", record, bound, "abc") == master


def test_one_file_witnesses_every_call_that_read_it(tmp_path):
    """A flat shared by many stacks carries each stack's fit: the second
    stamp must not erase the first (236 fits re-run per pass, 2026-12-13)."""
    flat = tmp_path / "flat.fits"
    flat.write_bytes(b"x")

    def fit(stack, star_flat):
        ...

    one, two = (_bound(fit, name, SimpleNamespace(filename=flat)) for name in ("one", "two"))
    _write_witness("fit", {"k": 1.0}, one, "aaa")
    _write_witness("fit", {"k": 1.1}, two, "bbb")
    _write_witness("fit", {"k": 1.0}, one, "aaa")
    assert get_section(flat, "witness:fit") == {"call_hashes": ["aaa", "bbb"]}
    assert _witness_missing("fit", {"k": 1.0}, one, "aaa") is None
    assert _witness_missing("fit", {"k": 1.1}, two, "bbb") is None
    _remade(flat)
    assert _witness_missing("fit", {"k": 1.0}, one, "aaa") == flat


def test_a_stamp_naming_one_call_still_vouches_for_it(tmp_path):
    master = tmp_path / "m.fits"
    master.write_bytes(b"x")

    def analyze(m):
        ...

    bound = _bound(analyze, SimpleNamespace(filename=master))
    set_section(master, "witness:analyze", {"call_hash": "abc"})
    assert _witness_missing("analyze", {}, bound, "abc") is None
    _write_witness("analyze", {}, bound, "def")
    assert get_section(master, "witness:analyze") == {"call_hashes": ["abc", "def"]}


@dataclass(frozen=True)
class Img:
    filename: Path


def test_a_re_made_file_is_a_miss_through_the_decorator(tmp_path):
    store: dict = {}
    cached = make_cached_decorator(cache_provider=lambda: store)

    @cached.remote(sidecar_witness=True)
    def solve(image):
        return image

    @cached.remote
    def measure(image):
        return image

    master = tmp_path / "m.fits"
    master.write_bytes(b"x")
    image = Img(master)
    key = solve.call_key(image)
    store[key] = image
    store[measure.call_key(image)] = image
    assert solve.cached_value(image) == (False, None)            # an entry without its stamp
    _write_witness("solve", image, _bound(lambda image: None, image), key[1])
    assert solve.cached_value(image) == (True, image)
    _remade(master)
    assert solve.cached_value(image) == (False, None)
    assert measure.cached_value(image) == (True, image)          # no witness declared: a file is a file
