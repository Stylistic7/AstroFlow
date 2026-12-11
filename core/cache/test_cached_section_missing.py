"""A result that lives in a sidecar section (a plate solution, a master's
analysis) is a hit only while that section is still in the sidecar: a file
re-made under the same call has a fresh sidecar, and the cache entry is then
the result for the OLD pixels (661 masters, 2026-12-10)."""
import inspect
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from cache.cached_decorator import _cached_section_missing, make_cached_decorator
from file_io.sidecar import set_section, sidecar_path_for


def _bound(fn, *args) -> inspect.BoundArguments:
    return inspect.signature(fn).bind(*args)


def test_the_section_is_looked_for_on_the_result_or_else_the_first_argument(tmp_path):
    master = tmp_path / "m.fits"
    master.write_bytes(b"x")
    set_section(master, "analysis", {"noise": 1})

    def analyze(m):
        ...

    with_file = _bound(analyze, SimpleNamespace(filename=master))
    assert _cached_section_missing({"noise": 1}, with_file, "analysis") is None
    assert _cached_section_missing({"noise": 1}, with_file, "plate_solution") == master
    # the result's own file wins over the arguments'
    assert _cached_section_missing(SimpleNamespace(filename=str(master)), _bound(analyze, None), "analysis") is None
    assert _cached_section_missing(SimpleNamespace(filename=str(master)), _bound(analyze, None), "plate_solution") == master
    # nothing carries a file: nothing to check
    assert _cached_section_missing({"noise": 1}, _bound(analyze, None), "analysis") is None


@dataclass(frozen=True)
class Img:
    filename: Path


def test_a_re_made_file_with_a_fresh_sidecar_is_a_miss(tmp_path):
    store: dict = {}
    cached = make_cached_decorator(cache_provider=lambda: store)

    @cached.remote(sidecar_section="plate_solution")
    def solve(image):
        return image

    @cached.remote
    def measure(image):
        return image

    master = tmp_path / "m.fits"
    master.write_bytes(b"x")
    image = Img(master)
    # the solve ran once: its entry is in the cache, its section in the sidecar
    store[solve.call_key(image)] = image
    store[measure.call_key(image)] = image
    set_section(master, "plate_solution", {"data": {"CRPIX1": 1.0}})
    assert solve.cached_value(image) == (True, image)
    assert measure.cached_value(image) == (True, image)

    # the master is re-made under the same call: same path, fresh sidecar
    sidecar_path_for(master).unlink()
    set_section(master, "image_metadata", {"header": {}})
    assert solve.cached_value(image) == (False, None)
    assert solve.is_cached(image) is False
    assert measure.cached_value(image) == (True, image)   # no section declared: a file is a file
