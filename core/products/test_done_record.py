"""A finished product found in the output folder is used, not made again,
and a file that is still arriving is not a finished product
(`products.done_record`).

Another cluster sharing the output folder is played here by forgetting
everything this one's cache knows and emptying its scratch: what is left is
exactly what a second cluster would see, the files in the folder."""
from pathlib import Path

import pytest

from context import context, get_cache
from dependency_graph import run_graph
from dependency_graph._scratch_fixtures import (
    build_plain, build_scope, executions, exposed_source, pair_top, top,
)
from file_io.scratch import wipe
from file_io.sidecar import sidecar_path_for
from products.done_record import SECTION, whole


@pytest.fixture
def out(test_context):
    context.output_dir = Path(context.output_dir).resolve()
    return Path(context.output_dir)


def _as_another_cluster():
    cache = get_cache()
    for key in list(cache):
        if isinstance(key, tuple) and str(key[0]).startswith("_sc_"):
            del cache[key]
    wipe()


def _product(out, op: str) -> Path:
    (found,) = sorted((out / op).glob("*.fits"))
    return found


def _counts(out) -> tuple:
    return tuple(executions(out, op) for op in ("_sc_source", "_sc_middle", "_sc_terminal"))


def test_a_published_product_is_recorded_and_whole(out):
    run_graph(exposed_source(1))
    product = _product(out, "_sc_source")
    assert whole(product)
    # Half of it: what a sync tool shows while the file is arriving.
    data = product.read_bytes()
    product.write_bytes(data[: len(data) // 2])
    assert not whole(product)
    # All of its length, not all of its bytes: a file laid out before it is filled.
    middle = len(data) // 2
    product.write_bytes(data[:middle] + bytes(b ^ 255 for b in data[middle:middle + 8]) + data[middle + 8:])
    assert not whole(product)
    product.write_bytes(data)
    assert whole(product)


def test_a_file_without_its_record_or_under_another_name_is_not_a_product(out):
    run_graph(exposed_source(2))
    product = _product(out, "_sc_source")
    renamed = product.with_name("0" * 16 + ".fits")
    renamed.write_bytes(product.read_bytes())
    sidecar_path_for(renamed).write_text(sidecar_path_for(product).read_text())
    assert not whole(renamed)
    sidecar_path_for(product).write_text('{"astroflow": {')     # the sidecar itself half arrived
    assert not whole(product)
    sidecar_path_for(product).unlink()
    assert not whole(product)


def test_a_product_another_cluster_made_is_not_made_again(out):
    run_graph(exposed_source(3))
    _as_another_cluster()
    run_graph(exposed_source(3))
    assert executions(out, "_sc_source") == 1


def test_a_subgraph_another_cluster_finished_is_skipped_whole(out):
    """Only the terminal is in the folder. The interior, which the other
    cluster kept in its own scratch, is never asked for."""
    run_graph(top(build_scope, 4, "a"))
    _as_another_cluster()
    run_graph(top(build_scope, 4, "a"))
    assert _counts(out) == (1, 1, 1)


def test_a_subgraph_that_ends_in_an_annotated_image_is_skipped_too(out):
    """A subgraph's terminal is often a note on an image (its plate
    solution). The note is in the image's sidecar, which travels with it."""
    run_graph(pair_top(5, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_note") == 1
    _as_another_cluster()
    run_graph(pair_top(5, "a"))
    assert _counts(out) == (1, 1, 1) and executions(out, "_sc_note") == 1


def test_a_product_still_arriving_is_made_here(out):
    run_graph(top(build_plain, 6, "a"))
    product = _product(out, "_sc_middle")
    data = product.read_bytes()
    product.write_bytes(data[: len(data) // 2])
    _as_another_cluster()
    run_graph(top(build_plain, 6, "a"))
    assert _counts(out) == (1, 2, 1), "only the unfinished one is made; its neighbours are adopted"
    assert whole(_product(out, "_sc_middle"))


def test_a_file_from_before_records_is_never_adopted(out):
    from file_io.sidecar import update_sidecar
    run_graph(exposed_source(7))
    update_sidecar(_product(out, "_sc_source"), lambda root: root["astroflow"].pop(SECTION))
    _as_another_cluster()
    run_graph(exposed_source(7))
    assert executions(out, "_sc_source") == 2
