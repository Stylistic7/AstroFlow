"""The driver-side dispatch short-circuit: a node whose cache entry is valid
is completed inline in the driver — NEVER submitted to Ray.

Why it matters: `auto_memory` ops run `max_calls=1`, so a remote "cache hit"
still boots a fresh worker that imports the whole app just to read one cache
entry (measured 2026-08-26: 1,799 fresh processes for 4,835 hits — hours of
wall-clock for milliseconds of lookups). The probe is `cached_value` — the same read-only machinery the
subgraph terminal-skip trusts — so validity rules (including stale-on-disk)
are identical to a real lookup.
"""
import os
import time
from pathlib import Path

from context import context
from decorators import node
from dependency_graph import run_graph
from dependency_graph.classes import Graph
from dependency_graph.tracing import trace
from dependency_graph._delete_intermediates_fixtures import (
    _note_execution, _write_small_fits, executions,
)
from file_io.types import FitsFilePath, Produced


@node()
def _hit_probe_op(tag: str, *, out: FitsFilePath) -> Produced:
    """Plain cached op with a persistent output — the canonical "should be a
    free hit on rerun" shape."""
    _note_execution("_hit_probe_op")
    _write_small_fits(out, len(tag))
    return Produced(out)


def _count_submits(monkeypatch):
    """Count real Ray submissions per op name."""
    import dependency_graph.dependency_graph as dd
    counts: dict[str, int] = {}
    real = dd._submit_node

    def counting(rt, node, *a, **kw):
        name = getattr(node.task, "__name__", "?")
        counts[name] = counts.get(name, 0) + 1
        return real(rt, node, *a, **kw)

    monkeypatch.setattr(dd, "_submit_node", counting)
    return counts


def test_second_run_never_submits_the_cached_node(test_context, monkeypatch):
    def _body():
        return _hit_probe_op("config-A")

    # Run 1: a genuine miss — the body executes remotely.
    run_graph(Graph(trace(_body)))
    out_dir = Path(context.output_dir)
    assert executions(out_dir, "_hit_probe_op") == 1

    # Run 2: the driver probes the cache and completes inline. The body must
    # not run again AND the node must never be handed to Ray at all.
    counts = _count_submits(monkeypatch)
    run_graph(Graph(trace(_body)))
    assert executions(out_dir, "_hit_probe_op") == 1, (
        "cache hit re-executed the body")
    assert counts.get("_hit_probe_op", 0) == 0, (
        "cache hit was submitted to Ray — the driver-side short-circuit "
        "did not fire, so the hit paid a fresh max_calls=1 worker boot")


def test_stale_on_disk_entry_still_dispatches(test_context, monkeypatch):
    """The probe follows the SAME validity rules as a real lookup: an entry
    whose output file was deleted is a miss, so the node dispatches and the
    body re-runs — the self-healing contract, unchanged."""
    def _body():
        return _hit_probe_op("config-B")

    run_graph(Graph(trace(_body)))
    out_dir = Path(context.output_dir)
    produced = Path(_hit_probe_op.filename_fn("config-B"))
    assert produced.exists()
    produced.unlink()

    run_graph(Graph(trace(_body)))
    assert executions(out_dir, "_hit_probe_op") >= 2, (
        "stale entry (file deleted) must re-run the body, not fake a hit")
    assert produced.exists(), "the re-run must restore the output"


def test_cached_graph_entry_is_refused_on_read(test_context):
    """A pre-2026-08-19 diskcache entry holding a pickled Graph must read as
    a MISS (the store side already refuses to write them): replaying a
    cached PLAN re-expands stale nodes forever — a fossil
    `process_stacks_for_ui` Graph made every UI poll fan out 1,031 nodes on
    every boot for a week. The re-run's real result then overwrites the
    fossil under the same key, so the heal is permanent."""
    from context import get_cache
    from dependency_graph.classes import Graph

    # Prime a legitimate entry, then poison it the way the old code did.
    run_graph(Graph(trace(lambda: _hit_probe_op("config-C"))))
    hit, _ = _hit_probe_op.cached_value("config-C")
    assert hit
    cache = get_cache()
    key = next(k for k in cache.iterkeys()
               if isinstance(k, tuple) and k[0] == "_hit_probe_op")
    cache[key] = Graph({})   # the fossil

    hit, value = _hit_probe_op.cached_value("config-C")
    assert not hit, "a cached Graph must read as a miss, never replay"

    # And the system self-heals: the next run re-executes and overwrites.
    run_graph(Graph(trace(lambda: _hit_probe_op("config-C"))))
    hit, value = _hit_probe_op.cached_value("config-C")
    assert hit and not isinstance(value, Graph)


def test_a_hit_dates_its_file_from_this_pass(test_context):
    """The orphan sweep running alongside a pass takes untraced files older
    than the pass; a hit's file is read, not rewritten, so the driver touches
    it as it completes the node (`orphan_sweep.mark_read`) and the sweep's
    window spares what the pass is about to read."""
    def _body():
        return _hit_probe_op("config-D")

    run_graph(Graph(trace(_body)))
    produced = Path(_hit_probe_op.filename_fn("config-D"))
    yesterday = time.time() - 86400.0
    os.utime(produced, (yesterday, yesterday))

    run_graph(Graph(trace(_body)))                                        # a hit: nothing rewrites the file

    assert produced.stat().st_mtime > yesterday + 3600.0, "the hit must date its file from this pass"
