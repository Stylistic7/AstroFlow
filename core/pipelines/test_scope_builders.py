"""Every subgraph the pipelines use is declared with `@subgraph`.

A subgraph handed to the graph as a bare function fails late, in
`Node.__hash__`'s determinism guard, and only at TRACE time, where
per-pipeline error handling swallows it: `subframe_scope` shipped undecorated
(10169404) and every Mosaic-level Subframe trace silently failed for two days.
This pins the contract at import time instead.
"""


def test_every_subgraph_is_declared():
    from mosaics.color.post_process import separation_scope
    from mosaics.merging.coadd import coadd_polish_scope, coadd_scope, coadd_stars_scope
    from mosaics.merging.oss import merge_scope, merge_stars_scope
    from mosaics.panels import _panel_stage
    from pipelines.framework import merge_polish_scope
    from pipelines.subframe import subframe_scope

    for builder in (merge_scope, merge_stars_scope, merge_polish_scope, subframe_scope, separation_scope,
                    coadd_scope, coadd_polish_scope, coadd_stars_scope, _panel_stage):
        assert hasattr(builder, "_function") and hasattr(builder, "remote"), f"{builder!r} is not a @subgraph"
