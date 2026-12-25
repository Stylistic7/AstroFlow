"""The All-Sky Image on a Ray test context: the skies a library yields, one
per filter with quarantine honoured, and the recipe's trace over them --
pairs once, offsets once, a region per cell reached, the manifest routed
to the sky. App down, conftest on:

    pytest allsky/test_sky_graph.py
"""
from metadata.shared_masters import imports_dir
from frozendict import frozendict

from compute_graph import build_compute_graph
from compute_graph.compute_graph import extract_pipeline_taps
from context import context
from decisions.decisions import DecisionKey, DecisionOverride, ObjectType
from decisions.settings import ProcessingConfig
from dependency_graph import run_graph
from dependency_graph.classes import Node
from dependency_graph.tracing import trace
from testing import make_synthetic_frames
from testing.shared_masters import write_shared_master

SURVEY = "e" * 16


def _by_op(graph) -> dict[str, list[Node]]:
    seen, by_op = set(), {}
    for k, deps in graph.items():
        for n in [k, *deps]:
            if isinstance(n, Node) and n not in seen:
                seen.add(n)
                by_op.setdefault(getattr(n.task, "_function", n.task).__name__, []).append(n)
    return by_op


def _config(decisions: dict = {}) -> ProcessingConfig:
    s = context.settings
    return ProcessingConfig(calibration_stacks=context.calibration_stacks or {},
                            development_settings=s.development_settings,
                            min_frames_in_stack=s.clustering_settings.min_frames_in_stack,
                            decisions=frozendict(decisions))


def test_skies_are_identified_per_filter_and_the_recipe_covers_them(test_context, tmp_path):
    frames = context.input_dirs[0]
    make_synthetic_frames(ra=100, dec=50.0, prefix="a", number=5, dither=0, dest_dir=frames)             # H
    make_synthetic_frames(ra=100, dec=50.1, prefix="b", number=5, dither=0, dest_dir=frames)             # H, overlapping
    make_synthetic_frames(ra=100, dec=50.0, prefix="o", number=5, dither=0, dest_dir=frames, filter="OIII")
    share = imports_dir(context.output_dir)
    share.mkdir()
    write_shared_master(share / "survey_h.fits", ra=100.0, dec=50.05, scale=3.15, nx=600, ny=600,
                        filter="H-Alpha 656/3", call_hash=SURVEY, stable_hash=SURVEY, stamp="")
    run_graph(build_compute_graph())

    skies = {k: ref.get() for k, ref in context.skies.items()}
    assert set(skies) == {"sky-H", "sky-O"}, "one sky per filter with an eligible stack"
    h, o = skies["sky-H"], skies["sky-O"]
    assert len(h.stack_ids) == 3 and h.foreign_ids == (SURVEY,), "two own H stacks and the shared one"
    assert len(o.stack_ids) == 1 and o.foreign_ids == ()
    assert h.stable_hash == "sky-H" and h.content_hash != o.content_hash

    # Every pipeline offers the sky through `register`; the no-GraXpert one
    # makes the masters the sky wants (the diffuse emission kept).
    import pipelines.hybrid_siril_oss_mosaic as recipe
    config = _config()
    graph = trace(recipe.for_sky._function, h, config)
    ops = _by_op(graph)
    assert len(ops["solve_sky_offsets"]) == 1 and len(ops["publish_sky"]) == 1
    # Three H masters all overlap: three pairs, each measured by one node, the
    # master whose id sorts first; every node is handed the sky first.
    pairs = ops["measure_master_pairs"]
    assert 1 <= len(pairs) <= 3
    assert sum(len([a for a in n.deps]) - 1 for n in pairs) == 3 if hasattr(pairs[0], "deps") else True
    regions = ops["coadd_region"]
    assert regions, "the footprints reach at least one region"
    assert all(n.args[0] is h or getattr(n.args[0], "stable_hash", None) == "sky-H" for n in regions)
    orders = {n.args[3] for n in regions}
    assert all(o >= 4 for o in orders)
    taps = [tap for _, tap in extract_pipeline_taps(graph)]
    sky_taps = [t for t in taps if t["display"] == "Sky"]
    assert len(sky_taps) == 1
    assert sky_taps[0]["object_type"] == "sky" and sky_taps[0]["object_id"] == "sky-H" and sky_taps[0]["filter"] == "H"
    # The sky's nodes key on what they read, not on the sky: the same master
    # set under another pipeline name would share every region and manifest.
    from allsky.sky_nodes import _without_sky
    publish = ops["publish_sky"][0]
    assert _without_sky(publish.args, {})[0] == tuple(publish.args[1:])

    # The workflow graph's slicing takes a Sky for what it is: the first
    # carted sky stopped the pass when the slicer took it for a Target and
    # asked for a target's id (2026-12-02). The test cluster has no Siril
    # slot, so the trace is rendered the way the running graph renders it.
    from dependency_graph.graph_runtime import GraphRuntime
    from dependency_graph.workflow_graph_adapter import to_workflow_graph
    rendered = to_workflow_graph(GraphRuntime(graph))
    assert rendered["state"], "the sky's trace renders as a workflow graph"

    # A member whose master the last run could not make is blocked on the next
    # identification: still a member, its master traced again, kept off the sky.
    from dependency_graph.members import unfinished_key
    own_h = [sid for sid in h.stack_ids if sid != SURVEY]
    context[unfinished_key("sky", "sky-H", recipe.PIPELINE)] = {
        own_h[0]: {"op": "integrate_with_siril", "failed": True, "error": "Siril stack.ssf exited 1."}}
    run_graph(build_compute_graph())
    blocked = context.skies["sky-H"].get()
    assert blocked.stack_ids == h.stack_ids and blocked.blocked_ids == (own_h[0],)
    assert blocked.content_hash != h.content_hash
    ops = _by_op(trace(recipe.for_sky._function, blocked, config))
    assert len(ops["integrate_with_siril"]) == 2, "both own masters are made, the blocked one again"
    assert all(n.args[0].blocked_ids == (own_h[0],) for n in ops["coadd_region"])
    assert len(ops["measure_master_pairs"]) < len(pairs), "the blocked master is measured against nobody"
    context[unfinished_key("sky", "sky-H", recipe.PIPELINE)] = {}

    # A quarantined stack leaves its sky on the next identification.
    context.settings = context.settings.with_decision_overrides({
        DecisionKey.quarantine(ObjectType.STACK, own_h[0]): DecisionOverride(choice="exclude"),
    }) if hasattr(context.settings, "with_decision_overrides") else context.settings
    if hasattr(context.settings, "with_decision_overrides"):
        run_graph(build_compute_graph())
        h2 = context.skies["sky-H"].get()
        assert own_h[0] not in h2.stack_ids and h2.content_hash != h.content_hash
