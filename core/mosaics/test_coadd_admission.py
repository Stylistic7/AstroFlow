"""End to end on a Ray test context: a survey-like shared master, of another
pixel scale and with a FILTER name of its own, overlapping our two-panel
mosaic is identified as a foreign target of its own, listed as the mosaic's
neighbour, and admitted as an extra panel by the proper-coadd pipeline
alone. The feathered pipeline's trace merges our two panels, the coadd's
three, on one canvas measured from ours; a quarantined survey panel stays
out; a survey panel in a band we did not shoot joins no channel."""
from metadata.shared_masters import imports_dir
from frozendict import frozendict

from compute_graph import build_compute_graph
from context import context
from decisions.decisions import DecisionKey, DecisionOverride, ObjectType
from decisions.settings import ProcessingConfig
from dependency_graph import run_graph
from dependency_graph.classes import Node
from dependency_graph.tracing import trace
from testing import make_synthetic_frames
from testing.shared_masters import write_shared_master

SURVEY_H, SURVEY_O = "e" * 16, "d" * 16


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


def _panel_ids(scope_node: Node) -> tuple:
    """The targets a merge scope was recorded with: the one tuple among its
    literal args (handles such as the viewbox and the layers are edges)."""
    (targets,) = [a for a in scope_node.args if isinstance(a, tuple)]
    return tuple(t.id for t in targets)


def test_a_survey_panel_over_our_mosaic_is_admitted_by_the_proper_coadd_pipeline_alone(test_context, tmp_path):
    frames = context.input_dirs[0]
    make_synthetic_frames(ra=100, dec=50.0, prefix="a", number=5, dither=0, dest_dir=frames)
    make_synthetic_frames(ra=100, dec=50.1, prefix="b", number=5, dither=0, dest_dir=frames)   # 6' north: half overlap
    share = imports_dir(context.output_dir)
    share.mkdir()
    run_graph(build_compute_graph())
    assert len(context.targets) == 2 and len(context.mosaics) == 1, "two panels, one mosaic"
    assert not context.mosaic_neighbours
    own = set(context.targets)

    # A survey's Hα panel over both of ours, at 3.15"/px with its own FILTER
    # name; and a panel of another band at yet another scale, also over us.
    write_shared_master(share / "survey_h.fits", ra=100.0, dec=50.05, scale=3.15, nx=600, ny=600,
                        filter="H-Alpha 656/3", call_hash=SURVEY_H, stable_hash=SURVEY_H, stamp="")
    write_shared_master(share / "survey_o.fits", ra=100.0, dec=50.05, scale=4.0, nx=600, ny=600,
                        filter="OIII", call_hash=SURVEY_O, stable_hash=SURVEY_O, stamp="")
    run_graph(build_compute_graph())
    assert set(context.targets) == own | {SURVEY_H, SURVEY_O}, "another scale: targets of their own"
    ((mosaic_id, mosaic_ref),) = context.mosaics.items()
    mosaic = mosaic_ref.get()
    assert set(mosaic.target_ids) == own, "the mosaic stays our panels"
    assert context.mosaic_neighbours == {mosaic_id: ((SURVEY_O, True), (SURVEY_H, True))}
    assert mosaic.filters == ["H"]

    import pipelines.hybrid_siril_graxpert_oss_mosaic as feathered
    import pipelines.hybrid_siril_graxpert_proper_coadd as coadd
    config = _config()
    fe = _by_op(trace(feathered.for_mosaic._function, mosaic, config))
    pc = _by_op(trace(coadd.for_mosaic._function, mosaic, config))
    panels = tuple(t.id for t in mosaic.panels(config.decisions))

    (scope,) = fe["merge_polish_scope"]
    assert _panel_ids(scope) == panels
    assert "channel_psf" not in fe and "coadd_polish_scope" not in fe
    # each panel's separation is a subgraph; whether it deconvolves is its `bxt` argument
    assert all(n.args[3] is True for n in fe["separation_scope"])
    (scope,) = pc["coadd_polish_scope"]
    assert _panel_ids(scope) == (*panels, SURVEY_H), "our panels first, the survey's after them"
    (stars,) = pc["coadd_stars_scope"]
    assert _panel_ids(stars) == (*panels, SURVEY_H)
    assert len(pc["channel_psf"]) == 3 and "merge_polish_scope" not in pc
    assert all(n.args[3] is False for n in pc["separation_scope"]), "no deconvolution before a coadd"
    assert fe["compute_viewbox_measured"] == pc["compute_viewbox_measured"], "one canvas, measured from our panels"
    assert all(SURVEY_O not in _panel_ids(n) for n in (*pc["coadd_polish_scope"], *pc["coadd_stars_scope"])), \
        "a band we did not shoot joins no channel"

    quarantined = _config({DecisionKey.quarantine(ObjectType.TARGET, SURVEY_H): DecisionOverride(choice="exclude")})
    (scope,) = _by_op(trace(coadd.for_mosaic._function, mosaic, quarantined))["coadd_polish_scope"]
    assert _panel_ids(scope) == panels, "a quarantined survey panel stays out"
