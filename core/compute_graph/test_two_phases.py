"""A pass in two phases (`StateActor._handle`): everything is identified
and previewed, then the rigs and sites are measured and the cart's work is
done. The first phase does not wait for what only the second uses, and the
second does not do the first's work again."""
import datetime
from collections import Counter

from compute_graph.compute_graph import build_compute_graph, build_regroup_graph, regrouped
from context import context
from dependency_graph import Graph, run_graph
from metadata.image_metadata import scatter_compute_image_metadata
from testing import make_synthetic_frames

IDENTIFYING = {"build_dir_library", "cluster_by_image_center", "identify_camera_fingerprints", "identify_stacks",
               "identify_targets", "identify_mosaics"}
MEASURING = {"measure_dust_run", "dust_epochs", "merge_dust_epochs"}


def steps(graph: Graph) -> Counter:
    """The steps of `graph`, by name, as it is run: made now or made before."""
    seen = Counter()
    graph.node_status_fn = lambda node, result: seen.update([node.task._function.__name__])
    run_graph(graph)
    return seen


def test_the_previews_do_not_wait_for_dust_and_sky_and_the_main_graph_does_not_regroup_again(test_context):
    make_synthetic_frames(ra=100, dec=50, prefix="foo", number=10, dither=0, dest_dir=context.input_dirs[0])
    settings = context.settings
    regroup = (build_regroup_graph, settings.clustering_settings, settings.decision_overrides)

    # Phase 1, as far as the previews' own start: read, identify, note it.
    context.regrouped = False
    ran = steps(Graph({regroup: {scatter_compute_image_metadata}, regrouped: {regroup}}))
    assert IDENTIFYING <= set(ran), ran
    assert not MEASURING & set(ran), "no sub is read for its dust before the previews can start"
    assert context.regrouped and len(context.stacks) == 1 and context.dust_epochs is None
    stacks = dict(context.stacks)

    # Phase 2 starts from what phase 1 left: the rigs and sites, then the cart.
    ran = steps(build_compute_graph(identified=True))
    assert MEASURING <= set(ran) and "build_main_processing_graph" in ran, ran
    assert not IDENTIFYING & set(ran) and "scatter_compute_image_metadata" not in ran, "nothing is read or identified twice"
    assert context.dust_epochs is not None and context.site_models is not None
    assert dict(context.stacks) == stacks

    # On its own, with no first phase before it, the graph is the whole
    # pass. The dust and the sky are made already: their planners say so
    # (`dependency_graph.answered`), and the runtime is handed the tables.
    dust, sites = context.dust_epochs, context.site_models
    ran = steps(build_compute_graph())
    assert IDENTIFYING <= set(ran) and "build_main_processing_graph" in ran, ran
    assert not MEASURING & set(ran), "not one of their steps is looked at again"
    assert context.dust_epochs == dust and context.site_models == sites, "and the tables are the ones they were"

    # A second night of the same field: another run, so the dust is measured again.
    make_synthetic_frames(ra=100, dec=50, prefix="bar", number=10, dither=0, dest_dir=context.input_dirs[0],
                          start_datetime=datetime.datetime(2024, 3, 9, 20, 0, 0))
    ran = steps(build_compute_graph())
    assert MEASURING <= set(ran), ran
    assert len(context.dust_epochs.model_of_run) > len(dust.model_of_run), "the new run has its epoch"
