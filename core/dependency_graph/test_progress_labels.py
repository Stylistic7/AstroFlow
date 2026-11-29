"""The progress dropdown speaks in the user's words and leaves the graph's
plumbing out, while the totals still count everything."""
from collections import Counter

from dependency_graph.classes import GraphStatus
from dependency_graph.progress import LABELS, graph_status_to_progress, hidden, label_for


def test_a_named_task_type_gets_its_words_and_an_unnamed_one_its_name_in_words():
    assert label_for("integrate_with_siril") == "Stacking with Siril"
    assert label_for("some_new_op") == "Some new op"
    assert label_for("build_main_processing_graph") == "Planning the work"
    assert all(v[0].isupper() for v in LABELS.values())


def test_plumbing_is_hidden_and_work_is_not():
    for name in ("run_pipeline_done", "main_processing_graph_done", "scatter_customize_targets", "gather_objects",
                 "merge_scope", "store_ui_stacks", "process_stacks_for_ui", "inherit_plate_solution", "_mark_done",
                 "combine_dicts", "run_pipeline", "merge_dust_epochs"):
        assert hidden(name), name
    for name in ("integrate_with_siril", "compute_image_metadata", "place_image", "store_mosaic_color_channel_subframe",
                 "sweep_orphans", "measure_dust_run", "build_main_processing_graph", "trace_pipeline", "gather", "process"):
        assert not hidden(name), name


def test_hidden_types_are_left_out_of_the_listing_but_counted_in_the_totals():
    status = GraphStatus(done_count=7, waiting_count=3,
                         done_per_fn=Counter({"place_image": 4, "scatter_customize_targets": 2, "run_pipeline_done": 1}),
                         total_per_fn=Counter({"place_image": 6, "scatter_customize_targets": 2, "run_pipeline_done": 1,
                                               "merge_images_oss": 2}))
    out = graph_status_to_progress(status)
    assert set(out) == {"place_image", "merge_images_oss", "_totals"}
    assert out["place_image"]["label"] == "Placing panels on the canvas"
    assert out["place_image"]["done_number"] == 4 and out["place_image"]["total_number"] == 6
    assert out["_totals"] == {"total_number": 10, "remaining_number": 3}
