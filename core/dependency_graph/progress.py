from typing import Any
from collections import Counter
from dataclasses import is_dataclass, fields

from dependency_graph import GraphStatus
from hashing import hash_source_code
from profiling.estimate_time import estimate_time
from beartype import beartype


# What the progress dropdown calls each task type, in the user's words. A
# function not named here shows as its name with the underscores turned to
# spaces. One that `hidden()` says so is counted in the totals but not
# listed: it is the graph's own plumbing (a fan-in, a placeholder, a store,
# a builder), not work the user is waiting on. Add a line here when a new
# op shows up in the dropdown under its code name.
LABELS = {
    # the library
    "build_dir_library": "Reading your folders",
    "compute_image_metadata": "Reading and solving frames",
    "cluster_by_image_center": "Grouping frames by pointing",
    "run_from_frames": "Grouping frames into runs",
    "calibration_run_from_frames": "Grouping calibration frames into runs",
    "identify_camera_fingerprints": "Identifying cameras",
    "identify_calibration_stacks": "Identifying calibration stacks",
    "associate_calibration_stacks": "Matching calibration frames to lights",
    "identify_stacks": "Identifying stacks",
    "identify_targets": "Identifying targets",
    "targets_overlap": "Finding overlapping targets",
    "identify_mosaics": "Identifying mosaics",
    "measure_dust_run": "Measuring dust motes",
    "dust_epochs": "Fitting dust epochs",
    "measure_run_tilts": "Measuring sky gradients",
    "block_flat": "Measuring frames for the sky models",
    "fit_site": "Fitting a site's sky model",
    "download_from_asiair": "Downloading from the ASIAir",
    # shared masters
    "compute_shared_master": "Reading shared masters",
    "build_shared_library": "Reading other people's masters",
    "identify_foreign_stacks": "Admitting shared masters",
    "foreign_master": "Reading shared masters",
    "declare_master": "Recording what each master is",
    # flats
    "fit_flat_gain": "Fitting flat gains",
    "build_star_flat": "Building star flats",
    "build_sky_flat": "Building night-sky flats",
    # stacks
    "integrate_with_siril": "Stacking with Siril",
    "stack_files": "Stacking with PixInsight (WBPP)",
    "stack_files_oss": "Stacking (NumPy)",
    "plate_solve_image": "Solving plates",
    "analyze_master": "Measuring masters",
    "post_stack_calibrate": "Calibrating masters",
    "post_process_stack": "Post-processing masters in PixInsight",
    "post_process_stack_oss": "Post-processing masters (GraXpert)",
    # targets
    "merge_target_channel_oss": "Combining a filter's stacks",
    "merge_target_channel": "Combining a filter's stacks in PixInsight",
    "hdr_merge_masters": "HDR-combining exposures",
    "calibrate_channel": "Calibrating channels",
    "post_process_target": "Post-processing targets in PixInsight",
    "post_process_target_oss": "Post-processing targets",
    # mosaics
    "compute_viewbox_measured": "Measuring the canvas",
    "bxt_channel": "Deconvolving (BlurXTerminator)",
    "sxt_channel": "Separating stars (StarXTerminator)",
    "stars_channel": "Making stars layers",
    "native_star_separation": "Separating stars",
    "nxt": "Denoising (NoiseXTerminator)",
    "place_image": "Placing panels on the canvas",
    "channel_psf": "Measuring star widths",
    "proper_coadd_images": "Coadding panels",
    "proper_coadd_stars": "Coadding stars layers",
    "mosaic_neighbours": "Finding neighbouring panels",
    "merge_images_oss": "Merging panels",
    "merge_images_stars": "Merging stars layers",
    "merge_images_subframe": "Merging preview panels",
    "polish_background": "Polishing the mosaic background",
    "blend_linear_sho": "Making colour images",
    "stack_sho_channels": "Making colour images",
    "linear_rgb_starless": "Making colour images",
    "linear_rgb_stars": "Making colour images",
    "linear_narrowband_starless": "Making colour images",
    "linear_lum": "Making colour images",
    "linear_lum_stars": "Making colour images",
    "color_post_process": "Making colour images",
    "crop_panel": "Cutting panel tiles",
    "blend_panels": "Blending panel tiles",
    # previews and renders
    "subframe_channel": "Preparing preview frames",
    "store_mosaic_color_channel_subframe": "Storing preview channels",
    "stack_thumbnail": "Making thumbnails",
    "calibration_stack_thumbnail": "Making thumbnails",
    "time_lapse_video": "Rendering the time-lapse",
    "hubble_frame": "Rendering time-lapse frames",
    "sho_composite": "Rendering time-lapse frames",
    # planning: the graph builders and tracers, minutes on a large library
    "build_main_processing_graph": "Planning the work",
    "build_preview_graph": "Planning previews",
    "build_regroup_graph": "Regrouping",
    "build_models_graph": "Planning dust and sky measurements",
    "trace_pipeline": "Planning a pipeline",
    "trace_cart_item": "Planning a pipeline",
    # a pipeline's own PixInsight and Siril steps
    "pixinsight_session": "Running PixInsight steps",
    "siril_session": "Running Siril steps",
    # housekeeping
}

_HIDDEN = frozenset({
    "inherit_plate_solution", "combine_dicts", "combine_stacks", "run_pipeline", "build_library_dicts", "build_shared_dicts", "publish_library_refs", "load_library_now", "update_state",
    "validate_stacks", "validate_targets", "validate_mosaics", "prepare_stack_for_ui", "get_stack_subframe_image",
    "get_available_resources", "mint_star_flats", "merge_star_flats", "identify_star_flats", "merge_sky_flats",
    "identify_sky_flats", "merge_dust_epochs", "merge_site_models", "keep_frame", "keep_layers", "hubble_values",
    "store_stacks", "store_targets", "store_mosaics", "store_calibration_stacks", "store_dust_epochs",
    "store_site_models", "regrouped", "dust_stage", "site_stage",
})
_HIDDEN_PREFIXES = ("scatter_", "gather_", "store_ui_", "_")
_HIDDEN_SUFFIXES = ("_done", "_for_ui", "_scope")


def label_for(fn_name: str) -> str:
    """The dropdown's words for a task type."""
    return LABELS.get(fn_name) or fn_name.replace("_", " ").strip().capitalize()


def hidden(fn_name: str) -> bool:
    """Plumbing the dropdown leaves out: fan-ins, placeholders, stores,
    builders and UI bookkeeping."""
    return (fn_name in _HIDDEN or fn_name.startswith(_HIDDEN_PREFIXES)
            or fn_name.endswith(_HIDDEN_SUFFIXES))


# Convert a GraphStatus snapshot into the per-task-type dict that the
# UI's ProgressComponent reads. Each entry shows what the compute graph
# is doing for one function (done + running + ready + waiting) so the
# user can watch e.g. "place_image 12/34" tick up over successive SSE
# updates. `_totals` rolls the same numbers up across the whole graph.
@beartype
def graph_status_to_progress(status: GraphStatus) -> dict[str, Any]:
    running = Counter(n.task._function.__name__ for n in status.in_flight_nodes)
    ready = Counter(n.task._function.__name__ for n in status.ready_nodes)

    # Pick a representative live node per fn name — its source hash and
    # inferred quality drive the estimate_time profile lookup.
    sample_node = {}
    for n in status.in_flight_nodes + status.ready_nodes:
        sample_node.setdefault(n.task._function.__name__, n)

    fn_names = running.keys() | ready.keys() | status.total_per_fn.keys()

    status_dict: dict[str, Any] = {}
    for fn in fn_names:
        if hidden(fn):
            continue        # counted in `_totals` below, not listed
        d = status.done_per_fn.get(fn, 0)
        r = running.get(fn, 0)
        rd = ready.get(fn, 0)
        # total_per_fn comes from GraphRuntime; fall back when the
        # caller didn't populate it (synthetic test fixtures).
        t = max(status.total_per_fn.get(fn, 0), d + r + rd)
        remaining = t - d

        sample = sample_node.get(fn)
        if sample is not None and remaining > 0:
            estimated = estimate_time(
                fn,
                remaining,
                fn_hash=hash_source_code(sample.task._function),
            ) or 0
        else:
            estimated = 0

        status_dict[fn] = {
            "label": label_for(fn),
            "done_number": d,
            "running_number": r,
            "ready_number": rd,
            "waiting_number": t - d - r - rd,
            "total_number": t,
            "remaining_number": remaining,
            "estimated_time": estimated,
        }

    total_remaining = (
        len(status.ready_nodes)
        + len(status.in_flight_nodes)
        + status.waiting_count
    )
    status_dict["_totals"] = {
        "total_number": total_remaining + status.done_count,
        "remaining_number": total_remaining,
    }

    return status_dict


def running_snapshot(status: GraphStatus, address_of: dict[str, str]) -> dict[str, dict]:
    """What is running where: `{node_id: {op, started_at, ray_node_id, host}}`
    for every in-flight node, host resolved through `address_of` (Ray node
    id -> address). Published as `node_running` on each status tick and
    cleared when a run drains; a run that dies otherwise leaves the last
    tick's entries until the next run's first tick overwrites them."""
    from dependency_graph.visual_graph import node_to_id
    return {
        node_to_id(n): {
            "op": n.task._function.__name__,
            "started_at": started_at,
            "ray_node_id": ray_node_id,
            "host": address_of.get(ray_node_id) if ray_node_id else None,
        }
        for n, (started_at, ray_node_id) in status.in_flight_placement.items()
    }
