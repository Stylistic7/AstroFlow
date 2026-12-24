"""AstroFlow's own NumPy stacker instead of a stacking program, then the
open-source merge.

What it does, stack by stack: the frames are registered and combined by
`stack_files_oss` (astroalign registration, a streaming sigma-clipped
mean), with the calibration masters built the same way; the master is
plate-solved and post-processed by `post_process_stack_oss` (GraXpert
background correction, then a solve). Then the shared steps
(`pipelines.framework`): PixInsight HDR-combines a filter's stacks into one
channel, deconvolution and star separation per panel, placement on one
canvas, the merge, the polish, and the colour images.

An experiment kept for comparison: the per-stack "Master" tap is an
apples-to-apples look at NumPy stacking against WBPP and Siril with
everything else held constant. It is slow on full-resolution frames.

`stack_files_oss` reads its calibration masters from disk rather than
taking them as inputs, so `calibration_masters_on_disk` builds them in
order first and the light master waits for them (`_after`).
"""
from metadata.solve_nodes import plate_solve_image
from pipelines.framework import register
from stacks.foreign import foreign_post_processed_master, is_foreign
from stacks.master_identity import declare_master
from stacks.post_processing.oss import post_process_stack_oss
from stacks.stacking.oss import calibration_masters_on_disk, stack_files_oss

PIPELINE = "OSS Stack + OSS Mosaic"


def raw_master(stack, config):
    """The light master, once every calibration master is on disk, then a
    plate solution."""
    return plate_solve_image(stack_files_oss(
        stack, config, _after=calibration_masters_on_disk(stack, config)))


def post_processed(stack, config, master):
    """GraXpert background correction and a fresh solve. In fast tests
    `mock_pixinsight` skips GraXpert."""
    return plate_solve_image(post_process_stack_oss(
        stack, config.development_settings.mock_pixinsight, config.background_pedestal, master))


def post_processed_master(stack, config):
    """The raw master post-processed; a shared stack arrives as a master
    already."""
    if is_foreign(stack):
        return foreign_post_processed_master(stack, config, post_processed)
    raw = raw_master(stack, config)
    master = post_processed(stack, config, raw)
    declare_master(stack, master, raw)
    return master


for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master)
