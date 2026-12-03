"""PixInsight stacks and post-processes, the open-source merge builds the
mosaic.

What it does, stack by stack:

1. PixInsight's WBPP integrates the frames into a master (`stack_files`),
   with bias, dark and flat masters made the same way.
2. The master is plate-solved and post-processed in PixInsight
   (`post_process_stack`): WriteAstrometricSolution, the Gaia gain (SPFC),
   and MultiscaleGradientCorrection with a MARS sky reference.

Then the shared steps (`pipelines.framework`): PixInsight HDR-combines a
filter's stacks into one channel, deconvolution and star separation run per
panel, the panels are placed on one canvas and merged with the overlap
level solve, and the colour images are made. This pipeline predates the
polish of the merged mosaic and keeps running without it.

Needs PixInsight with a MARS database registered. The gradient correction
is objective (it references real sky), which is this pipeline's reason to
exist beside the GraXpert ones.
"""
from pipelines.framework import calibrated_master, register, stacked_master
from stacks.post_processing.pixinsight import post_process_stack
from stacks.stacking.pixinsight import stack_files

PIPELINE = "PI Master + OSS Mosaic"


def raw_master(stack, config):
    """Calibration masters, WBPP integration, plate solution."""
    return stacked_master(stack, config, stack_files)


def post_processed_master(stack, config):
    """The raw master through PixInsight's post-processing: SPFC and
    MultiscaleGradientCorrection."""
    return calibrated_master(stack, config, raw_master, post_process_stack)


for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master, polish=False)


# Notes
# -----
# The merge (`mosaics.merging.oss.merge_images_oss`) does the two things
# that fix panel seams: pairwise flux equalization in each overlap (the
# bright side scaled to the dim side's mean, clamped to 0.5-2x), and
# distance-transform feathering, so deep-interior pixels dominate and edge
# pixels blend smoothly.
