"""One stack's master and one target's channels, all in PixInsight; no
mosaic.

What it does, stack by stack: WBPP integrates the frames (`stack_files`),
the master is plate-solved and post-processed in PixInsight
(`post_process_stack`: WriteAstrometricSolution, the Gaia gain, Multiscale
GradientCorrection). For a target, PixInsight HDR-combines a filter's stacks
into one channel master.

This is the reference the mosaic pipelines grew from. For mosaics use
`hybrid_pi_oss_mosaic.py`, which adds the open-source merge and the colour
images on top of these two steps.
"""
from astroflow.pipeline import pipeline
from pipelines.framework import calibrated_master, channels_for_target, stacked_master
from stacks.composite_stack import Stack
from stacks.post_processing.pixinsight import post_process_stack
from stacks.stacking.pixinsight import stack_files
from targets.types import Target

PIPELINE = "PixInsight Master"


def raw_master(stack, config):
    """Calibration masters, WBPP integration, plate solution."""
    return stacked_master(stack, config, stack_files)


def post_processed_master(stack, config):
    """The raw master through PixInsight's post-processing."""
    return calibrated_master(stack, config, raw_master, post_process_stack)


@pipeline(PIPELINE, processes=Stack)
def for_stack(stack, config):
    """One stack's post-processed master."""
    return post_processed_master(stack, config)


@pipeline(PIPELINE, processes=Target)
def for_target(target, config):
    """Per-filter channel masters for one target."""
    return channels_for_target(target, config, post_processed_master)
