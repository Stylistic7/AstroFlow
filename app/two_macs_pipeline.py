"""The pipeline of app/two_macs.sh: a mosaic on Macs with none of the
programs a user installs (PixInsight, Siril, RC Astro).

The frames are stacked by AstroFlow's own stacker and the master gets its
Gaia gain and the pedestal, measured for real, so it is a master the share
gate lends. Background extraction and the polish are off. The star tools are
passed through by the test install itself (ASTROFLOW_MOCK_TOOLS), and that
setting is undone here for the calibration, which would otherwise be passed
through with them.

A test fixture, not a pipeline to make pictures with: app/two_macs.sh copies
it to `~/AstroFlow/pipelines/` on both Macs.
"""
import dataclasses

from metadata.master_analysis import analyze_master
from metadata.solve_nodes import plate_solve_image
from pipelines.framework import calibrated_master, oss_channel, register
from stacks.post_processing.graxpert_stack import post_stack_calibrate
from stacks.stacking.oss import calibration_masters_on_disk, stack_files_oss

PIPELINE = "Two Macs (test)"


def raw_master(stack, config):
    """Calibration masters, AstroFlow's own integration, plate solution."""
    master = plate_solve_image(stack_files_oss(
        stack, config, _after=calibration_masters_on_disk(stack, config)))
    analyze_master(master)
    return master


def measured(stack, config, raw):
    """The Gaia gain and the pedestal, with nothing passed through."""
    real = dataclasses.replace(config.development_settings, mock_pixinsight=False)
    return post_stack_calibrate(stack, dataclasses.replace(config, development_settings=real), raw)


def post_processed_master(stack, config):
    return calibrated_master(stack, config, raw_master, measured)


channel = oss_channel(raw_master, post_processed_master)

for_stack, for_target, for_mosaic, for_sky = register(
    PIPELINE, post_processed_master, channel=channel, panel_graxpert=False, polish=False)
