"""PixInsight stacks, GraXpert flattens, the open-source merge builds the
mosaic.

What it does, stack by stack:

1. PixInsight's WBPP integrates the frames into a master (`stack_files`),
   with bias, dark and flat masters made the same way.
2. The master is plate-solved and calibrated (`post_stack_calibrate`): the
   Gaia gain puts it on the photometric scale, GraXpert removes the
   background gradient, and the sky is pinned to the pedestal.

Then the shared steps (`pipelines.framework`): PixInsight HDR-combines a
filter's stacks into one channel, deconvolution and star separation run per
panel, the panels are placed on one canvas and merged, the merged mosaic is
polished, and the colour images are made.

Needs PixInsight. For the same recipe without it, see
`hybrid_siril_graxpert_oss_mosaic.py`, which stacks with Siril.

To make your own pipeline, copy this file to `~/AstroFlow/pipelines/`, give
it a new name in `PIPELINE`, and change a step.
"""
from pipelines.framework import calibrated_master, register, stacked_master
from stacks.post_processing.graxpert_stack import post_stack_calibrate
from stacks.stacking.pixinsight import stack_files

PIPELINE = "WBPP + GraXpert + OSS Mosaic"


def raw_master(stack, config):
    """Calibration masters, WBPP integration, plate solution."""
    return stacked_master(stack, config, stack_files)


def post_processed_master(stack, config):
    """The raw master with the Gaia gain, GraXpert's background removed and
    the pedestal set."""
    return calibrated_master(stack, config, raw_master, post_stack_calibrate)


for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master)


# Notes
# -----
# Why GraXpert here rather than PixInsight's MultiscaleGradientCorrection
# (measured on the Heart Nebula's OIII stack, 2026-08-14). Edge-vs-interior
# background deviation on the raw WBPP master, and the flux kept above local
# sky in the brightest 1% of pixels:
#
#     raw (no correction)      6.11%    100.0% signal
#     SPFC + MGC               0.90%     91.5%
#     GraXpert only (this)     0.24%     91.6%
#     MGC then GraXpert        0.19%     91.2%
#
# MGC removes 85% of the bowl, GraXpert 96%, at identical signal cost. The
# residual MGC leaves is a symmetric four-sided bowl, a flat-field error that
# a MARS sky reference cannot model; it showed as a violet cast around the
# frame edge, because a ~1% background imbalance is amplified ~17x by an
# autostretch whose black point sits just below sky. What this trades away:
# MGC is objective (it references real sky via MARS), so on a field with a
# genuine large-scale sky gradient it will not confuse nebulosity for
# background; GraXpert is data-driven and could. "MGC then GraXpert"
# measured marginally better still and remains the obvious third option.
# Side benefit: post-processing here takes no PixInsight slot.
#
# `post_stack_calibrate` is ONE node on purpose: the Gaia gain comes before
# the background (it is the only externally ground-truthed step), and solving
# offsets on gain-corrupted panels absorbed (gain error x scene) as false
# per-channel constants, the mosaic chroma quilting (0.14 display units at
# 4x4; 0.0015 with SPFC). A panel SPFC cannot calibrate is refused, not
# merged; the SPFC certificate rides in the sidecar.
