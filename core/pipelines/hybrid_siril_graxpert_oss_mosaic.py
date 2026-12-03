"""Siril stacks, GraXpert flattens, the open-source merge builds the mosaic:
everything open source.

What it does, stack by stack:

1. Siril integrates the frames into a master (`integrate_with_siril`), with
   bias, dark and flat masters made the same way.
2. The master is plate-solved and calibrated (`post_stack_calibrate`): the
   Gaia gain puts it on the photometric scale, GraXpert removes the
   background gradient, and the sky is pinned to the pedestal.

A filter shot as several stacks (different exposures, say) is HDR-combined
from the RAW masters, longest exposure first, and calibrated once as a
whole (`oss_channel`). Then the shared steps (`pipelines.framework`):
deconvolution and star separation per panel, placement on one canvas, the
merge, the polish of the merged mosaic, and the colour images.

Needs nothing but what AstroFlow installs: Siril, GraXpert and the solver.

To make your own pipeline, copy this file to `~/AstroFlow/pipelines/`, give
it a new name in `PIPELINE`, and change a step. `hybrid_siril_oss_mosaic.py`
is the smallest example: the same pipeline with one switch flipped.
"""
from pipelines.framework import calibrated_master, oss_channel, register, stacked_master
from stacks.post_processing.graxpert_stack import post_stack_calibrate
from stacks.stacking.siril import integrate_with_siril

PIPELINE = "Siril + GraXpert + OSS Mosaic"


def raw_master(stack, config):
    """Calibration masters, Siril integration, plate solution."""
    return stacked_master(stack, config, integrate_with_siril)


def post_processed_master(stack, config):
    """The raw master with the Gaia gain, GraXpert's background removed and
    the pedestal set."""
    return calibrated_master(stack, config, raw_master, post_stack_calibrate)


channel = oss_channel(raw_master, post_processed_master)

for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master, channel=channel)


# Notes
# -----
# Measured 2026-10-08 on panel 6 OIII, 45 subs, uncalibrated: Siril
# integrated in 26 s on an idle machine, where WBPP took 12.5 min with the
# app running. After GraXpert, Siril's master revealed more of the field at
# >= 3 sigma (21.0% vs 19.9%), with stars slightly larger (2.19 px vs
# 1.98 px FWHM). Local normalisation made no visible difference after
# GraXpert. The stacking recipe is `stacks.stacking.siril.STACK_OPTIONS`.
#
# The HDR combination works on the raw masters rather than the calibrated
# ones (decided 2026-11-02): calibrating once after combining is exact,
# while the sum of per-master corrections is exact only for an unweighted
# mean, and Siril weights by FWHM.
