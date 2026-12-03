"""The Siril pipeline with background extraction switched off for every
master.

Everything else is the same as `hybrid_siril_graxpert_oss_mosaic.py`: the
Gaia gain, the pedestal, the overlap level solve, deconvolution, the colour
images, and the polish of the merged mosaic, which still runs. Each panel's
gradients are left to the flats, the pedestal and the level solve.

Pick per mosaic: with narrowband filters and night-sky flats there may be
little gradient left for GraXpert to find, and on a wall-to-wall nebula it
can take nebula for background (see Notes). This is the smallest pipeline
file: one setting changed, nothing else written.
"""
from pipelines.framework import register
from pipelines.hybrid_siril_graxpert_oss_mosaic import channel, post_processed_master

PIPELINE = "Siril + OSS Mosaic (no per-panel GraXpert)"

for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master,
                                                      channel=channel, panel_graxpert=False)


# Notes
# -----
# Measured 2026-10-23 on the 46 MDW panels of mosaic 9310, 112 overlapping
# pairs: neighbours disagree by 8% of the scene's range in MDW's own pixels,
# 13% after our calibration; the Gaia gains are consistent (0.46-0.59), so
# the rest is per-panel GraXpert taking a different share of Cygnus's
# wall-to-wall H-alpha for "background" in each panel.
#
# Seen the same day: with GraXpert nowhere, 75a1 (our own OIII, SII, RGB,
# whose gradients are as large as their signal) came out murky and paneled,
# while 9310 (MDW masters, already flattened) came out seamless. Neither
# pipeline wins everywhere.
