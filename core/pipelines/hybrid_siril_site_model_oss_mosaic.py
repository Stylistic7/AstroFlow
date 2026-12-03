"""The Siril pipeline with each frame's predicted sky glow subtracted before
stacking, and no GraXpert.

What differs from `hybrid_siril_graxpert_oss_mosaic.py`: before Siril
registers and stacks a frame, the frame's own predicted sky glow is taken
out — the site's light pollution and, with the Moon up, scattered moonlight
(`glow_models` hands the integration the models for the stack's frames).
The masters come out of the integration already gradient-free, so
post-processing applies the Gaia gain and the pedestal only
(`panel_graxpert=False`).

The models are fitted from the library's own frames (Observing Sites in the
menu). A frame from a site without a model, or stating no site, is stacked
as it is.
"""
from pipelines.framework import calibrated_master, oss_channel, register, stacked_master
from stacks.post_processing.graxpert_stack import post_stack_calibrate
from stacks.stacking.siril import glow_models, integrate_with_siril

PIPELINE = "Siril + Site Model + OSS Mosaic"


def raw_master(stack, config):
    """Calibration masters, Siril integration with the glow taken out of
    each frame, plate solution."""
    return stacked_master(stack, config, integrate_with_siril,
                          *glow_models(stack, config.get_site_models()))


def post_processed_master(stack, config):
    """The raw master with the Gaia gain and the pedestal; no background
    extraction, the glow is already gone."""
    return calibrated_master(stack, config, raw_master, post_stack_calibrate)


channel = oss_channel(raw_master, post_processed_master)

for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master,
                                                      channel=channel, panel_graxpert=False)


# Notes
# -----
# Measured 2026-11-02 against the MDW H-alpha survey on the 24 75a1 panels it
# covers: a data-driven background extraction on a nebula-rich master takes
# the nebula for background (GraXpert left 3.2x the gradient on panel b98d);
# the site model, fitted from the library's own subframes, left 0.81 of the
# uncorrected gradient on the median panel (GraXpert 0.94) and 0.70 on the
# moonlit-heavy ones once the Moon was modelled.
