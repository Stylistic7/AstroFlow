"""A finished picture with free tools only: Siril stacks, GraXpert flattens,
the open-source merge builds the mosaic, and that is all.

It is `hybrid_siril_graxpert_oss_mosaic.py` without the three steps that need
the RC Astro tools: no deconvolution, no star separation, no denoising. The
panels are merged with their stars in them, and the colour images are made
from the merged channels as they are.

Needs nothing but what AstroFlow installs, and Siril. Use it to see a result
on a machine without RC Astro, or in a sharing folder whose members do not
all own it. The stars come out fatter and the faint background noisier than
the full pipeline's; a finish's stars slider has nothing to work on.
"""
from pipelines.framework import register
from pipelines.hybrid_siril_graxpert_oss_mosaic import channel, post_processed_master

PIPELINE = "Quick Look (free tools only)"

for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master,
                                                      channel=channel, rc_astro=False)
