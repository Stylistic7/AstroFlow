"""The Siril pipeline with the mosaic merged by proper coaddition, and the
shared masters that overlap it coadded in, whatever telescope made them.

The stacks, the calibration and the channels are the Siril + GraXpert
pipeline's, cache hit for cache hit; only the mosaic differs. Each panel is
weighted by its depth and matched by its point-spread function in the
Fourier-space coadd of Zackay & Ofek (the all-sky reducer's), so a deep
panel adds depth, a sharp one adds detail, and the stars do not show a
seam where a 2-arcsecond rig meets a 4-arcsecond one. Deconvolution is not
run before the coadd: a coadd wants the PSF it was given.

The mosaic stays your own panels, so this pipeline sits in the dropdown
beside the feathered one on the same mosaic page: an A/B of the two
merges, and of your panels alone against your panels with the shared ones
(the MDW survey over Cygnus, say). The extra panels are the foreign
targets overlapping the mosaic (Observing the Folders page's shared
folders); edit `_admitted_foreign` in the framework to admit differently.
"""
from mosaics.merging.coadd import ProperCoadd
from pipelines.framework import register
from pipelines.hybrid_siril_graxpert_oss_mosaic import channel, post_processed_master

PIPELINE = "Siril + GraXpert + Proper Coadd"

for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master, channel=channel,
                                                      merge=ProperCoadd(), admits_foreign=True)
