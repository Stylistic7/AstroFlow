"""Mosaic-level merging: `oss.merge_images_oss` blends the placed panels of one
filter into a mosaic channel, `polish` finishes the blend and `level_solve`
solves the per-panel levels. `place_image` takes PANEL_COUNT from here.
"""
from mosaics.merging.oss import PANEL_COUNT  # noqa: F401
