"""Products the tile server reads straight from the file: no stored pyramid.

XISF since 2026-08-17 (`xisf_mmap`), FITS since 2026-12-03 (`fits_mmap`): the
pixel block is mapped and shrunk per zoom level on request, which measured
faster than reading a pyramid page off disk and costs no disk and no build
time. Everything that asks "does this product serve without a pyramid?" asks
here, so the two formats cannot drift apart.
"""
from __future__ import annotations

from pathlib import Path

from file_io.xisf_mmap import pyramid_levels  # noqa: F401  (the zoom range, shared by both formats)

_SUFFIXES = (".xisf", ".fits", ".fit")


def serves_from_file(path) -> bool:
    return str(path).lower().endswith(_SUFFIXES)


def open_vips(path):
    """`(vips_image, keepalive)` for a mapped product; the caller keeps the
    second element alive as long as it uses the first."""
    if str(path).lower().endswith(".xisf"):
        from file_io.xisf_mmap import open_vips as opener
    else:
        from file_io.fits_mmap import open_vips as opener
    return opener(path)
