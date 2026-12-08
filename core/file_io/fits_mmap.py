"""Serve FITS masters straight from the file, as `xisf_mmap` serves XISF.

A Siril master is 61 Mpx of float32 after a header of 2880-byte blocks: raw,
uncompressed, contiguous, big-endian. The tile route memory-maps the data
block and byte-swaps as it cuts a tile (`pyvips.Image.byteswap`, lazy per
region): measured 0.2 ms for a native tile and 40 ms for the coarsest zoom
level from the page cache, 28 and 270 ms from a cold SSD. Until 2026-12-03
every FITS display tap carried a tiled TIFF pyramid for this — 1,266 of them,
272 GB, more than the masters they displayed. See `file_io/mapped_image`.

A tile-compressed product (`file_io.fits_file_io`, 2026-12-08) has no raw
block to map: `open_vips` decompresses it into memory once, and the page cache
keeps a bounded number of those open (`previews.pyramid_pages`).
"""
from __future__ import annotations

import os
from pathlib import Path

BLOCK = 2880
_CARDS = ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "BZERO", "BSCALE")


def _header(path: Path) -> tuple[dict, int] | None:
    """The primary header's cards worth having and the data block's offset,
    read block by block until END; None for anything that is not a FITS."""
    cards: dict = {}
    with open(path, "rb") as f:
        blocks = 0
        while True:
            block = f.read(BLOCK)
            if len(block) < BLOCK or (blocks == 0 and not block.startswith(b"SIMPLE  =")):
                return None
            blocks += 1
            for i in range(0, BLOCK, 80):
                card = block[i:i + 80]
                key = card[:8].strip().decode("ascii", "replace")
                if key == "END":
                    return cards, blocks * BLOCK
                if key in _CARDS and card[8:10] == b"= ":
                    cards[key] = card[10:].split(b"/", 1)[0].strip().decode("ascii", "replace")
            if blocks > 64:
                return None


def _describe(path: Path) -> dict | None:
    h = _header(path)
    if h is None:
        return None
    cards, offset = h
    try:
        naxis = int(cards.get("NAXIS", 0))
        shape = [int(cards[f"NAXIS{i}"]) for i in range(1, naxis + 1)]
        return {"bitpix": int(cards.get("BITPIX", 0)), "shape": shape, "offset": offset,
                "bzero": float(cards.get("BZERO", 0.0)), "bscale": float(cards.get("BSCALE", 1.0))}
    except (KeyError, ValueError):
        return None


def can_mmap(path: Path | str) -> bool:
    """Whether the data block is raw float32 the mapping may reinterpret:
    BITPIX -32, one plane, no scaling, and the bytes all there. Anything else
    goes through astropy — a scaled or integer block read as floats would be
    plausible garbage, not an error."""
    p = Path(path)
    m = _describe(p)
    if m is None or m["bitpix"] != -32 or m["bzero"] != 0.0 or m["bscale"] != 1.0:
        return False
    shape = [n for n in m["shape"] if n != 1] if len(m["shape"]) == 3 else m["shape"]
    if len(shape) != 2:
        return False
    w, h = shape
    return os.path.getsize(p) >= m["offset"] + w * h * 4


def open_vips(path: Path | str):
    """`(vips_image, keepalive)` for a FITS master. The keepalive must outlive
    the image: `new_from_memory` neither copies nor owns the buffer."""
    import numpy as np
    import pyvips

    p = Path(path)
    if can_mmap(p):
        m = _describe(p)
        w, h = [n for n in m["shape"] if n != 1] if len(m["shape"]) == 3 else m["shape"]
        buf = np.memmap(os.fspath(p), dtype=">f4", mode="r", offset=m["offset"], shape=(h, w))
        img = pyvips.Image.new_from_memory(buf, w, h, 1, "float").byteswap()
        return img, buf

    from astropy.io import fits
    arr = np.ascontiguousarray(np.squeeze(fits.getdata(os.fspath(p))), dtype="float32")
    h, w = arr.shape
    return pyvips.Image.new_from_memory(arr, w, h, 1, "float"), arr
