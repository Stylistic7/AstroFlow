"""FITS, the format of everything linear AstroFlow writes.

A product is a tile-compressed FITS in the standard's own convention (FITS
4.0, section 10): an empty primary HDU, then a BINTABLE whose rows are the
image's tiles, quantised and Rice-coded. Quantisation is the lossy step, and
a chosen one (Warren, 2026-12-08: disk is at a premium, and most products are
written once and rarely read). The step is a quarter of each tile's own noise
(`QUANTIZE_LEVEL` 4, cfitsio's high-fidelity default), and with subtractive
dithering the error is uniform noise of at most half a step per pixel —
0.12 sigma — uncorrelated, unbiased, without staircase or banding at any
stretch; the noise rises 0.24 %. DITHER_2 keeps exact zeros exact, which is
what the pipeline's no-data convention needs, and a tile without noise (a
flat's smooth response, a constant) is stored losslessly. Measured on a
calibrated 60 Mpx master: 6.8x smaller, 2 s to write, under a second to read.
Lossless GZIP_2 measured 1.9x on the same master: the low mantissa bits are
noise, and that is the ceiling.

Siril writes its masters the same way (`setcompress 1 -type=rice 4`) and reads
ours; astropy reads both. A tool that reads only a primary HDU — rc-astro,
astrometry.net, PixInsight at its import — gets `plain_copy` at its boundary,
as a zstd TIFF gets a planar one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.io.fits as pyfits
import numpy as np
from astropy.io.fits.hdu.base import BITPIX2DTYPE
from astropy.io.fits.hdu.compressed import DITHER_SEED_CHECKSUM, SUBTRACTIVE_DITHER_2

from file_io.normalize_header import normalize_header
from file_io.types import ImageGeometry

COMPRESSION = "RICE_1"
QUANTIZE_LEVEL = 4
TILE_ROWS = 64

# Cards that describe a FITS container, not the picture: a writer derives its own.
_CONTAINER = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "BZERO", "BSCALE", "XTENSION", "PCOUNT",
              "GCOUNT", "TFIELDS", "TTYPE", "TFORM", "TDIM", "THEAP", "EXTNAME", "ZIMAGE", "ZCMPTYPE",
              "ZBITPIX", "ZNAXIS", "ZTILE", "ZQUANTIZ", "ZSIMPLE", "ZEXTEND", "ZNAME", "ZVAL",
              "ZPCOUNT", "ZGCOUNT", "ZTENSION", "ZHECKSUM", "ZDATASUM", "CHECKSUM", "DATASUM", "END")


def image_hdu(hdul: pyfits.HDUList):
    """The HDU that carries the picture: a product's compressed-image
    extension, or the first HDU with pixels of a plain file."""
    for hdu in hdul:
        if isinstance(hdu, pyfits.CompImageHDU) or hdu.header.get("ZIMAGE") is True:
            return hdu      # the latter: the same extension opened with compression disabled
        if isinstance(hdu, (pyfits.PrimaryHDU, pyfits.ImageHDU)) and hdu.header.get("NAXIS", 0) > 0:
            return hdu
    raise ValueError(f"no image in {hdul.filename()}")


def is_compressed(filename: Path | str) -> bool:
    with pyfits.open(filename, memmap=False, lazy_load_hdus=True) as hdul:
        return isinstance(image_hdu(hdul), pyfits.CompImageHDU)


def read_fits_header(filename: Path | str, debug: bool = False) -> dict:
    with pyfits.open(filename, memmap=False, lazy_load_hdus=True) as hdul:
        header = normalize_header(image_hdu(hdul).header)
    if debug:
        for k, v in header.items():
            print(k, "=", repr(v))
    return header


def scaled_dtype(header) -> np.dtype:
    """The dtype the pixels have once BZERO and BSCALE are applied, as astropy
    applies them: a camera's BITPIX 16 with BZERO 32768 is unsigned 16-bit,
    any other offset or scale makes a float, and no scaling leaves the raw
    type. The raw type alone called every camera frame signed, and signed
    frames are not fingerprinted for their hot pixels (2026-12-08)."""
    bitpix = int(header["BITPIX"])
    bzero, bscale = header.get("BZERO", 0), header.get("BSCALE", 1)
    if bitpix < 0 or (bzero == 0 and bscale == 1):
        return np.dtype(BITPIX2DTYPE[bitpix])
    if bscale == 1:
        if bitpix == 8 and bzero == -128:
            return np.dtype(np.int8)
        if bitpix in (16, 32, 64) and bzero == 1 << (bitpix - 1):
            return np.dtype(f"uint{bitpix}")
    return np.dtype(np.float64 if bitpix > 16 else np.float32)


def read_fits_image_geometry(filename: Path) -> ImageGeometry:
    """From the headers alone: no pixel is read or decompressed."""
    with pyfits.open(filename, memmap=False, lazy_load_hdus=True) as hdul:
        hdu = image_hdu(hdul)
        return ImageGeometry.from_shape_and_dtype(tuple(hdu.shape), scaled_dtype(hdu.header))


def read_fits_image(filename: Path | str) -> np.ndarray:
    with pyfits.open(filename, memmap=False) as hdul:
        return np.asarray(image_hdu(hdul).data)


def update_fits_header(filename: Path, metadata: dict[str, Any]) -> None:
    """Cards onto the image's header, the pixels untouched. The compressed
    extension is opened as the table it is: through astropy's image view an
    update re-encodes the tiles — a second quantisation on every stamp."""
    with pyfits.open(filename, mode="update", disable_image_compression=True) as hdul:
        header = image_hdu(hdul).header
        for k, v in metadata.items():
            header[k] = v


def write_fits_image(dest: Path | str, pixels: np.ndarray, header=None, *, compress: bool = True) -> None:
    """`pixels` (one plane) to `dest`, carrying `header`'s descriptive cards
    (a Header, or keyword -> value; None values are skipped). Quantised and
    tile-compressed (see the module) unless `compress=False`: the plain form
    for a file handed to a tool that reads only a primary HDU."""
    a = np.ascontiguousarray(np.squeeze(np.asarray(pixels)))
    if a.ndim != 2:
        raise ValueError(f"write_fits_image: one image plane expected, got shape {a.shape}")
    kept = descriptive_cards(header)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    if compress:
        image = pyfits.CompImageHDU(
            a, header=kept, compression_type=COMPRESSION, quantize_level=QUANTIZE_LEVEL,
            quantize_method=SUBTRACTIVE_DITHER_2, dither_seed=DITHER_SEED_CHECKSUM,
            tile_shape=(min(TILE_ROWS, a.shape[0]), a.shape[1]))
        hdul = pyfits.HDUList([pyfits.PrimaryHDU(), image])
    else:
        hdul = pyfits.HDUList([pyfits.PrimaryHDU(a, header=kept)])
    hdul.writeto(dest, overwrite=True, output_verify="silentfix")


def plain_copy(src: Path | str, dest: Path | str) -> Path:
    """`dest`: `src`'s image as a plain primary-HDU FITS, every descriptive
    card kept — for a tool that reads only that. A plain `src` is linked or
    copied as it is."""
    src, dest = Path(src), Path(dest)
    if not is_compressed(src):
        from file_io.links import link_or_copy
        link_or_copy(src, dest)
        return dest
    with pyfits.open(src, memmap=False) as hdul:
        hdu = image_hdu(hdul)
        pyfits.PrimaryHDU(np.asarray(hdu.data), header=descriptive_cards(hdu.header)).writeto(
            dest, overwrite=True, output_verify="silentfix")
    return dest


def descriptive_cards(header) -> pyfits.Header:
    """`header` without the cards that describe a container (`_CONTAINER`),
    comments and history; a Header, a mapping, or None."""
    kept = pyfits.Header()
    if header is None:
        return kept
    if not isinstance(header, pyfits.Header):
        header = pyfits.Header({k: v for k, v in dict(header).items() if v is not None})
    for card in header.cards:
        k = card.keyword
        if not k or k in ("COMMENT", "HISTORY") or k.startswith(_CONTAINER):
            continue
        kept.append(card, end=True)
    return kept

