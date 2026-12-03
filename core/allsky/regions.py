"""Regions of the all-sky image: the sky, one order-4 cell at a time.

The all-sky image is reduced region by region. A region is one HEALPix cell
of order REGION_ORDER (3,072 over the sphere, about 3.7° on a side); a
region's node writes every tile of that cell -- at the order the finest
master reaching it asks for, the region's own pyramid down to REGION_ORDER
included -- into ONE FITS file, an extension per (plane, order, tile). The
reducer (`allsky.reduce`) does the arithmetic. This module decides which
tiles a region holds and which masters reach them, and writes and reads the
file. One file per region is a product the graph can key, sweep and version
like any master, and a master's pixels are read by the few regions its
footprint touches, not once per tile.

The planes are the reducer's: `mean` (flux per arcsec², the coadd's PSF width
in its PSFFWHM card), `noise` (1/√Ω, at half width), `count` (masters per
cell). A tile no master covers is simply absent; the viewer falls back to
the finest coarser tile, so regions of different orders sit side by side.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from astropy.io import fits

from allsky import reduce as rd
from allsky.healpix_faces import compact_bits

REGION_ORDER = 4
SELECT_MARGIN_DEG = 0.1      # a master reaches a region if its footprint comes this close: the tile reach, with room
THUMBNAIL = 64               # the primary HDU: the region's order-REGION_ORDER mean tile, this wide


def region_of(order: int, npix: int) -> int:
    """The region (order-REGION_ORDER cell) a tile of `order` lies in."""
    return npix >> (2 * (order - REGION_ORDER))


def region_tiles(region: int, order: int) -> np.ndarray:
    """The tiles of `order` inside `region`, in NESTED order: one contiguous run."""
    span = 1 << (2 * (order - REGION_ORDER))
    return np.arange(region * span, (region + 1) * span, dtype=np.int64)


def regions_touched(lon_deg: float, lat_deg: float, radius_deg: float) -> tuple[int, ...]:
    """The regions a master reaches: every order-REGION_ORDER cell that meets
    the cone about its centre of its radius plus SELECT_MARGIN_DEG. Decided
    from the footprint alone, at trace time, without opening the file."""
    import astropy.units as u
    import cdshealpix as cds
    ipix, _, _ = cds.cone_search(lon_deg * u.deg, lat_deg * u.deg, (radius_deg + SELECT_MARGIN_DEG) * u.deg,
                                 REGION_ORDER, flat=True)
    return tuple(sorted(int(p) for p in np.unique(ipix)))


def tile_centres_of(order: int, npix: np.ndarray) -> np.ndarray:
    """Unit vectors (len(npix), 3) of the centres of the given tiles: the
    reducer's `tile_centres`, for a few tiles instead of the whole sphere."""
    n = 1 << order
    npix = np.asarray(npix, dtype=np.uint64)
    face = (npix >> np.uint64(2 * order)).astype(np.int64)
    within = npix & np.uint64((1 << (2 * order)) - 1)
    tx = compact_bits(within).astype(np.float64)
    ty = compact_bits(within >> np.uint64(1)).astype(np.float64)
    return rd.vec_from_xyf(face, (tx + 0.5) / n, (ty + 0.5) / n)


def tile_reach_deg(order: int, width: int) -> float:
    """How far a tile with its margin reaches from its centre: the reducer's
    rule (a side and a half, for the polar caps' stretched cells)."""
    return 1.5 * (1 + 2 * rd.MARGIN / width) * np.degrees(np.sqrt(4 * np.pi / 12) / (1 << order))


def masters_touching(masters: list, order: int, npix: int, width: int) -> list:
    """The masters whose footprint can reach the tile, by centre and radius."""
    centre = tile_centres_of(order, np.array([npix]))[0]
    reach = tile_reach_deg(order, width)
    return [m for m in masters
            if float(centre @ np.asarray(m.centre)) >= np.cos(np.radians(m.radius_deg + reach))]


def order_for_region(masters: list, width: int = rd.TILE_WIDTH) -> int:
    """The tile order of a region: the finest master's, never coarser than
    the region itself."""
    return max(REGION_ORDER, rd.order_for(min(m.pixel_arcsec for m in masters), width))


def coadd_region_tiles(region: int, order: int, masters: list, width: int = rd.TILE_WIDTH,
                       ) -> tuple[dict[tuple[str, int, int], np.ndarray], dict[int, float]]:
    """Every tile of the region some master covers, as the reducer makes
    them, then the region's pyramid down to REGION_ORDER. Returns the tiles
    by (plane, order, npix) in the planes' dtypes and widths, and the
    coadd's PSF FWHM in arcsec per finest tile."""
    tiles: dict[tuple[str, int, int], np.ndarray] = {}
    psf: dict[int, float] = {}
    for npix in region_tiles(region, order).tolist():
        covering = masters_touching(masters, order, npix, width)
        if not covering:
            continue
        reduced = rd.reduce_tile(order, npix, covering, width)
        if reduced is None:
            continue
        planes, fwhm = reduced
        psf[npix] = fwhm
        for name, raster in planes.items():
            if rd.PLANES[name][1]:
                raster = rd._degrade(raster)
            tiles[(name, order, npix)] = rd.as_tile(name, raster)
    for child_order in range(order, REGION_ORDER, -1):
        _parents(tiles, child_order, region, width)
    return tiles, psf


def _parents(tiles: dict, child_order: int, region: int, width: int) -> None:
    """One pyramid level: each parent in the region is its four children
    averaged 2 × 2 (plain means of valid cells: the area mean on HEALPix's
    equal-area grid), per plane; a parent with no child is absent."""
    for name in rd.PLANES:
        w = rd.tree_width(name, width)
        half = w // 2
        for parent in region_tiles(region, child_order - 1).tolist():
            raster = np.full((w, w), np.nan, np.float32)
            found = False
            for i in range(4):
                child = tiles.get((name, child_order, 4 * parent + i))
                if child is None:
                    continue
                found = True
                x0, y0 = (i & 1) * half, ((i >> 1) & 1) * half
                values = child.astype(np.float32)
                if name == "count":
                    values[child == 0] = np.nan
                raster[y0:y0 + half, x0:x0 + half] = rd._degrade(values)
            if found:
                tiles[(name, child_order - 1, parent)] = rd.as_tile(name, raster)


# --- the file: one region, every tile an extension

def _extname(name: str, order: int, npix: int) -> str:
    return f"{name.upper()}/{order}/{npix}"


def write_region(path: Path, region: int, order: int, tiles: dict, psf: dict[int, float],
                 cards: dict | None = None) -> None:
    """The region's FITS: a primary HDU holding the cards and, as its image,
    the region's own order-REGION_ORDER mean tile reduced to THUMBNAIL wide
    (the node's picture on the graph page), an INDEX table of every tile,
    then one extension per tile."""
    primary = fits.PrimaryHDU(_thumbnail(tiles.get(("mean", REGION_ORDER, region))))
    primary.header["REGION"] = region
    primary.header["RORDER"] = (REGION_ORDER, "HEALPix order of the region cell")
    primary.header["TORDER"] = (order, "HEALPix order of the finest tiles")
    primary.header["NTILES"] = len(tiles)
    for k, v in (cards or {}).items():
        primary.header[k] = v
    keys = sorted(tiles)
    index = fits.BinTableHDU.from_columns([
        fits.Column(name="PLANE", format="8A", array=np.array([k[0] for k in keys], dtype="S8")),
        fits.Column(name="ORDER", format="I", array=np.array([k[1] for k in keys], np.int16)),
        fits.Column(name="NPIX", format="K", array=np.array([k[2] for k in keys], np.int64)),
    ], name="INDEX")
    hdus = [primary, index]
    for (name, k, npix), data in sorted(tiles.items()):
        hdu = fits.ImageHDU(data, name=_extname(name, k, npix))
        hdu.header["PLANE"], hdu.header["ORDER"], hdu.header["NPIX"] = name, k, npix
        if name == "mean" and k == order and npix in psf:
            hdu.header["PSFFWHM"] = (float(psf[npix]), "coadd PSF FWHM, arcsec")
        hdus.append(hdu)
    fits.HDUList(hdus).writeto(path, overwrite=True)


def _thumbnail(mean_tile) -> np.ndarray:
    if mean_tile is None:
        return np.zeros((THUMBNAIL, THUMBNAIL), np.float32)
    raster = np.asarray(mean_tile, np.float32)
    while raster.shape[0] > THUMBNAIL:
        raster = rd._degrade(raster)
    return np.nan_to_num(raster)


def region_contents(path: Path) -> list[tuple[str, int, int]]:
    """Every (plane, order, npix) the file holds, from its INDEX table."""
    with fits.open(path, memmap=False) as hdul:
        t = hdul["INDEX"].data
        return [(str(p, "ascii") if isinstance(p, bytes) else str(p), int(o), int(n))
                for p, o, n in zip(t["PLANE"], t["ORDER"], t["NPIX"])]


def region_header(path: Path) -> dict:
    """The primary header's cards: REGION, RORDER, TORDER, NTILES and the writer's."""
    return dict(fits.getheader(path))


_BLOCK = 2880                                    # the FITS record: headers and data are padded to it
_DTYPES = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
_offsets: dict[tuple[str, int, int], dict[str, tuple[int, tuple[int, ...], int, float, float]]] = {}
_offsets_lock = threading.Lock()


def _card_value(card: str) -> str:
    """The value of a card, a quoted string unquoted, a comment dropped."""
    v = card[10:].lstrip()
    if v.startswith("'"):
        return v[1:v.index("'", 1)].rstrip()
    return v.split("/")[0].strip()


def _hdu_offsets(path: Path) -> dict[str, tuple[int, tuple[int, ...], int, float, float]]:
    """Every named extension of the file: (data offset, shape, BITPIX, BZERO,
    BSCALE), from one pass over its headers, kept until the file changes.
    astropy finds an extension by name by walking every header through its
    card parser, 2.7 s on a region of 800 tiles and the same again for the
    next tile; this walk reads the eight cards it needs."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _offsets_lock:
        found = _offsets.get(key)
    if found is not None:
        return found
    found = {}
    with open(path, "rb") as f:
        pos = 0
        while pos < st.st_size:
            f.seek(pos)
            cards: dict[str, str] = {}
            while "END" not in cards:
                block = f.read(_BLOCK)
                if len(block) < _BLOCK:
                    raise ValueError(f"{path}: header at byte {pos} runs past the end of the file")
                for i in range(0, _BLOCK, 80):
                    card = block[i:i + 80].decode("ascii")
                    name = card[:8].strip()
                    if name == "END":
                        cards["END"] = ""
                        break
                    if card[8:10] == "= ":
                        cards[name] = _card_value(card)
            data = f.tell()
            bitpix, naxis = int(cards["BITPIX"]), int(cards["NAXIS"])
            shape = tuple(int(cards[f"NAXIS{i}"]) for i in range(naxis, 0, -1))
            cells = int(np.prod(shape)) if naxis else 0
            span = abs(bitpix) // 8 * int(cards.get("GCOUNT", 1)) * (int(cards.get("PCOUNT", 0)) + cells)
            if cards.get("EXTNAME"):
                found[cards["EXTNAME"].upper()] = (data, shape, bitpix, float(cards.get("BZERO", 0.0)), float(cards.get("BSCALE", 1.0)))
            pos = data + -(-span // _BLOCK) * _BLOCK
    with _offsets_lock:
        _offsets[key] = found
    return found


def read_region_tile(path: Path, name: str, order: int, npix: int) -> np.ndarray | None:
    """One tile as float32 (count included), or None when the file has none:
    the extension's bytes read at their offset (_hdu_offsets), scaled as the
    count plane is stored (uint16 as int16 + BZERO)."""
    entry = _hdu_offsets(path).get(_extname(name, order, npix).upper())
    if entry is None:
        return None
    offset, shape, bitpix, bzero, bscale = entry
    with open(path, "rb") as f:
        f.seek(offset)
        buf = f.read(int(np.prod(shape)) * abs(bitpix) // 8)
    raw = np.frombuffer(buf, _DTYPES[bitpix]).reshape(shape).astype(np.float32)
    return raw if bzero == 0.0 and bscale == 1.0 else raw * np.float32(bscale) + np.float32(bzero)
