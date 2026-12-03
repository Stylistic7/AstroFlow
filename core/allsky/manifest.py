"""A filter's all-sky manifest: written once per publish, read by the viewer
and served as a HiPS.

The manifest is a FITS: a primary HDU with the filter's cards and a strip
of the twelve order-0 tiles for a picture, a REGIONS table (region cell,
tile order, region file, content hash), and the global pyramid -- the
orders below REGION_ORDER, built here from the regions' coarsest tiles.
Every finer tile stays in its region's file (`allsky.regions`).

`ManifestMap` is what `allsky.maps` builds a `SkyMap` over: `tile`,
`existing`, `properties`, as a HiPS tree or a packed plane offers them. The
same object answers the HiPS facade (`web_server/backend/sky.py`): a
standard tree over HTTP -- `properties`, `Norder<k>/Dir<d>/Npix<n>.fits`,
`Moc.fits`, `Norder3/Allsky.fits` -- rendered from the products on request,
so Aladin opens the sky by URL and nothing is written twice.
"""
from __future__ import annotations

import datetime
import io
from pathlib import Path

import numpy as np
from astropy.io import fits

from allsky import reduce as rd
from allsky import regions as rg
from allsky.hips import DIR_SPAN

ALLSKY_TILE = 64              # Norder3/Allsky.fits: the 768 order-3 tiles at this width, 27 per row
ALLSKY_COLUMNS = 27


# --- writing

def write_manifest(out: Path, filter: str, sky_id: str, regions: list[tuple[Path, str]]) -> dict:
    """The manifest over `regions` (region file, content hash), leaving out a
    region written with no tiles. Returns the summary the publish node files
    in its sidecar."""
    rows, tiles, masters = [], {}, {}
    for path, content_hash in regions:
        header = rg.region_header(path)
        if int(header["NTILES"]) == 0:
            continue
        region, order = int(header["REGION"]), int(header["TORDER"])
        rows.append((region, order, str(path), content_hash))
        for name in rd.PLANES:
            tile = rg.read_region_tile(path, name, rg.REGION_ORDER, region)
            if tile is not None:
                tiles[(name, rg.REGION_ORDER, region)] = rd.as_tile(name, tile)
        from file_io.sidecar import get_section
        for rec in (get_section(path, "sky_region") or {}).get("masters", []):
            masters.setdefault(rec["id"], rec)
    for child_order in range(rg.REGION_ORDER, 0, -1):
        _global_parents(tiles, child_order)
    rows.sort()
    finest = max((o for _, o, *_ in rows), default=rg.REGION_ORDER)
    primary = fits.PrimaryHDU(_strip(tiles))
    primary.header["FILTER"] = filter
    primary.header["SKY"] = sky_id
    primary.header["RORDER"] = (rg.REGION_ORDER, "HEALPix order of a region")
    primary.header["TORDER"] = (finest, "the finest tile order of any region")
    primary.header["NREGION"] = len(rows)
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="REGION", format="K", array=np.array([r[0] for r in rows], np.int64)),
        fits.Column(name="ORDER", format="I", array=np.array([r[1] for r in rows], np.int16)),
        fits.Column(name="PATH", format="512A", array=np.array([r[2] for r in rows], dtype="S512")),
        fits.Column(name="HASH", format="16A", array=np.array([r[3] for r in rows], dtype="S16")),
    ], name="REGIONS")
    hdus = [primary, table]
    for (name, k, npix), data in sorted(tiles.items()):
        if k < rg.REGION_ORDER:
            hdu = fits.ImageHDU(data, name=rg._extname(name, k, npix))
            hdu.header["PLANE"], hdu.header["ORDER"], hdu.header["NPIX"] = name, k, npix
            hdus.append(hdu)
    fits.HDUList(hdus).writeto(out, overwrite=True)
    return {"filter": filter, "regions": len(rows), "finest_order": finest,
            "masters": sorted(masters.values(), key=lambda r: r["id"])}


def _global_parents(tiles: dict, child_order: int) -> None:
    """One level of the global pyramid over whatever children exist."""
    for name in rd.PLANES:
        w = rd.tree_width(name, rd.TILE_WIDTH)
        half = w // 2
        children = {k[2] for k in tiles if k[0] == name and k[1] == child_order}
        for parent in sorted({c >> 2 for c in children}):
            raster = np.full((w, w), np.nan, np.float32)
            for i in range(4):
                child = tiles.get((name, child_order, 4 * parent + i))
                if child is None:
                    continue
                values = child.astype(np.float32)
                if name == "count":
                    values[child == 0] = np.nan
                x0, y0 = (i & 1) * half, ((i >> 1) & 1) * half
                raster[y0:y0 + half, x0:x0 + half] = rd._degrade(values)
            tiles[(name, child_order - 1, parent)] = rd.as_tile(name, raster)


def _strip(tiles: dict) -> np.ndarray:
    """The twelve order-0 mean tiles side by side, each THUMBNAIL wide."""
    strip = np.zeros((rg.THUMBNAIL, 12 * rg.THUMBNAIL), np.float32)
    for face in range(12):
        tile = tiles.get(("mean", 0, face))
        if tile is not None:
            strip[:, face * rg.THUMBNAIL:(face + 1) * rg.THUMBNAIL] = rg._thumbnail(tile)
    return strip


# --- reading

def manifest_size(path: Path) -> tuple[int, int]:
    """The finest tile order and the number of regions, from the primary
    header alone: what a listing needs, without the map's measuring step."""
    header = fits.getheader(path)
    return int(header["TORDER"]), int(header["NREGION"])


class ManifestMap:
    """The tile source over a manifest: `tile`, `existing`, `properties`, as
    `allsky.hips._measured` wants them. Region files are opened on demand;
    their indices are read once."""
    remote = False

    def __init__(self, path: Path):
        self.path = Path(path)
        with fits.open(self.path, memmap=False) as hdul:
            self.header = dict(hdul[0].header)
            t = hdul["REGIONS"].data
            self.regions = {int(r): (int(o), Path(_text(p))) for r, o, p in zip(t["REGION"], t["ORDER"], t["PATH"])}
            self._coarse = {(h.header["PLANE"], int(h.header["ORDER"]), int(h.header["NPIX"])): np.asarray(h.data, np.float32)
                            for h in hdul[2:]}
        self.filter = self.header.get("FILTER", "")
        self.max_order = int(self.header.get("TORDER", rg.REGION_ORDER))
        self._contents: dict[int, set[tuple[str, int, int]]] = {}

    @property
    def properties(self) -> dict:
        return {"hips_order": str(self.max_order), "hips_tile_width": str(rd.TILE_WIDTH),
                "hips_frame": "equatorial"}

    def _index(self, region: int) -> set[tuple[str, int, int]]:
        if region not in self._contents:
            self._contents[region] = set(rg.region_contents(self.regions[region][1]))
        return self._contents[region]

    def existing(self, order: int, name: str = "mean") -> list[int]:
        """The tiles of `order` any region holds, in NESTED order."""
        if order < rg.REGION_ORDER:
            return sorted(k[2] for k in self._coarse if k[0] == name and k[1] == order)
        out = []
        for region, (region_order, _) in self.regions.items():
            if region_order >= order:
                out.extend(k[2] for k in self._index(region) if k[0] == name and k[1] == order)
        return sorted(out)

    def tile(self, order: int, npix: int, name: str = "mean") -> np.ndarray | None:
        """A plane's tile, or None where no region covers it."""
        if order < rg.REGION_ORDER:
            return self._coarse.get((name, order, npix))
        entry = self.regions.get(rg.region_of(order, npix))
        if entry is None or entry[0] < order:
            return None
        return rg.read_region_tile(entry[1], name, order, npix)


def _text(v) -> str:
    return v.decode("ascii").strip() if isinstance(v, bytes) else str(v).strip()


# --- the HiPS facade's pieces

def hips_properties(m: ManifestMap, name: str, mtime: float, stats: dict | None = None) -> str:
    """The `properties` file of the sky as a HiPS 1.4 tree (IVOA), the
    mandatory keys and the ones a client uses to open at the right place."""
    finest = m.existing(m.max_order)
    centre = _initial_view(m, finest)
    cell_deg = rd.CELL_ARCSEC_NSIDE1 / (rd.TILE_WIDTH << m.max_order) / 3600
    when = datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    props = {
        "creator_did": f"ivo://astroflow/P/{name}",
        "obs_title": f"AstroFlow all-sky image, {m.filter}",
        "obs_collection": "AstroFlow",
        "dataproduct_type": "image",
        "dataproduct_subtype": "live",
        "hips_version": "1.4",
        "hips_release_date": when,
        "hips_creation_date": when,
        "hips_builder": "AstroFlow",
        "hips_status": "public master unclonable",
        "hips_tile_format": "fits",
        "hips_order": str(m.max_order),
        "hips_order_min": "0",
        "hips_tile_width": str(rd.TILE_WIDTH),
        "hips_frame": "equatorial",
        "hips_pixel_bitpix": "-32",
        "hips_pixel_scale": f"{cell_deg:.3e}",
        "hips_initial_ra": f"{centre[0]:.5f}",
        "hips_initial_dec": f"{centre[1]:.5f}",
        "hips_initial_fov": f"{centre[2]:.3f}",
        "moc_sky_fraction": f"{len(finest) / (12 << (2 * m.max_order)):.3e}",
    }
    if stats:
        lo, hi = stats.get("p1", stats.get("skyMedian", 0.0)), stats.get("p999", stats.get("max", 1.0))
        props["hips_pixel_cut"] = f"{lo:.4g} {hi:.4g}"
        props["hips_data_range"] = f"{stats.get('min', lo):.4g} {stats.get('max', hi):.4g}"
    return "".join(f"{k:<24}= {v}\n" for k, v in props.items())


def _initial_view(m: ManifestMap, finest: list[int]) -> tuple[float, float, float]:
    """Where a client opens: the mean direction of the covered finest tiles
    and a field a few regions wide; the whole sky when nothing is covered."""
    if not finest:
        return 0.0, 0.0, 180.0
    sample = np.asarray(finest)[:: max(1, len(finest) // 500)]
    vec = rg.tile_centres_of(m.max_order, sample).mean(axis=0)
    lon, lat = rd.lonlat_of(vec / np.linalg.norm(vec))
    return float(lon), float(lat), 10.0


def hips_tile_fits(raster: np.ndarray, order: int, npix: int) -> bytes:
    """A tile in HiPS orientation (the reader's `raster_from_tile` is
    `rot90(tile, 3)`, so the writer turns the other way), BITPIX -32."""
    hdu = fits.PrimaryHDU(np.rot90(np.asarray(raster, np.float32), 1))
    hdu.header["ORDER"], hdu.header["NPIX"] = order, npix
    buf = io.BytesIO()
    hdu.writeto(buf)
    return buf.getvalue()


def hips_tile_path(order: int, npix: int) -> str:
    return f"Norder{order}/Dir{npix // DIR_SPAN * DIR_SPAN}/Npix{npix}.fits"


def moc_fits(m: ManifestMap) -> bytes:
    """The coverage as a MOC: the covered finest tiles as NUNIQ cells."""
    order = m.max_order
    uniq = np.array([4 * (4 ** order) + n for n in m.existing(order)], np.int64)
    hdu = fits.BinTableHDU.from_columns([fits.Column(name="UNIQ", format="K", array=uniq)])
    hdu.header["PIXTYPE"] = "HEALPIX"
    hdu.header["ORDERING"] = "NUNIQ"
    hdu.header["COORDSYS"] = "C"
    hdu.header["MOCORDER"] = order
    hdu.header["MOCTOOL"] = "AstroFlow"
    buf = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(buf)
    return buf.getvalue()


def allsky_fits(m: ManifestMap) -> bytes:
    """`Norder3/Allsky.fits`: the 768 order-3 tiles at ALLSKY_TILE width,
    ALLSKY_COLUMNS per row, in HiPS orientation; the client's overview."""
    n = 12 << 6
    rows = -(-n // ALLSKY_COLUMNS)
    sheet = np.full((rows * ALLSKY_TILE, ALLSKY_COLUMNS * ALLSKY_TILE), np.nan, np.float32)
    for npix in range(n):
        tile = m.tile(3, npix)
        if tile is None:
            continue
        small = np.asarray(tile, np.float32)
        while small.shape[0] > ALLSKY_TILE:
            small = rd._degrade(small)
        r, c = divmod(npix, ALLSKY_COLUMNS)
        sheet[r * ALLSKY_TILE:(r + 1) * ALLSKY_TILE, c * ALLSKY_TILE:(c + 1) * ALLSKY_TILE] = np.rot90(small, 1)
    buf = io.BytesIO()
    fits.PrimaryHDU(sheet).writeto(buf)
    return buf.getvalue()
