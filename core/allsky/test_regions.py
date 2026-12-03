"""The region module against the reducer it wraps: pure, no Ray.

    PYTHONPATH=. pytest --noconftest allsky/test_regions.py
"""
import numpy as np
import pytest

from allsky import reduce as rd
from allsky import regions as rg
from allsky.test_reduce import _write_master


def test_region_tiles_are_one_nested_run_and_region_of_inverts():
    tiles = rg.region_tiles(37, 6)
    assert len(tiles) == 4 ** (6 - rg.REGION_ORDER)
    assert tiles[0] == 37 << (2 * (6 - rg.REGION_ORDER)) and np.all(np.diff(tiles) == 1)
    assert {rg.region_of(6, int(t)) for t in tiles} == {37}
    assert len(rg.region_tiles(5, rg.REGION_ORDER)) == 1


def test_tile_centres_of_match_the_reducer_for_the_whole_sphere():
    order = 5
    npix = np.arange(12 << (2 * order))
    assert np.allclose(rg.tile_centres_of(order, npix), rd.tile_centres(order))
    some = np.array([3, 1000, 12287])
    assert np.allclose(rg.tile_centres_of(order, some), rd.tile_centres(order)[some])


def test_regions_touched_holds_the_centre_and_not_the_far_sky():
    regions = rg.regions_touched(10.0, 20.0, 0.5)
    import astropy.units as u
    import cdshealpix as cds
    from astropy.coordinates import SkyCoord
    c = SkyCoord(10.0 * u.deg, 20.0 * u.deg)
    home = int(cds.lonlat_to_healpix(c.ra, c.dec, rg.REGION_ORDER)[0])
    far = int(cds.lonlat_to_healpix(SkyCoord(190.0 * u.deg, -20.0 * u.deg).ra,
                                    SkyCoord(190.0 * u.deg, -20.0 * u.deg).dec, rg.REGION_ORDER)[0])
    assert home in regions and far not in regions
    assert 1 <= len(regions) <= 9


def test_a_master_reduces_through_its_region_with_a_pyramid(tmp_path):
    # 7″ pixels ask for order 6: two pyramid levels above the region's order 4.
    scale, value, sky = 7.0, 40.0, 100.0
    _write_master(tmp_path / "a.fits", 10.0, 20.0, value, scale_arcsec=scale, sigma=0.5, sky=sky,
                  fwhm_arcsec=2 * scale, seed=1)
    m = rd.open_master(tmp_path / "a.fits")
    order = rg.order_for_region([m])
    assert order == 6 == rd.order_for(scale, rd.TILE_WIDTH)
    lon, lat = rd.lonlat_of(np.asarray(m.centre))
    regions = rg.regions_touched(float(lon), float(lat), m.radius_deg)
    tiles, psf = {}, {}
    for region in regions:
        t, p = rg.coadd_region_tiles(region, order, [m])
        tiles.update(t); psf.update(p)
    finest = [k for k in tiles if k[0] == "mean" and k[1] == order]
    assert finest, "the master must land in at least one finest tile"
    # The flat field comes back at its surface brightness, per arcsec².
    covered = np.concatenate([tiles[k][np.isfinite(tiles[k])] for k in finest])
    assert covered.size > 1000
    assert abs(np.median(covered) - (value + sky) / scale ** 2) < 0.02 * (value + sky) / scale ** 2
    assert all(abs(f - 2 * scale) < 0.5 * scale for f in psf.values())
    # Every finest tile has its parents down to the region, and a parent is
    # the mean of its children where they are covered.
    for name in rd.PLANES:
        for k in range(order - 1, rg.REGION_ORDER - 1, -1):
            parents = {key for key in tiles if key[0] == name and key[1] == k}
            assert parents, f"{name} has no level {k}"
    (_, _, npix) = finest[0]
    parent = tiles[("mean", order - 1, npix >> 2)]
    half = rd.TILE_WIDTH // 2
    i = npix & 3
    quadrant = parent[((i >> 1) & 1) * half:((i >> 1) & 1) * half + half, (i & 1) * half:(i & 1) * half + half]
    expected = rd._degrade(tiles[("mean", order, npix)].astype(np.float32))
    both = np.isfinite(quadrant) & np.isfinite(expected)
    assert both.any() and np.allclose(quadrant[both], expected[both], rtol=1e-5)
    # Noise is half width in its dtype, the count is an integer plane.
    noise = tiles[("noise", order, npix)]
    assert noise.shape == (half, half) and noise.dtype == np.float32
    assert tiles[("count", order, npix)].dtype == np.uint16 and tiles[("count", order, npix)].max() == 1


def test_region_file_round_trips_every_tile_and_lists_them(tmp_path):
    scale = 7.0
    _write_master(tmp_path / "a.fits", 10.0, 20.0, 40.0, scale_arcsec=scale, sigma=0.5, fwhm_arcsec=14.0)
    m = rd.open_master(tmp_path / "a.fits")
    lon, lat = rd.lonlat_of(np.asarray(m.centre))
    region = rg.regions_touched(float(lon), float(lat), m.radius_deg)[0]
    for region in rg.regions_touched(float(lon), float(lat), m.radius_deg):
        tiles, psf = rg.coadd_region_tiles(region, 6, [m])
        if tiles:
            break
    assert tiles
    path = tmp_path / "region.fits"
    rg.write_region(path, region, 6, tiles, psf, cards={"FILTER": "H"})
    assert set(rg.region_contents(path)) == set(tiles)
    for key, data in tiles.items():
        back = rg.read_region_tile(path, *key)
        assert back is not None and back.shape == data.shape
        assert np.array_equal(np.nan_to_num(back), np.nan_to_num(data.astype(np.float32)))
    assert rg.read_region_tile(path, "mean", 6, 1) is None
    from astropy.io import fits
    with fits.open(path) as hdul:
        assert hdul[0].header["FILTER"] == "H" and hdul[0].header["TORDER"] == 6
        assert hdul[0].data.shape == (rg.THUMBNAIL, rg.THUMBNAIL) and np.isfinite(hdul[0].data).all()
        assert hdul["INDEX"].data.shape[0] == len(tiles)
        mean_hdu = next(h for h in hdul[2:] if h.header["PLANE"] == "mean" and h.header["ORDER"] == 6)
        assert mean_hdu.header["PSFFWHM"] == pytest.approx(psf[mean_hdu.header["NPIX"]])


def test_masters_touching_excludes_the_far_master(tmp_path):
    _write_master(tmp_path / "near.fits", 10.0, 20.0, 1.0, scale_arcsec=7.0, fwhm_arcsec=14.0)
    _write_master(tmp_path / "far.fits", 190.0, -20.0, 1.0, scale_arcsec=7.0, fwhm_arcsec=14.0)
    near, far = rd.open_master(tmp_path / "near.fits"), rd.open_master(tmp_path / "far.fits")
    lon, lat = rd.lonlat_of(np.asarray(near.centre))
    region = rg.regions_touched(float(lon), float(lat), near.radius_deg)[0]
    npix = int(rg.region_tiles(region, 6)[0])
    touching = rg.masters_touching([near, far], 6, npix, rd.TILE_WIDTH)
    assert far not in touching


def test_hdu_offsets_agree_with_astropy_and_are_kept_per_file(tmp_path):
    scale = 7.0
    _write_master(tmp_path / "a.fits", 10.0, 20.0, 40.0, scale_arcsec=scale, sigma=0.5, fwhm_arcsec=14.0)
    m = rd.open_master(tmp_path / "a.fits")
    lon, lat = rd.lonlat_of(np.asarray(m.centre))
    for region in rg.regions_touched(float(lon), float(lat), m.radius_deg):
        tiles, psf = rg.coadd_region_tiles(region, 6, [m])
        if tiles:
            break
    path = tmp_path / "region.fits"
    rg.write_region(path, region, 6, tiles, psf)
    offsets = rg._hdu_offsets(path)
    from astropy.io import fits
    with fits.open(path) as hdul:
        named = [h for h in hdul if h.name and h.name != "PRIMARY"]
        assert len(offsets) == len(named) == len(tiles) + 1       # every tile and the INDEX table
        for h in named:
            offset, shape, bitpix, bzero, bscale = offsets[h.name]
            assert offset == h.fileinfo()["datLoc"]
            assert bitpix == h.header["BITPIX"] and shape == tuple(h.header[f"NAXIS{i}"] for i in range(h.header["NAXIS"], 0, -1))
        count = next(h for h in named if h.header.get("PLANE") == "count")
        assert offsets[count.name][2:] == (16, 32768.0, 1.0)         # uint16 stored as int16 + BZERO
    assert rg._hdu_offsets(path) is offsets                          # the same file is not walked again
    rg.write_region(path, region, 6, tiles, psf, cards={"FILTER": "O"})   # a rewritten file is
    assert rg._hdu_offsets(path) is not offsets
