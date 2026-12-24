"""The proper-coadd scopes on the Ray test context, with real placement:
two panels of one sky, ours at 2"/px with a 4" PSF and a survey's at
3.15"/px with an 8" PSF, the survey's edge inside our field. Both scopes
run through the graph runtime. The coadd has one star where both panels saw
one, the PSF the header predicts, a star's flux as injected on either side
of the survey's edge, the deeper noise where both cover, and one nebula
level across the survey's edge."""
import math
from pathlib import Path

import numpy as np
import ray
from astropy.io import fits
from astropy.wcs import WCS
from frozendict import frozendict
from spherical_geometry.polygon import SingleSphericalPolygon

from allsky.coadd import coadd_fwhm_cells, psf_sigma_cells, transfer_shape
from attributes.astrometric_attributes import healpix_cells_from_poly
from context import context
from decisions.settings import ProcessingConfig
from dependency_graph import run_graph
from file_io.sidecar import get_section
from file_io.tiff_file_io import read_tiff_header, read_tiff_image
from mosaics.identification import mosaic_from_targets
from mosaics.merging import coadd
from mosaics.placement.astroflow import place_image
from mosaics.placement.panel_io import read_placed_panel
from mosaics.viewbox_measured import compute_viewbox_measured
from stacks.types import StackHash
from targets.types import Target, TargetHash
from testing.shared_masters import solved_master_metadata
from units import ArcsecondsPerPixel, Degrees, Radians

RA, DEC = 100.0, 20.0
PEDESTAL = 0.005
FWHM = 2 * math.sqrt(2 * math.log(2))
OWN = dict(scale=2.0, nx=900, ny=600, fwhm=4.0, noise=1e-4, ra=RA, dec=DEC)
SURVEY = dict(scale=3.15, nx=500, ny=500, fwhm=8.0, noise=2e-4, ra=RA + 0.2 / math.cos(math.radians(DEC)), dec=DEC)
# (RA offset in arcmin, Dec offset in arcmin, flux): west of the survey's edge (at about +1'), and east of it
STARS = [(-10, 4, 0.08), (-8, -5, 0.05), (-5, 0, 0.1), (5, 3, 0.1), (8, -4, 0.06), (11, 5, 0.08), (3, -7, 0.04)]


def _sky(ra, dec):
    """Nebula surface brightness per square arcsecond: a broad blob."""
    d2 = ((ra - RA) * math.cos(math.radians(DEC)) * 60) ** 2 + ((dec - DEC) * 60) ** 2
    return 0.001 * np.exp(-d2 / (2 * 4.0 ** 2))


def _bare(node):
    f = node._function
    while hasattr(f, "__wrapped__"):
        f = f.__wrapped__
    return f


def _panel(path: Path, spec: dict, stable_hash: str, rng, stars: bool):
    """A starless (nebula + noise on the pedestal) or stars-only panel in
    flux-calibrated counts per pixel, with its ImageMetadata."""
    meta = solved_master_metadata(path, ra=spec["ra"], dec=spec["dec"], scale=spec["scale"], nx=spec["nx"], ny=spec["ny"],
                                  filter="H", call_hash=stable_hash, stable_hash=stable_hash)
    wcs = WCS(meta.plate_solution.header)
    y, x = np.mgrid[:spec["ny"], :spec["nx"]].astype(float)
    ra, dec = wcs.all_pix2world(x, y, 0)
    if stars:
        img = np.zeros((spec["ny"], spec["nx"]))
        sigma = spec["fwhm"] / FWHM / spec["scale"]
        for dra, ddec, flux in STARS:
            sx, sy = wcs.all_world2pix(RA + dra / 60 / math.cos(math.radians(DEC)), DEC + ddec / 60, 0)
            img += flux / (2 * np.pi * sigma ** 2) * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * sigma ** 2))
    else:
        img = PEDESTAL + _sky(ra, dec) * spec["scale"] ** 2 + rng.normal(0, spec["noise"], (spec["ny"], spec["nx"]))
    fits.writeto(path, img.astype(np.float32), header=fits.Header(meta.plate_solution.header), overwrite=True)
    return meta


def _target(meta, name: str) -> Target:
    footprint = SingleSphericalPolygon.from_wcs(fits.Header(meta.plate_solution.header))
    sol = meta.plate_solution
    return Target(name=name, stable_hash=TargetHash(name), content_hash=name, oldest_date=meta.header["DATE-OBS"],
                  newest_date=meta.header["DATE-OBS"], stack_ids=(StackHash(name + "-s"),), center=sol.center,
                  stable_center=sol.center, image_scale=ArcsecondsPerPixel(float(sol.image_scale)),
                  rotation_angle=Radians(0.0), footprint=footprint, healpix_cells=healpix_cells_from_poly(footprint),
                  projected_footprints=frozendict(), sensor=(meta.width_pixels, meta.height_pixels))


def _canvas_xy(viewbox, dra, ddec):
    x, y = viewbox.projection.project(math.radians(RA + dra / 60 / math.cos(math.radians(DEC))), math.radians(DEC + ddec / 60))
    return (x - viewbox.x_min) / viewbox.resolution, (y - viewbox.y_min) / viewbox.resolution


def _peak_near(img, x, y, r=3):
    r0, c0 = int(round(y)), int(round(x))
    box = img[max(0, r0 - r):r0 + r + 1, max(0, c0 - r):c0 + r + 1]
    if box.size == 0:
        return None
    i = np.unravel_index(np.argmax(box), box.shape)
    return max(0, r0 - r) + i[0], max(0, c0 - r) + i[1], float(box.max())


def _orientation(img, viewbox):
    """How canvas (x, y) from the projection maps onto the stored image:
    the brightest star settles it, and every other star must agree."""
    H, W = img.shape
    dra, ddec, _ = max(STARS, key=lambda s: s[2])
    x, y = _canvas_xy(viewbox, dra, ddec)
    for name, fn in {"xy": lambda x, y: (x, y), "flip-x": lambda x, y: (W - 1 - x, y),
                     "flip-y": lambda x, y: (x, H - 1 - y), "flip-xy": lambda x, y: (W - 1 - x, H - 1 - y)}.items():
        px, py = fn(x, y)
        hit = _peak_near(img, px, py)
        if hit and hit[2] > 0.01:
            return fn
    raise AssertionError("the brightest star is nowhere near its projected position")


def _on_canvas(path, shape):
    arr, (x0, y0), _ = read_placed_panel(path)
    out = np.zeros(shape, np.float32)
    out[y0:y0 + arr.shape[0], x0:x0 + arr.shape[1]] = arr
    return out


def _psf_image(spectra, n=64):
    """The coadd PSF of `spectra`, √s, as an n × n image centred at (n/2, n/2)."""
    return np.fft.fftshift(np.fft.irfft2(np.sqrt(transfer_shape(spectra, n)), s=(n, n)))


def _moments(img, r, c, half=7):
    box = img[r - half:r + half + 1, c - half:c + half + 1].astype(float)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    total = box.sum()
    sx2 = (box * xx ** 2).sum() / total - ((box * xx).sum() / total) ** 2
    sy2 = (box * yy ** 2).sum() / total - ((box * yy).sum() / total) ** 2
    return total, FWHM * math.sqrt(max(sx2 + sy2, 1e-12) / 2)


def test_two_scales_coadd_on_the_canvas(test_context, tmp_path):
    rng = np.random.default_rng(7)
    own_sl = _panel(tmp_path / "own_sl.fits", OWN, "0wn5tarless00000", rng, stars=False)
    sur_sl = _panel(tmp_path / "sur_sl.fits", SURVEY, "5urvey5tarless00", rng, stars=False)
    own_st = _panel(tmp_path / "own_st.fits", OWN, "0wn5tars00000000", rng, stars=True)
    sur_st = _panel(tmp_path / "sur_st.fits", SURVEY, "5urvey5tars00000", rng, stars=True)
    own_t, sur_t = _target(own_sl, "own"), _target(sur_sl, "survey")
    mosaic = mosaic_from_targets([own_t.stable_hash], {own_t.stable_hash: own_t})
    viewbox = _bare(compute_viewbox_measured)("Master", True, (own_sl.content_hash,), own_sl)
    cell = math.degrees(viewbox.resolution) * 3600
    assert abs(cell - OWN["scale"]) < 0.01
    s = context.settings
    config = ProcessingConfig(calibration_stacks={}, development_settings=s.development_settings,
                              min_frames_in_stack=s.clustering_settings.min_frames_in_stack)
    widths = (coadd.PsfWidth(fwhm_arcsec=OWN["fwhm"], pixel_arcsec=OWN["scale"], content_hash="w0wn" * 4),
              coadd.PsfWidth(fwhm_arcsec=SURVEY["fwhm"], pixel_arcsec=SURVEY["scale"], content_hash="w5ur" * 4))
    targets = (own_t, sur_t)

    run_graph(ray.get(coadd.coadd_scope.remote(mosaic, "H", viewbox, config, targets, own_sl, sur_sl, *widths)))
    run_graph(ray.get(coadd.coadd_stars_scope.remote(mosaic, "H", viewbox, config, targets, own_sl, sur_sl, own_st, sur_st, *widths)))
    (starless_path,) = Path(context.output_dir, "proper_coadd_images").glob("*.tiff")
    (stars_path,) = Path(context.output_dir, "proper_coadd_stars").glob("*.tiff")
    starless, stars = read_tiff_image(starless_path), read_tiff_image(stars_path)
    header, section = read_tiff_header(starless_path), get_section(starless_path, "coadd")

    # The record: each panel's gain and the PSF of the coadd of both.
    gains = [p["gain"] for p in section["panels"]]                  # in the panels' order: ours, the survey's
    assert gains[0] == 1.0 and abs(gains[1] - (OWN["scale"] / SURVEY["scale"]) ** 2) < 1e-3
    sigmas = [psf_sigma_cells(w.fwhm_arcsec, w.pixel_arcsec, cell) for w in widths]
    weights = [p["weight"] for p in section["panels"]]
    predicted = coadd_fwhm_cells(list(zip(weights, sigmas))) * cell
    assert abs(header["PSFFWHM"] - predicted) < 1e-3 and abs(section["psf_fwhm_arcsec"] - predicted) < 1e-3
    assert OWN["fwhm"] < predicted < SURVEY["fwhm"]

    # The nebula: one level across the survey's edge, against the truth placed
    # the same way; where ours alone covers, the coadd IS our placed panel.
    truth_meta = solved_master_metadata(tmp_path / "truth.fits", ra=RA, dec=DEC, scale=OWN["scale"], nx=OWN["nx"], ny=OWN["ny"],
                                        filter="H", call_hash="truth00000000000", stable_hash="truth00000000000")
    wcs = WCS(truth_meta.plate_solution.header)
    y, x = np.mgrid[:OWN["ny"], :OWN["nx"]].astype(float)
    ra, dec = wcs.all_pix2world(x, y, 0)
    fits.writeto(tmp_path / "truth.fits", (PEDESTAL + _sky(ra, dec) * OWN["scale"] ** 2).astype(np.float32),
                 header=fits.Header(truth_meta.plate_solution.header), overwrite=True)
    _bare(place_image)(mosaic, own_t, "H", viewbox, config, truth_meta, out=tmp_path / "truth_placed.tiff")
    truth = _on_canvas(tmp_path / "truth_placed.tiff", starless.shape)
    placed = [_on_canvas(p, starless.shape) for p in Path(context.output_dir, "place_image").glob("*.tiff")]
    own_placed = next(a for a in placed if (a > 0).sum() > 0.8 * a.size and a[a > 0].mean() > 0.004)   # ours, starless
    sur_placed = next(a for a in placed if (a > 0).sum() < 0.8 * a.size and a[a > 0].mean() > 0.004)   # the survey's
    own_cov, sur_cov = own_placed > 0, sur_placed > 0
    H, W = starless.shape
    cols = np.flatnonzero(sur_cov[H // 2])
    edge = cols[0] if cols[0] > 0 else cols[-1]                     # the survey's edge inside our field
    band = np.zeros(starless.shape, bool)
    band[H // 2 - 60:H // 2 + 60, max(0, edge - 200):edge + 200] = True
    away = np.abs(np.arange(W)[None, :] - edge) > 40
    alone, both_cover, across = band & own_cov & ~sur_cov & away, band & own_cov & sur_cov & away, band & own_cov & ~away
    assert alone.sum() > 5000 and both_cover.sum() > 5000 and across.sum() > 5000
    diff = starless - truth
    levels = [float(np.mean(diff[r])) for r in (alone, both_cover, across)]
    assert max(levels) - min(levels) < 3e-5, levels                 # one level, whichever side of the survey's edge
    assert abs(levels[0]) < 5e-4                                     # on the pedestal (lower-quantile sky)
    ours = starless - own_placed
    assert np.std(ours[alone]) < 2e-6, "where ours alone covers, the coadd is our placed panel"
    assert np.std(diff[both_cover]) < 0.9 * np.std((own_placed - truth)[alone]), "where both cover, deeper than ours"

    # The stars: one per injected star, at its place, with its flux, and its width.
    orient = _orientation(stars, viewbox)
    for dra, ddec, flux in STARS:
        px, py = orient(*_canvas_xy(viewbox, dra, ddec))
        hit = _peak_near(stars, px, py, r=2)
        assert hit and hit[2] > 0.3 * flux / (2 * np.pi * (OWN["fwhm"] / FWHM / cell) ** 2), (dra, ddec, hit)
        total, width = _moments(stars, hit[0], hit[1])
        assert abs(total - flux) < 0.1 * flux, (dra, ddec, total, flux)
        # The star's width, by the same second-moment measure in the same box,
        # against the PSF the maths predicts there: the coadd's where both
        # panels cover (a sharp core on broad wings), ours alone elsewhere.
        spectra = list(zip(weights, sigmas)) if sur_cov[hit[0], hit[1]] else [(1.0, sigmas[0])]
        expected = _moments(_psf_image(spectra), 32, 32)[1]
        assert abs(width - expected) < 0.2 * expected, (dra, ddec, width, expected)
    assert np.all(stars >= 0)
