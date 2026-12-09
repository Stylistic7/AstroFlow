"""GraXpert post-processing of a WBPP-stacked master.

The A/B counterpart to `stacks.post_processing.pixinsight.post_process_stack`:
same inputs, same output contract, but gradient correction is done by
**GraXpert** instead of PixInsight's SpectrophotometricFluxCalibration +
MultiscaleGradientCorrection.

WHY, measured on the Heart Nebula's OIII stack (2026-08-14). Edge-vs-interior
background deviation on the raw WBPP master, and flux retained above local sky
in the brightest 1% of pixels:

    variant                    bowl    signal kept
    raw (no correction)       6.11%         100.0%
    SPFC + MGC (pipeline)     0.90%          91.5%
    GraXpert only (this)      0.24%          91.6%
    MGC then GraXpert         0.19%          91.2%

MGC removes 85% of the bowl; GraXpert alone removes 96%, and loses no more
signal doing it. MGC's residual is a symmetric four-sided bowl — a FLAT-FIELD
error, which a MARS *sky* reference cannot model (MARS is 22.7 as/px against
this image's 2.21, from 4 reference frames of total weight 3.52). GraXpert,
being data-driven, fits it directly.

The tradeoff this trades away: MGC is objective — it references real sky — so
on a field with a genuine large-scale sky gradient it will not mistake
nebulosity for background, while a data-driven fit might. The Heart is a poor
test of that (its sky gradient is small), so this pipeline is a deliberate
experiment, not a replacement. See `pipelines/hybrid_graxpert_oss_mosaic.py`.

Settings come from a sweep of GraXpert's full option set on the same image:
smoothing 0.25 was optimal (0.0 → 0.29%, 0.25 → 0.27%, 0.5 → 0.31%,
0.75 → 0.44%, 1.0 → 0.57%); Subtraction and Division were indistinguishable
(0.27% vs 0.28%) at this amplitude, so Subtraction wins for leaving the
pedestal untouched; and AI model 1.0.1 beat 1.0.0 decisively (0.27% vs 0.61%),
so it is PINNED rather than left as "latest".

No PixInsight slot is taken — GraXpert is an external CLI — so these stacks no
longer contend for the 2 PI slots.
"""
import tempfile
from pathlib import Path

import numpy as np
import structlog

from decorators import node
from decisions.settings import ProcessingConfig
from file_io.types import FitsFilePath, Produced
from metadata.classes import ImageMetadata
from stacks.composite_stack import Stack

log = structlog.get_logger()

# Pinned from the 2026-08-14 sweep; see module docstring.
GRAXPERT_SMOOTHING = 0.25
GRAXPERT_CORRECTION = "Subtraction"
GRAXPERT_AI_VERSION = "1.0.1"


def _post_stack_calibrate_narrow(args, kwargs):
    """Cache-key hook: this op depends on `config` only through
    `mock_pixinsight`, `background_pedestal`, and `background_extraction`;
    project the key to that triple and stay independent of unrelated
    config churn."""
    stack, config, master = args
    narrowed = (config.development_settings.mock_pixinsight,
                config.background_pedestal,
                config.background_extraction)
    return (stack, narrowed, master), kwargs


# The photometric gauge (see units.py): calibrated masters are physical
# SPFC band flux scaled by SPFC_REFERENCE_SCALE — an engineering unit,
# DECLARED on every output via PHOTREF (HST keyword pattern; per-band
# PHOTNMGY conversion to genuine SDSS nanomaggies is the follow-up).
from units import SPFC_REFERENCE_SCALE, SpfcScale  # noqa: E402

_SPFC_REFERENCE_SCALE: SpfcScale = SpfcScale(SPFC_REFERENCE_SCALE)

# Fail-fast band for the applied gain. It is NOT a quality filter — it
# catches a UNITS mismatch between the reference and the measured scale.
# 2026-09-11: a rewrite divided the PI-unit reference by this engine's raw
# W m^-2 nm^-1 ratio, yielding gain ~1e-16; 151 masters were multiplied to
# numerically zero and written out as a constant 0.005 pedestal field, and
# nothing downstream noticed. Fourteen orders of magnitude is not a bad
# image, it is a bug — so refuse, never scale.
#
# Measured head-to-head with PixInsight the same day: narrowband gains run
# 0.46-0.90, broadband 0.05-0.09, and L 0.004 (a wide passband collects far
# more signal per unit catalogue flux, so the gauge scales it down hard).
# The floor sits two decades under L — wide enough that a real master never
# trips it, still twelve orders clear of a units error.
_SANE_GAIN = (1e-4, 1e4)

# A master peaking above this is in detector counts, not the [0, 1] pixel
# convention (an AstroFlow or Siril float master tops out near 1).
_COUNTS_ABOVE = 2.0

# Reads the SPFC solution off the live view (PI 1.9.4 publishes it as the
# PCL:SPFC:* properties, NOT the old PSFFLX00 keyword), prints the
# certificate for the sidecar, and applies the gain in-session.
# rescale/truncate stay OFF: the correction must be purely linear, and
# star cores above 1.0 are legitimate in float.
@node(
    display="Post-Processed",
    cache_key_narrow=_post_stack_calibrate_narrow,
    auto_memory=True,
)
def post_stack_calibrate(
    stack: Stack, config: ProcessingConfig, master: ImageMetadata, *, out: FitsFilePath,
) -> Produced:
    """Post-stacking calibration: the stacked master made merge-ready.

    ONE persisted artifact per stack (Stylistic7, 2026-09-01 — no cached copy
    whose only delta is a scalar divide): the pixels that carry no value
    repaired or declared no data (`repair.repair_nodata`, 2026-12-08), Gaia
    gain division (SPFC — the pipeline's only externally ground-truthed step;
    gains BEFORE backgrounds), then GraXpert background extraction (gated by
    `config.background_extraction`), then the sky pinned to the shared
    pedestal.

    TAKES NO PIXINSIGHT SLOT. The SPFC scale is computed by the in-house
    Gaia XP engine (`photometry.harvest.spfc_scale`) rather than by PI's
    SpectrophotometricFluxCalibration, and the gain is a numpy multiply, so
    `WriteAstrometricSolution` (which existed only to hand PI a WCS it
    would accept) is gone too. PI is the cluster's scarce resource — 2
    slots against three PI ops per panel — and this op was queueing behind
    WBPP for one it did not need.

    Output = gain-true, gradient-corrected, pedestal-pinned — and worth
    eyeballing under the Post-Processed tap.

    The SPFC certificate (scale, N stars, sigma, reference gauge) is
    recorded in the output's sidecar. A master SPFC cannot calibrate
    (too few matchable stars — clouds, starvation, bad pointing) is
    REFUSED loudly: something is wrong with it, and known-bad data must
    not merge; quarantine or reshoot.

    The output is FITS, tile-compressed, the master's own descriptive keywords
    carried over (2026-12-08: the linear stage writes FITS; XISF is for the
    nodes that hand a file to PixInsight).

    The output describes itself: its sidecar carries the `analysis` section
    measured on the CALIBRATED pixels (noise, PSF, visibility — what a
    coadd weights by; see `metadata.master_analysis`), NOISE00 is that
    noise, not the integration's, which the gain just rescaled (2026-10-22:
    every calibrated master carried its pre-gain NOISE00, 15x too high on
    an RC71 master, 150x on an FLT156 one), and the `repair` section counts
    the pixels filled and the no-data pixels kept."""
    return calibrate_master(master, stack.filter, f"stack {stack.stable_hash}", config, out,
                            handoff=GRAXPERT_HANDOFF)


# The contract under which GraXpert is handed the image: every pixel inside
# [0, 1], because GraXpert's loader min-max rescales the whole image when one
# pixel sits outside it, and never undoes that (GraXpert 3.2.0a2,
# astroimage.py). Named in both calibrating node bodies so a change to the
# hand-off re-keys every calibration; recorded in the sidecar's certificate.
GRAXPERT_HANDOFF = "unit-interval-1"

# GraXpert must give back the image it was handed, less a smooth background:
# its pixel noise is the input's. A ratio outside this band means it rescaled.
_GRAXPERT_NOISE_BAND = (0.95, 1.05)


def calibrate_master(
    master: ImageMetadata, filter: str, subject: str, config: ProcessingConfig,
    out: FitsFilePath, *, handoff: str = GRAXPERT_HANDOFF,
) -> Produced:
    """`post_stack_calibrate`'s work on any linear master with a plate
    solution — one stack's, or a target channel HDR-combined from several
    (`targets.merging.oss.calibrate_channel`): no-data repair, SPFC gain,
    GraXpert, pedestal. `subject` names the master in errors and logs."""
    if master.plate_solution is None:
        # compute_image_metadata already raises when solve-field fails on
        # a light frame, so a master with no solution here is an upstream
        # bug. Fail loud.
        raise ValueError(
            f"post_stack_calibrate: master {master.filename} has no "
            f"plate_solution; SPFC cannot match catalogue stars without a WCS"
        )

    mock = config.development_settings.mock_pixinsight
    if mock:
        _write_master_like(Path(master.filename), out, None)
        return Produced(out)

    from astropy.io import fits as pyfits
    from astropy.wcs import WCS

    from file_io.generic import read_image
    from photometry.harvest import spfc_scale
    from stacks.post_processing.repair import CONCERN_PX, REPAIR_SECTION, clamp_below_zero, repair_nodata

    image = np.asarray(read_image(Path(master.filename))).astype(np.float32)
    if image.ndim == 3:
        image = image[:, :, 0]
    peak = float(np.nanmax(image))
    if peak > _COUNTS_ABOVE:
        # Detector counts, not the [0, 1] convention SPFC's saturation window
        # and every later step assume (`spfc_scale`'s contract): read the way
        # Siril and PixInsight read a 16-bit camera's frames. The gain below
        # is linear, so only where saturation lands depends on this choice.
        import concerns
        concerns.warn(
            "Pixels in detector counts",
            f"{Path(master.filename).name} peaks at {peak:.6g}, not within 0-1; read as 16-bit "
            "counts (divided by 65535) before flux calibration.", peak=peak)
        image = image / np.float32(65535)
    # Pixels with no value — NaN, or the exact zero Siril's output
    # normalisation leaves on the darkest pixel of every stack — are filled
    # from their neighbours now, before any star is measured; the rotated-in
    # corners of a registered frame stay no data (zero) and are kept out of
    # GraXpert's sight below.
    image, nodata, repair = repair_nodata(image)
    if repair["repaired_px"]:
        log.info("no-data pixels repaired", subject=subject, **repair)
    # Compression dither leaves the pinned darkest pixel a hair below 0; held
    # back to 0, the only edit this step makes to a pixel that carries a value.
    # Pixels above 1 are real and stay: the hand-off below scales them under.
    image, clamped = clamp_below_zero(image, _crop_noise(image))
    repair.update(clamped)
    if repair["repaired_px"] > CONCERN_PX:
        import concerns
        concerns.warn(
            "Repaired pixels",
            f"{Path(master.filename).name}: {repair['repaired_px']} pixels carried no value (NaN "
            f"or exact zero; {repair['repaired_regions']} regions, the largest "
            f"{repair['largest_repaired_px']} px) and were filled from their neighbours before "
            f"calibration.", **{k: repair[k] for k in ("repaired_px", "repaired_regions", "largest_repaired_px")})
    hdr = master.plate_solution.header
    wcs = WCS(pyfits.Header({
        k: v for k, v in hdr.items()
        if isinstance(v, (int, float, str)) and k not in ("COMMENT", "HISTORY")
    }))
    # A master's solution is what every downstream aperture and placement
    # reads; one that cannot place its own stars is a hard failure here,
    # with the geometry named — not a photometric refusal three steps later
    # that reads as "too few stars" (Lion Nebula, 2026-09-20: a quadratic
    # SIP left the right third of the frame 10-20 px off).
    from photometry.harvest import passband_key
    from photometry.solution_check import check_solution
    key = passband_key(filter)
    verdict = check_solution(image, wcs, key) if key else None
    if verdict is not None and not verdict.ok:
        raise ValueError(
            f"post_stack_calibrate: the plate solution of {master.filename} "
            f"({subject}, filter {filter}) does not place the "
            f"stars: {verdict}. REFUSING to calibrate against apertures that miss "
            f"their stars — re-solve the master (a stale or under-fitted SIP)."
        )
    try:
        scale, n_stars, sigma = spfc_scale(image, wcs, filter=filter)
    except ValueError as e:
        raise ValueError(
            f"post_stack_calibrate: too few calibratable stars on "
            f"{subject} filter {filter} ({master.filename}). "
            f"REFUSING to pass uncalibrated data downstream — quarantine or "
            f"reshoot this panel."
        ) from e
    gain = float(_SPFC_REFERENCE_SCALE) / scale
    if not _SANE_GAIN[0] <= gain <= _SANE_GAIN[1]:
        raise ValueError(
            f"post_stack_calibrate: gain {gain:.3e} is outside the sane band "
            f"{_SANE_GAIN} (scale={scale:.6g}, reference="
            f"{float(_SPFC_REFERENCE_SCALE):.6g}, filter={filter}, "
            f"{master.filename}). A gain this far from 1 means the reference "
            f"and the measured scale are in DIFFERENT UNITS, not that the "
            f"image is unusual. REFUSING to scale pixels by it."
        )
    cert = {"scale": scale, "n_stars": n_stars, "sigma": sigma,
            "reference": float(_SPFC_REFERENCE_SCALE), "engine": "astroflow-xp",
            "handoff": handoff}

    with tempfile.TemporaryDirectory(prefix="post_stack_calibrate_") as td:
        gain_true = image * np.float32(gain)
        del image

        corrected = None
        if config.background_extraction:
            from graxpert_cli import run_background_extraction
            gx_in = Path(td) / "in.fits"
            gx_out = Path(td) / "corrected.fits"
            # GraXpert reads a zero region as the darkest sky there is and
            # bends its model towards it, so the no-data corners go in as
            # median sky and come back out as zero below.
            for_graxpert = gain_true
            if nodata.any():
                for_graxpert = np.where(nodata, np.median(gain_true[~nodata]), gain_true)
            # A saturated core, or any master pixel a flat or gain correction
            # lifted past 1, would make GraXpert rescale the whole image: it is
            # handed the image scaled into [0, 1] and its result is scaled up
            # again — exact, the correction being a subtraction.
            gx_scale = max(1.0, float(np.nanmax(for_graxpert)))
            if gx_scale > 1.0:
                for_graxpert = for_graxpert / np.float32(gx_scale)
            _write_master_like(Path(master.filename), gx_in, for_graxpert, compress=False)   # GraXpert reads a primary HDU
            del for_graxpert
            run_background_extraction(
                gx_in, gx_out,
                smoothing=GRAXPERT_SMOOTHING,
                correction=GRAXPERT_CORRECTION,
                ai_version=GRAXPERT_AI_VERSION,
            )
            corrected = np.asarray(read_image(gx_out)).astype(np.float32)
            # GraXpert may emit an (H, W, 1) cube for a mono master —
            # flatten so the buffer matches the master it goes back into.
            if corrected.ndim == 3 and corrected.shape[2] == 1:
                corrected = corrected[:, :, 0]
            if gx_scale > 1.0:
                corrected *= np.float32(gx_scale)
            ratio = _crop_noise(corrected) / max(_crop_noise(gain_true), 1e-30)
            if not _GRAXPERT_NOISE_BAND[0] <= ratio <= _GRAXPERT_NOISE_BAND[1]:
                raise ValueError(
                    f"post_stack_calibrate: GraXpert returned {subject} filter {filter} "
                    f"({master.filename}) with its pixel noise scaled by {ratio:.3f}; a background "
                    f"subtraction leaves the noise alone, so GraXpert rescaled the image. "
                    f"REFUSING to ship a master whose gain is not the certificate's.")

        shipped = corrected if corrected is not None else gain_true
        if not np.isfinite(shipped).all():
            raise ValueError(
                f"post_stack_calibrate: GraXpert returned non-finite pixels for "
                f"{subject} filter {filter} ({master.filename}).")
        shipped[nodata] = 0

        # Measured on the pixels that ship (the pedestal below is a constant).
        from metadata.master_analysis import measure_master, pixel_arcsec_of
        analysis = measure_master(
            shipped,
            stable_hash=str(master.stable_hash), filter=str(filter),
            integration_s=master.master_integration_s, pixel_arcsec=pixel_arcsec_of(hdr),
        )
        # Equalize the sky to the shared pedestal — adjacent mosaic panels
        # must land on the same baseline or the seam shows. Every pixel that
        # carries data moves, sub-zero sky included; the no-data corners
        # stay exact zero.
        from stacks.post_processing.background_pedestal import apply_background_pedestal
        valid = ~nodata
        shipped[valid] = apply_background_pedestal(
            shipped[valid], target=config.background_pedestal, mask_zeros=False)
        del gain_true, corrected
        _write_master_like(Path(master.filename), out, shipped)

    log.info("post_stack_calibrate complete", subject=subject, filter=filter,
             gain=cert["reference"] / cert["scale"], n_stars=cert["n_stars"])
    # PHOTREF declares the gauge on the artifact itself: pixels are physical
    # SPFC band flux scaled by it, so any consumer can convert onward.
    return Produced(out, header={"PHOTREF": float(_SPFC_REFERENCE_SCALE),
                                 "NOISE00": analysis["noise_px"], "NOISEEST": "robust high-pass (AstroFlow)"},
                    sections={"spfc_calibration": cert, "analysis": analysis,
                              REPAIR_SECTION: repair})


def _crop_noise(image: np.ndarray) -> float:
    """The pixel noise of `image`, read off its central crop with the
    estimator the `analysis` section uses (`metadata.visibility._noise`)."""
    from metadata.master_analysis import NOISE_CROP
    from metadata.visibility import _noise
    h, w = image.shape
    crop = image[max(0, h // 2 - NOISE_CROP // 2):h // 2 + NOISE_CROP // 2,
                 max(0, w // 2 - NOISE_CROP // 2):w // 2 + NOISE_CROP // 2]
    return _noise(np.where(np.isfinite(crop), crop, np.nan))


# The master's WCS cards stay behind: the output's solution comes from the
# pipeline (`inherit_plate_solution`, or the plate-solve node), never from the
# master's header. Container cards are the FITS writer's business.
_FITS_WCS = ("CTYPE", "CRPIX", "CRVAL", "CDELT", "CUNIT", "CD1_", "CD2_", "PC1_", "PC2_",
             "A_", "B_", "AP_", "BP_", "LONPOLE", "LATPOLE", "EQUINOX", "RADESYS", "WCSAXES",
             "PLTSOLVD", "IMAGEW", "IMAGEH")


def _write_master_like(source: Path, dest: Path, pixels: "np.ndarray | None", *, compress: bool = True) -> None:
    """Write `dest` as a FITS master carrying `source`'s descriptive keywords
    — `source` being a FITS master such as Siril's, or an XISF one from
    PixInsight or a shared folder — with `pixels` swapped in. `pixels=None`
    (mock mode) carries the source's own pixels through. Tile-compressed, as
    every product is, unless the file is for a tool that reads a primary HDU
    only (`compress=False`)."""
    from astropy.io import fits

    from file_io.fits_file_io import image_hdu, write_fits_image

    if source.suffix.lower() == ".xisf":
        from file_io.conversion import convert_xisf_to_fits
        with tempfile.TemporaryDirectory(prefix="xisf_master_") as td:
            as_fits = Path(td) / "master.fits"
            convert_xisf_to_fits(source, as_fits)
            _write_master_like(as_fits, dest, pixels, compress=compress)
        return

    with fits.open(source, memmap=False) as hdul:
        hdu = image_hdu(hdul)
        header = hdu.header.copy()
        shape = tuple(int(n) for n in hdu.shape if n != 1)
        if pixels is None:
            pixels = np.asarray(hdu.data, np.float32).squeeze()
    if tuple(pixels.shape) != shape:
        # A shape change would silently corrupt the WCS, so refuse rather
        # than write a master whose astrometry no longer matches its pixels.
        raise ValueError(
            f"GraXpert changed the image shape: {shape} -> {pixels.shape}; refusing to write {dest}")
    kept = fits.Header()
    for card in header.cards:
        if card.keyword and card.keyword not in ("COMMENT", "HISTORY") and not card.keyword.startswith(_FITS_WCS):
            kept.append(card, end=True)
    write_fits_image(dest, pixels, kept, compress=compress)
