"""Run Russ Croman's rc-astro CLI (BlurXTerminator / StarXTerminator).

`rc-astro` (https://www.rc-astro.com) ships BXT / SXT / NXT as command-line
tools. We drive them as an EXTERNAL CLI — same shape as `graxpert_cli` — so the
heavy CoreML/GPU ML runtime and models live outside this venv and are installed
/ licensed independently. The all-OSS color pipeline uses BXT (deconvolution,
on linear data) and SXT (star separation).

Install: the rc-astro installer puts it at /usr/local/bin/rc-astro; anywhere
else, set where it is on the Third-Party Tools page.

Output format is XISF, not FITS: a full-res mosaic channel can exceed 2**31
pixels, which overflows rc-astro's cfitsio FITS *writer* (cfitsio status 306,
"negative number of elements") even though its reader and the ML both handle it.
XISF has no such limit. rc-astro picks the output format from the `-o` filename
extension, so BXT is driven with an explicit `-o <dir>/<stem>-bxt.xisf`; SXT
(two products, one `-o`) writes to `-o <dir>` and inherits XISF from its XISF
input. We then move the produced file(s) to the requested paths (the input — a
full-res mosaic channel — is never copied). `_locate` finds each product by its
`<input-stem>-<product>` base, tolerant of the extension rc-astro chose.

Why XISF and not an OSS format (we prefer TIFF elsewhere): of rc-astro's output
formats, XISF is the ONLY one that survives a >2**31-pixel channel. FITS
overflows cfitsio (status 306); TIFF works small but rc-astro writes CLASSIC
TIFF, not BigTIFF, so a >4 GB output silently corrupts (verified: a 512px BXT
writes a valid TIFF, the 2.25 Gpx BXT writes a 0-byte file). So XISF is confined
here to the transient BXT/SXT output; `autostretch_channel` immediately converts
it to BigTIFF and everything downstream is TIFF + pyvips.

TODO (size-agnostic milestone): rc-astro also holds the WHOLE image in RAM
(~50 GB for 2.25 Gpx), so it can't scale to arbitrarily large single mosaics
regardless of format. The fix is to feed it bounded, OVERLAPPING tiles and
reassemble with pyvips — which also drops XISF (small tiles < 4 GB write fine as
TIFF) and removes the memory ceiling. It's finicky and may cost quality at seams
(BXT/SXT have spatial/PSF context), so the cleaner option is to ask the rc-astro
author to tile internally end-to-end (it already tiles for GPU memory; it just
needs to not hold/write the whole image). Track: see project memory.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import structlog

from third_party_tools import tool_path

log = structlog.get_logger()


def rc_astro_base_command() -> list[str]:
    """How to invoke rc-astro on this Mac (`third_party_tools.tool_path`)."""
    return [tool_path("rc-astro")]


# The longest any rc-astro call may run.
TIMEOUT_S = 1800.0

# What the wrapper does to an image before rc-astro sees it. In the rc-astro
# nodes' cache keys (the `_*_narrow` hooks in mosaics/color/post_process.py),
# because this module is a helper whose body is outside every key, and a
# product made under another treatment must never be served. "tiff-unit": the
# image at its own size as a stripped TIFF whatever its format, every pixel
# inside [0, 1] (`_unit_interval`). rc-astro's TIFF reader min-max rescales
# the WHOLE image to [0, 1] when a single pixel lies outside it, and says so
# only under --debug ("contains floating-point pixel values outside [0,1]
# (range [-0.000002, 0.069727]); rescaled to [0,1]"): on 2026-12-11 eleven
# R/B panels of 75a1 whose darkest pixel the quantised FITS had dithered a
# few millionths under zero came back 12-15x brighter with every star core
# clipped at 1, and 32 H/S panels peaking at 1.002-1.26 came back 0.2-20 %
# dimmer. Before that "tiff" (12-08 to 12-11: pixels untouched; a FITS is
# read bottom-up and its product written top-down, which turned every panel
# over for a day when the linear stage went to FITS), "native" (the file
# itself, 11-17 to 12-08), and until 2026-11-17 a padding to a 512 ladder
# ("reflect" from 11-13; zeros, and unkeyed, before that) for a per-shape
# model cache rc-astro never had.
INPUT = "tiff-unit"

# A product's sky may differ from its input's by at most this fraction: a
# product further off is one rc-astro rescaled, and it is refused rather than
# published. Deconvolution and star removal leave the sky median where it is
# (0.1 % measured on 75a1's panels); denoising moves it by a fraction of the
# noise, and NXT is handed its sky NXT_SKY_SIGMAS (30) sigma above zero, so a
# 0.6 sigma shift read as 2.0 % and a 2 % band refused a sound tile (16:05,
# 2026-12-11). A rescale of an image that is not unit-interval moves the sky
# by the peak's excess or by an order of magnitude; the hand-off keeps the
# image unit-interval, and this band is the second line behind it.
SCALE_TOLERANCE = 0.05


def _run(subcommand_args: list[str], timeout: float | None) -> None:
    """Run `rc-astro --no-banner <subcommand_args>`, raising on a non-zero exit.

    `--no-banner` is a top-level flag (before the subcommand); per-product flags
    (`--depth`, `-o`, `--overwrite`, ...) live in `subcommand_args` after it."""
    cmd = rc_astro_base_command() + ["--no-banner"] + subcommand_args
    log.info("Running rc-astro", cmd=" ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(
            f"rc-astro exited {result.returncode}.\n"
            f"stdout tail:\n{result.stdout[-2000:]}\n"
            f"stderr tail:\n{result.stderr[-2000:]}"
        )


def _move(produced: Path, dest: Path) -> None:
    """Publish rc-astro's product to `dest` ATOMICALLY.

    `produced` lives in a local TemporaryDirectory — a DIFFERENT filesystem than
    `dest` — so a plain `shutil.move`/`copy2` writes incrementally straight into
    the final content-addressed path, non-atomically. Under the scheduler's
    re-dispatch (over-submission + broken-file re-queue) two publishers race into
    the same `HASH.xisf`; one truncates the other mid-write, leaving a file cut
    off at the image/metadata boundary that never satisfies the cache → endless
    re-derivation (the BXT loop). Fix: copy to a unique staging file ON THE DEST
    FILESYSTEM, then `os.replace` — a same-filesystem replace is atomic, so a
    reader or a concurrent publisher never observes a partial file, and two
    publishers just both land complete files (last wins), never a torn one.
    """
    if not produced.exists():
        raise FileNotFoundError(f"rc-astro produced no file at {produced}")
    from file_io.publish import publish_atomically
    publish_atomically(produced, dest, consume=True)


def _portable(image: Path, td: Path) -> Path:
    """`image` as rc-astro reads it: the file itself, or a copy in rc-astro's
    scratch it can read — stripped and uncompressed for a tiled or zstd TIFF
    (its TIFF reader takes stripped none/deflate/LZW only, and AstroFlow
    writes zstd), and a stripped TIFF for ANY FITS: rc-astro reads a FITS
    bottom-up and writes its product top-down, against every other reader of
    the file (`file_io.planar.write_planar_from_fits`). The copy keeps the
    input's stem (products are named after it), in a subdirectory `_locate`
    never globs. The pixels and the grid are the input's own (see `INPUT`)."""
    from file_io.planar import needs_planar, write_planar, write_planar_from_fits
    if image.suffix.lower() in (".fits", ".fit"):
        copy = td / "input" / f"{image.stem}.tiff"
        copy.parent.mkdir()
        write_planar_from_fits(image, copy)
        return copy
    if not needs_planar(image):
        return image
    copy = td / "input" / f"{image.stem}.tiff"
    copy.parent.mkdir()
    write_planar(image, copy)
    return copy


def _unit_interval(handed: Path, td: Path) -> tuple[Path, float]:
    """`handed` with every pixel inside [0, 1], and the factor its pixels were
    divided by (1.0 when none): the image rc-astro reads without rescaling it
    (see `INPUT`). A pixel below zero carries no value — a cold pixel, a mote
    over-subtracted, a near-zero value the quantised FITS dithered under
    (`repair.repair_nodata`'s own list) — and is filled from its neighbours
    as that repair fills it, never clamped to zero, which would hand rc-astro
    the lone zero it digs a pit at. A peak above 1 (a bright star's core after
    the SPFC gain) divides the image by itself; `_restore_scale` multiplies
    the product back. A conditioned copy keeps the input's stem and its
    `image-description`, in the subdirectory `_locate` never globs; it is a
    TIFF whatever the input was, as every copy `_portable` makes."""
    import numpy as np
    import pyvips

    from file_io.generic import read_image
    from file_io.planar import _save_stripped
    from stacks.post_processing.repair import fill_invalid

    a = np.atleast_3d(np.asarray(read_image(handed), np.float32))
    finite = np.isfinite(a)
    if finite.all() and a.min() >= 0 and a.max() <= 1:
        return handed, 1.0
    below = int((a[finite] < 0).sum())
    fixed = np.stack([fill_invalid(a[..., b]) for b in range(a.shape[2])], axis=-1)
    scale = max(1.0, float(fixed.max()))
    if scale > 1.0:
        fixed = fixed / np.float32(scale)
    fixed = np.ascontiguousarray(fixed, np.float32)
    out = pyvips.Image.new_from_memory(fixed.tobytes(), fixed.shape[1], fixed.shape[0], fixed.shape[2], "float")
    src = pyvips.Image.new_from_file(os.fspath(handed), access="sequential")
    if "image-description" in src.get_fields():
        out = out.copy()
        out.set_type(pyvips.GValue.gstr_type, "image-description", src.get("image-description"))
    copy = td / "input" / f"{handed.stem}.tiff"
    copy.parent.mkdir(exist_ok=True)
    _save_stripped(out, copy)
    log.info("rc-astro hand-off made unit-interval", image=handed.name,
             below_zero_px=below, nonfinite_px=int((~finite).sum()), peak=float(a[finite].max()), scale=scale)
    return copy, scale


def _restore_scale(produced: Path, scale: float) -> None:
    """Multiply rc-astro's product back by the hand-off's factor, in place
    (staged beside it, then replaced): a TIFF through vips, an XISF (NXT)
    through its reader and writer."""
    if scale == 1.0:
        return
    if produced.suffix.lower() in (".tif", ".tiff"):
        import pyvips

        from file_io.planar import _save_stripped
        src = pyvips.Image.new_from_file(os.fspath(produced), access="sequential")
        out = (src * scale).cast("float")
        if "image-description" in src.get_fields():
            out = out.copy()
            out.set_type(pyvips.GValue.gstr_type, "image-description", src.get("image-description"))
        staging = produced.with_name(f"{produced.stem}.scaled{produced.suffix}")
        _save_stripped(out, staging)
        os.replace(staging, produced)
        return
    import numpy as np

    from file_io.xisf_file_io import read_xisf_image, write_xisf_image
    a = np.atleast_3d(np.asarray(read_xisf_image(produced), np.float32)) * np.float32(scale)
    write_xisf_image(produced, np.ascontiguousarray(a))


def _sky_median(path: Path) -> float:
    """The median of every eighth pixel in both directions that is finite and
    not zero (no data): the sky, which a product must keep."""
    import numpy as np

    from file_io.generic import read_image
    a = np.asarray(read_image(path), np.float32)[::8, ::8]
    v = a[np.isfinite(a) & (a != 0)]
    return float(np.median(v)) if v.size else 0.0


def _check_scale(handed: Path, produced: Path, what: str) -> None:
    """Refuse a product whose sky is not the input's (SCALE_TOLERANCE)."""
    before, after = _sky_median(handed), _sky_median(produced)
    if before > 0 and abs(after / before - 1.0) > SCALE_TOLERANCE:
        raise RuntimeError(
            f"rc-astro {what} returned {produced.name} with its sky at {after / before:.3f} of "
            f"the input's ({after:.6g} against {before:.6g}): it rescaled the image, and a "
            f"product not at its input's scale is never published.")


def _locate(td: Path, base: str) -> Path:
    """Find rc-astro's product file `<base>.<ext>` in `td`. rc-astro names each
    product `<input-stem>-<product>` and sets the extension from the format it
    wrote (we drive it to XISF); locate by base name, tolerant of that ext."""
    matches = sorted(td.glob(f"{base}.*"))
    if len(matches) == 1:
        return matches[0]
    xisf = [m for m in matches if m.suffix == ".xisf"]
    if len(xisf) == 1:
        return xisf[0]
    raise FileNotFoundError(
        f"rc-astro produced no unique '{base}.*' in {td}: "
        f"{[p.name for p in td.iterdir()]}"
    )


def run_bxt(
    input_image: Path | str,
    output: Path | str,
    *,
    sharpen_stars: float = 0.0,
    sharpen_nonstellar: float = 0.0,
    correct_only: bool = False,
    ml_version: int = 0,
    overlap: float = 0.2,
    timeout: float | None = TIMEOUT_S,
) -> None:
    """BlurXTerminator `input_image` to `output` (32-bit float, WCS preserved).

    Output FORMAT follows `output`'s extension. Prefer `.tiff`: rc-astro's XISF
    *writer* is broken — above ~245 MB it silently truncates (declares
    attachment blocks it never writes) while exiting 0, producing unreadable
    files that loop the whole pipeline on re-derivation. Its TIFF writer is fine
    up to classic-TIFF's 4 GB, which covers per-panel/channel data. A bare
    `-o <dir>` would inherit the input's format and can overflow, so we always
    pass an explicit filename carrying the desired extension. Operates on LINEAR
    data. `correct_only` corrects PSF aberrations without sharpening (mutually
    exclusive with the sharpen amounts).

    The sharpen defaults are 0.0 to mirror the rc-astro CLI's own defaults (this
    is a neutral primitive) — callers that want the normal sharpened look must
    ask for it; the OSS pipeline does, via BxtSettings. `ml_version`/`overlap` are
    always passed so the model + tiling are pinned, not left to CLI defaults."""
    input_image, output = Path(input_image), Path(output)
    with tempfile.TemporaryDirectory(prefix="rcastro_bxt_") as td:
        input_image, scale = _unit_interval(_portable(input_image, Path(td)), Path(td))
        # Extension drives rc-astro's output format; mirror the caller's request.
        produced = Path(td) / f"{input_image.stem}-bxt{output.suffix}"
        args = ["bxt", str(input_image), "-o", str(produced),
                "--depth", "32F", "--overwrite",
                "--ml-version", str(ml_version), "--overlap", str(overlap)]
        if correct_only:
            args.append("--correct-only")
        else:
            args += ["--sharpen-stars", str(sharpen_stars),
                     "--sharpen-nonstellar", str(sharpen_nonstellar)]
        _run(args, timeout)
        product = _locate(Path(td), f"{input_image.stem}-bxt")
        _check_scale(input_image, product, "bxt")
        _restore_scale(product, scale)
        _move(product, output)


def run_sxt(
    input_image: Path | str,
    starless_out: Path | str | None = None,
    *,
    stars_out: Path | str | None = None,
    unscreen: bool = False,
    ml_version: int = 0,
    overlap: float = 0.2,
    timeout: float | None = TIMEOUT_S,
) -> None:
    """StarXTerminator `input_image`, writing the requested output(s).

    `starless_out` and/or `stars_out` may be given (at least one). `--stars` is
    added whenever `stars_out` is requested; `--unscreen` (only with `--stars`)
    writes screen-ready stars to re-apply with a screen blend. Operates on
    LINEAR data. Products inherit the input's format via `-o <dir>`; fed the
    XISF BXT output, they are XISF (the FITS writer overflows on big channels).

    SXT has no strength dial; `ml_version`/`overlap` are always passed so the
    model + tiling are pinned rather than left to (drifting) CLI defaults."""
    if starless_out is None and stars_out is None:
        raise ValueError("run_sxt needs starless_out and/or stars_out")
    input_image = Path(input_image)
    with tempfile.TemporaryDirectory(prefix="rcastro_sxt_") as td:
        input_image, scale = _unit_interval(_portable(input_image, Path(td)), Path(td))
        if stars_out is None:
            # Single product: name it explicitly so the CLI writes the
            # FORMAT the caller's extension requests (as run_bxt does).
            # The directory form inherits the INPUT's format — an XISF
            # input would smuggle XISF bytes into a .tiff-named artifact
            # (sxt_channel with the lab's bxt=False chain, 2026-09-02).
            out_arg = str(Path(td) /
                          f"{input_image.stem}-sxt{Path(starless_out).suffix}")
        else:
            out_arg = td  # two products: directory mode, formats inherited
        args = ["sxt", str(input_image), "-o", out_arg, "--depth", "32F",
                "--overwrite",
                "--ml-version", str(ml_version), "--overlap", str(overlap)]
        if stars_out is not None:
            args.append("--stars")
            if unscreen:
                args.append("--unscreen")
        _run(args, timeout)
        if starless_out is not None:
            starless = _locate(Path(td), f"{input_image.stem}-sxt")
            _check_scale(input_image, starless, "sxt")   # the stars layer's sky is zero: nothing to compare
            _restore_scale(starless, scale)
            _move(starless, Path(starless_out))
        if stars_out is not None:
            stars = _locate(Path(td), f"{input_image.stem}-sxt-stars")
            _restore_scale(stars, scale)
            _move(stars, Path(stars_out))


def run_nxt(
    input_image: Path | str,
    output_xisf: Path | str,
    *,
    denoise_intensity_hf: float = 0.85,   # HF intensity: manual says 80-90%
    denoise_intensity_lf: float = 0.60,   # LF intensity: 50-70% (keeps dust-cloud variation)
    denoise_color_hf: float = 0.95,       # HF colour: 90-100%
    denoise_color_lf: float = 1.00,       # LF colour: 100% (kills large-scale colour blotches)
    frequency_scale: float = 5.0,         # HF/LF transition scale (rc-astro default)
    iterations: int = 2,                  # successive-approximation steps (AI3)
    overlap: float = 0.2,
    timeout: float | None = TIMEOUT_S,
) -> None:
    """NoiseXTerminator `input_image` → `output_xisf` (32-bit float).

    Per the RC-Astro manual, NXT is applied AFTER deconvolution (BXT) and AFTER
    channel combination, on the COLOR (multi-band) image, on LINEAR data. The
    intensity/colour + high/low-frequency separation only works on a multi-band
    image and is the whole point for narrowband — it lets us reduce the colour
    noise hard (weak SII/OIII chroma → the objectionable blotches) while keeping
    intensity (Hα-dominated luminance detail) light. Defaults are the manual's
    recommended best-quality combination. XISF output (gigapixel-safe; rc-astro's
    FITS writer overflows on huge images)."""
    input_image, output_xisf = Path(input_image), Path(output_xisf)
    with tempfile.TemporaryDirectory(prefix="rcastro_nxt_") as td:
        input_image, scale = _unit_interval(_portable(input_image, Path(td)), Path(td))
        produced = Path(td) / f"{input_image.stem}-nxt.xisf"
        args = ["nxt", str(input_image), "-o", str(produced),
                "--depth", "32F", "--overwrite",
                "--iterations", str(iterations), "--overlap", str(overlap),
                "--frequency-scale", str(frequency_scale),
                "--denoise-intensity-high-freq", str(denoise_intensity_hf),
                "--denoise-intensity-low-freq", str(denoise_intensity_lf),
                "--denoise-color-high-freq", str(denoise_color_hf),
                "--denoise-color-low-freq", str(denoise_color_lf)]
        _run(args, timeout)
        product = _locate(Path(td), f"{input_image.stem}-nxt")
        _check_scale(input_image, product, "nxt")
        _restore_scale(product, scale)
        _move(product, output_xisf)
