"""rc-astro CLI wrapper: builds the right bxt/sxt commands and relocates outputs.

Ray-free; mocks `subprocess.run` (writing the deterministically-named outputs
rc-astro 0.9.3 produces under `-o <dir>`) so it needs no rc-astro install. The
real CLI's flags + output names were validated against a live run.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import rc_astro_cli
import third_party_tools


_IMG_EXTS = {".xisf", ".fits", ".fit", ".tiff", ".tif"}


def _fake_run_writing_outputs():
    """Fake subprocess.run emulating rc-astro's `-o` semantics: an `-o` path with
    an image extension is the explicit output file (format = that ext, how BXT is
    driven to XISF); a bare `-o <dir>` writes `<stem>-<product>.<input-ext>` into
    the dir (how SXT runs, inheriting its input's format)."""
    def fake_run(cmd, **kw):
        fake_run.cmd = cmd
        sub = cmd[cmd.index("--no-banner") + 1]
        inp = Path(cmd[cmd.index("--no-banner") + 2])
        o = Path(cmd[cmd.index("-o") + 1])
        from file_io.generic import read_image, read_image_geometry
        g = read_image_geometry(inp)
        fake_run.fed = (g.width_pixels, g.height_pixels)
        fake_run.fed_pixels = np.atleast_3d(np.asarray(read_image(inp), np.float32))[..., 0]

        def write(target: Path):     # the "product" is the input, unchanged, in the format the name declares
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix.lower() == inp.suffix.lower():
                shutil.copyfile(inp, target)
            elif target.suffix.lower() == ".xisf":
                from file_io.xisf_file_io import write_xisf_image
                write_xisf_image(target, np.atleast_3d(np.asarray(read_image(inp), np.float32)))
            else:
                from file_io.tiff_file_io import write_tiff_image
                write_tiff_image(target, np.asarray(read_image(inp), np.float32), {}, compression="none")

        if o.suffix.lower() in _IMG_EXTS:        # explicit output file (bxt)
            write(o)
        else:                                    # directory (sxt): inherit input ext
            write(o / f"{inp.stem}-{sub}{inp.suffix}")
            if "--stars" in cmd:
                write(o / f"{inp.stem}-{sub}-stars{inp.suffix}")

        class R:
            returncode = 0
            stdout = ""
            stderr = ""
        return R()
    return fake_run


def _channels(d: Path, w: int = 512, h: int = 512) -> None:
    """`chan.fits` and `chan.xisf`, `w` x `h`."""
    from astropy.io import fits
    from file_io.xisf_file_io import write_xisf_image
    pixels = np.random.default_rng(0).random((h, w)).astype(np.float32)
    fits.PrimaryHDU(pixels).writeto(d / "chan.fits")
    write_xisf_image(d / "chan.xisf", pixels[..., None])


@pytest.fixture
def fake(monkeypatch, tmp_path):
    _channels(tmp_path)
    f = _fake_run_writing_outputs()
    monkeypatch.setattr(rc_astro_cli, "rc_astro_base_command", lambda: ["rc-astro"])
    monkeypatch.setattr(subprocess, "run", f)
    return f


def test_bxt_command_and_relocates_output(fake, tmp_path):
    out = tmp_path / "out" / "bxt.xisf"
    rc_astro_cli.run_bxt(tmp_path / "chan.fits", out, sharpen_stars=0.1)
    cmd = fake.cmd
    assert cmd[cmd.index("--no-banner") + 1] == "bxt"
    assert "--depth" in cmd and cmd[cmd.index("--depth") + 1] == "32F"
    assert "--overwrite" in cmd
    assert cmd[cmd.index("--sharpen-stars") + 1] == "0.1"
    # Model + tiling are always pinned, never left to the CLI's own defaults.
    assert cmd[cmd.index("--ml-version") + 1] == "0"
    assert cmd[cmd.index("--overlap") + 1] == "0.2"
    # BXT forces XISF via an explicit `.xisf` output path (else FITS overflows).
    assert cmd[cmd.index("-o") + 1].endswith(".xisf")
    assert out.exists()  # moved from the temp -o file to the requested path


def test_bxt_correct_only_drops_sharpen(fake, tmp_path):
    rc_astro_cli.run_bxt(tmp_path / "chan.fits", tmp_path / "o.xisf", correct_only=True)
    assert "--correct-only" in fake.cmd
    assert "--sharpen-stars" not in fake.cmd


def test_sxt_starless_only_no_stars_flag(fake, tmp_path):
    out = tmp_path / "starless.xisf"
    rc_astro_cli.run_sxt(tmp_path / "chan.xisf", starless_out=out)
    assert "--stars" not in fake.cmd
    # SXT pins model + tiling too (its only output-affecting flags).
    assert fake.cmd[fake.cmd.index("--ml-version") + 1] == "0"
    assert fake.cmd[fake.cmd.index("--overlap") + 1] == "0.2"
    assert out.exists()


def test_sxt_stars_unscreen_writes_both(fake, tmp_path):
    sl, st = tmp_path / "sl.xisf", tmp_path / "st.xisf"
    rc_astro_cli.run_sxt(tmp_path / "chan.xisf", starless_out=sl, stars_out=st, unscreen=True)
    assert "--stars" in fake.cmd and "--unscreen" in fake.cmd
    assert sl.exists() and st.exists()


def test_sxt_stars_only(fake, tmp_path):
    st = tmp_path / "st.xisf"
    rc_astro_cli.run_sxt(tmp_path / "chan.xisf", stars_out=st, unscreen=True)
    assert "--stars" in fake.cmd
    assert st.exists()


def test_sxt_requires_an_output(fake, tmp_path):
    with pytest.raises(ValueError):
        rc_astro_cli.run_sxt(tmp_path / "chan.xisf")


def test_the_tools_page_location_wins(monkeypatch):
    monkeypatch.setattr(third_party_tools.node_settings, "read",
                        lambda: {"tool_paths": {"rc-astro": "/opt/rc-astro/rc-astro"}})
    assert rc_astro_cli.rc_astro_base_command() == ["/opt/rc-astro/rc-astro"]


def test_missing_binary_raises(monkeypatch):
    monkeypatch.setattr(third_party_tools.node_settings, "read", lambda: {})
    monkeypatch.setattr(third_party_tools.shutil, "which", lambda _: None)
    # Nor at its install location, which this Mac may well have.
    monkeypatch.setattr(third_party_tools.Path, "exists", lambda self: False)
    with pytest.raises(third_party_tools.ToolNotFoundError):
        rc_astro_cli.rc_astro_base_command()


def test_nonzero_exit_raises(monkeypatch, tmp_path):
    def boom(cmd, **kw):
        class R:
            returncode = 1
            stdout = "out"
            stderr = "err"
        return R()
    monkeypatch.setattr(rc_astro_cli, "rc_astro_base_command", lambda: ["rc-astro"])
    monkeypatch.setattr(subprocess, "run", boom)
    _channels(tmp_path)
    with pytest.raises(RuntimeError, match="exited 1"):
        rc_astro_cli.run_bxt(tmp_path / "chan.fits", tmp_path / "o.xisf")


def test_rc_astro_sees_the_image_as_it_is(fake, tmp_path):
    """No padding, no ladder: a master of any size reaches rc-astro at its
    own size with its own pixels, and the product comes back on that grid.
    (The 512 ladder of 2026-09-02 to 11-17 served a per-shape model cache
    rc-astro never had; its zero pad corrupted SXT and its reflection cost
    up to 11% more pixels per call.)"""
    import pyvips
    from file_io.tiff_file_io import write_tiff_image
    src = tmp_path / "master.tiff"
    pixels = np.random.default_rng(1).random((300, 600)).astype(np.float32)
    write_tiff_image(src, pixels, {})
    out = tmp_path / "bxt.tiff"
    rc_astro_cli.run_bxt(src, out)
    assert fake.fed == (600, 300)
    assert np.array_equal(fake.fed_pixels, pixels)
    got = pyvips.Image.tiffload(str(out), page=0)
    assert (got.width, got.height) == (600, 300)
    arr = np.ndarray(buffer=got.write_to_memory(), dtype=np.float32, shape=(300, 600))
    assert np.array_equal(arr, pixels)


def _master(path: Path, pixels: np.ndarray) -> None:
    from file_io.tiff_file_io import write_tiff_image
    write_tiff_image(path, pixels, {})


def _read(path: Path) -> np.ndarray:
    from file_io.tiff_file_io import read_tiff_image
    return np.asarray(read_tiff_image(path), np.float32)


def test_a_pixel_below_zero_is_filled_before_rc_astro_sees_it(fake, tmp_path):
    """rc-astro's TIFF reader min-max rescales the whole image when one pixel
    lies outside [0, 1] (2026-12-11: eleven panels 12-15x too bright). The
    darkest pixel a quantised FITS dithered under zero is filled from its
    neighbours, as `repair_nodata` fills a defect, and every other pixel
    reaches rc-astro as it is."""
    pixels = (0.005 + 0.1 * np.random.default_rng(2).random((40, 60))).astype(np.float32)
    pixels[10, 20] = -0.000002
    src, out = tmp_path / "m.tiff", tmp_path / "bxt.tiff"
    _master(src, pixels)
    rc_astro_cli.run_bxt(src, out)
    fed = fake.fed_pixels
    assert fed.min() >= 0 and fed.max() <= 1
    window = pixels[8:13, 18:23]
    assert fed[10, 20] == np.median(window[window >= 0])
    mask = np.ones(pixels.shape, bool)
    mask[10, 20] = False
    assert np.array_equal(fed[mask], pixels[mask])
    assert np.array_equal(_read(out), fed)      # nothing to scale back


def test_a_peak_above_one_is_scaled_under_and_the_product_back(fake, tmp_path):
    """A star core the SPFC gain lifted past 1 would make rc-astro rescale the
    panel (32 H/S panels came back up to 20 % dim): the image is divided by
    its peak on the way in and the product multiplied back on the way out."""
    pixels = (0.005 + 0.1 * np.random.default_rng(3).random((40, 60))).astype(np.float32)
    pixels[5, 5] = 1.25
    src, out = tmp_path / "m.tiff", tmp_path / "bxt.tiff"
    _master(src, pixels)
    rc_astro_cli.run_bxt(src, out)
    fed = fake.fed_pixels
    assert fed.max() == 1.0 and np.allclose(fed, pixels / 1.25, rtol=1e-6)
    assert np.allclose(_read(out), pixels, rtol=1e-6)


def test_sxt_products_are_scaled_back_too(fake, tmp_path):
    pixels = (0.005 + 0.1 * np.random.default_rng(4).random((40, 60))).astype(np.float32)
    pixels[7, 9] = 2.0
    src, sl, st = tmp_path / "m.tiff", tmp_path / "sl.tiff", tmp_path / "st.tiff"
    _master(src, pixels)
    rc_astro_cli.run_sxt(src, starless_out=sl, stars_out=st)
    assert fake.fed_pixels.max() == 1.0
    assert np.allclose(_read(sl), pixels, rtol=1e-6) and np.allclose(_read(st), pixels, rtol=1e-6)


def test_an_xisf_product_is_scaled_back(tmp_path):
    from file_io.xisf_file_io import read_xisf_image, write_xisf_image
    pixels = np.random.default_rng(5).random((20, 30, 3)).astype(np.float32)
    path = tmp_path / "p.xisf"
    write_xisf_image(path, pixels)
    rc_astro_cli._restore_scale(path, 1.5)
    assert np.allclose(np.asarray(read_xisf_image(path), np.float32), pixels * 1.5, rtol=1e-6)


def test_a_product_at_another_scale_is_refused(monkeypatch, tmp_path):
    """The guard behind the hand-off: a product whose sky is not the input's
    is one rc-astro rescaled, and it never reaches the output path."""
    from file_io.tiff_file_io import read_tiff_image, write_tiff_image

    def rescaling_run(cmd, **kw):
        inp = Path(cmd[cmd.index("--no-banner") + 2])
        o = Path(cmd[cmd.index("-o") + 1])
        a = np.asarray(read_tiff_image(inp), np.float32)
        write_tiff_image(o, a / a.max(), {}, compression="none")

        class R:
            returncode = 0
            stdout = stderr = ""
        return R()
    monkeypatch.setattr(rc_astro_cli, "rc_astro_base_command", lambda: ["rc-astro"])
    monkeypatch.setattr(subprocess, "run", rescaling_run)
    pixels = (0.005 + 0.06 * np.random.default_rng(6).random((40, 60))).astype(np.float32)
    src, out = tmp_path / "m.tiff", tmp_path / "bxt.tiff"
    _master(src, pixels)
    with pytest.raises(RuntimeError, match="rescaled"):
        rc_astro_cli.run_bxt(src, out)
    assert not out.exists()
