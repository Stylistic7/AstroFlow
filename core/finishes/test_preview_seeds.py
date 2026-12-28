"""The server's seed table (`finishes.seeding`), the twin of finish_seed.js."""
import numpy as np

from finishes.seeding import seed_table

PED = 0.005


def _composite(seed=0, h=120, w=160):
    rng = np.random.default_rng(seed)
    a = (PED + rng.normal(0, 3e-5, (h, w, 3))).astype(np.float32)
    a[30:60, 40:90, :] += 4e-4                    # nebulosity
    for _ in range(40):                           # stars
        y, x = rng.integers(2, h - 2), rng.integers(2, w - 2)
        a[y, x, :] += rng.uniform(0.05, 0.5)
    return a


def test_black_sits_under_the_sky_and_white_on_a_bright_level():
    t = seed_table(_composite())
    assert len(t["bands"]) == 3
    for b in t["bands"] + [t["pooled"]]:
        assert PED - 3e-4 < b["black"] < PED          # just below the sky, not dragged by signal
        assert b["white"] > 2 * PED                   # far above sky: the noise cannot fill the range
        assert 0 < b["mid"] < 1
    assert 0 < t["floor"] < PED                       # the coverage-ramp cut sits below the sky
    assert t["star_white"] == float(np.mean([b["white"] for b in t["bands"]]))


def test_white_does_not_collapse_on_a_sparse_field():
    """An astro frame is ~99% background: a p99 white sat a few sigma above
    the sky and everything brighter blew out (2026-09-03). The bright level
    stays clear of the noise when a fraction of a percent of pixels carry
    signal."""
    rng = np.random.default_rng(11)
    h, w = 200, 200
    a = np.full((h, w, 3), PED, np.float32)
    a += rng.normal(0, 2e-5, a.shape).astype(np.float32)
    n_bright = int(0.002 * h * w)
    ys, xs = rng.integers(0, h, n_bright), rng.integers(0, w, n_bright)
    a[ys, xs, :] = 0.4
    p = seed_table(a)["pooled"]
    sky_sigma = 1.4826 * float(np.median(np.abs(a - np.median(a))))
    assert p["white"] > np.median(a) + 20 * sky_sigma
    assert p["white"] - p["black"] > 30 * sky_sigma


def test_a_mono_image_has_one_band_whichever_shape_it_comes_in():
    mono = _composite()[..., 1:2]
    assert len(seed_table(mono)["bands"]) == 1
    assert len(seed_table(mono[..., 0])["bands"]) == 1


def test_the_pinned_stretch_anchors_are_the_sky_its_noise_and_the_bright_level():
    rng = np.random.default_rng(2)
    arr = (0.005 + rng.normal(0, 3e-5, (200, 200, 3))).astype(np.float32)
    arr[:20, :20] += 0.004
    for b in seed_table(arr)["bands"]:
        assert abs(b["sky"] - 0.005) < 2e-5
        assert 1.5e-5 < b["sigma"] < 6e-5
        assert b["high"] > b["sky"] + 50 * b["sigma"]


def test_the_anchors_come_from_the_starless_primary_not_the_composite():
    """Black and white see the stars (the stretch belongs to the picture); the
    pinned-stretch anchors see the starless layer alone."""
    rng = np.random.default_rng(3)
    starless = (0.005 + rng.normal(0, 3e-5, (200, 200, 3))).astype(np.float32)
    composite = starless.copy()
    composite[::7, ::7] += 0.3                        # a star field
    with_stars = seed_table(composite, anchors_from=starless)
    alone = seed_table(starless)
    for a, b in zip(with_stars["bands"], alone["bands"]):
        assert (a["sky"], a["sigma"], a["high"]) == (b["sky"], b["sigma"], b["high"])
    assert with_stars["pooled"]["white"] > alone["pooled"]["white"]


def test_the_stock_finishes_read_their_seeds_off_the_table():
    from finishes.registry import get_finish
    t = seed_table(_composite())
    hub = get_finish("Hubble").seeds(t)
    assert hub["s_sky"] == t["bands"][0]["sky"] and hub["o_top"] == t["bands"][2]["high"]
    assert hub["star_white"] == t["star_white"] and hub["trim_floor"] == t["floor"]
    assert "s_level" not in hub
    rgb = get_finish("RGB").seeds(t)
    assert rgb["tone_black"] == t["pooled"]["black"] and rgb["tone_white"] == min(1.0, t["pooled"]["white"])


def test_an_image_with_its_stars_in_anchors_on_the_nebula_once_they_are_levelled():
    """A pipeline without star separation serves the merged channels, stars
    included. Measured as it is, the bright level is a star and a pinned
    stretch renders the nebula black (Quick Look, 2026-12-27); with the
    stars levelled it is the nebula's."""
    from previews.linear_stats import without_stars
    rng = np.random.default_rng(3)
    h, w = 200, 240
    a = (PED + rng.normal(0, 3e-6, (h, w, 3))).astype(np.float32)
    a[60:140, 60:180, :] += 8e-5                  # faint nebulosity
    for _ in range(400):                          # a crowded field: 3x3 stars
        y, x = rng.integers(2, h - 2), rng.integers(2, w - 2)
        a[y - 1:y + 2, x - 1:x + 2, :] += rng.uniform(0.01, 0.2)
    as_it_is = seed_table(a, anchors_from=a)["bands"][0]["high"] - PED
    levelled = seed_table(a, anchors_from=without_stars(a))["bands"][0]["high"] - PED
    assert as_it_is > 100 * 8e-5                  # a star
    assert 0.5 * 8e-5 < levelled < 1.5 * 8e-5     # the nebula


def test_the_colour_image_of_a_pipeline_without_star_separation_says_it_has_stars(tmp_path):
    import inspect
    from types import SimpleNamespace
    from file_io.tiff_file_io import read_tiff_header, write_tiff_image
    from mosaics.color import post_process as pp
    from previews.linear_stats import WITH_STARS
    channels = []
    for name in "SHO":
        write_tiff_image(tmp_path / f"{name}.tiff", np.full((64, 64), PED, np.float32), {"FILTER": name})
        channels.append(SimpleNamespace(filename=tmp_path / f"{name}.tiff"))
    out = tmp_path / "sho.tiff"
    inspect.unwrap(pp.plain_linear_sho._function)(None, *channels, out=out)   # past beartype
    header = read_tiff_header(out)
    assert header["LAYER"] == WITH_STARS and header["COLORSPC"] == "linear-sho"
    assert WITH_STARS != "stars"                  # never taken for a stars layer (`catalog.stars_inputs`)
