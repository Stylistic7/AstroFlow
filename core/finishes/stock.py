"""The built-in finishes: how a linear image becomes the picture on screen.

A finish is a short function that turns one pixel of linear data into one
displayed colour. Its positional arguments are the images it reads (the
`inputs` named on the decorator, as `.r .g .b` vectors), its keyword
arguments are the sliders (`Param`), and its body is ordinary arithmetic
plus a few helpers (`mtf`, `saturate`, `screen`, `where`, `vec3`, ...).
AstroFlow runs the same body two ways: traced into a GPU shader for the
viewer, and on NumPy arrays for exports. That is why a body cannot use
`if`, loops or NumPy calls directly; `where(condition, a, b)` is the
branch.

Start with `rgb` below: two inputs, four sliders, two lines of math. Then
`hubble_ghs`: the same idea per channel, which is why it has many sliders.
To make your own, copy one into `~/AstroFlow/finishes/`, rename it, change
the math; a user finish with the same name and primary input replaces the
built-in one.

Three conventions worth knowing:
  * Sliders named `blackpoint/whitepoint/midtones`, or `blackS/whiteS/midS`
    per channel, get starting values measured from the image.
  * A slider with `kind="data"` is measured from the image and never shown:
    the sky level, the noise and a bright anchor the stretch is pinned to.
  * Images come as STARLESS + STARS layer pairs; `starless + star_s * stars`
    is the plain photo at `star_s` = 1, the starless view at 0. A missing
    stars layer reads as black. H-alpha is the `.g` band of the S, H, O
    narrowband layout.

The order of the finishes below is the default-view preference: the first
one that binds for an object is the view it opens on.
"""
from __future__ import annotations

import inspect

from finishes.framework import Color, Param, finish
from finishes.stdlib import (
    ghs_pinned, maximum, minimum, mtf, replace_lightness, saturate, screen, stars_layer, stretch,
    vec3, where,
)


# Hubble has many sliders because it is the same six per channel (SII, Ha,
# OIII) plus the stars and one colour knob. Three of the six per channel
# are kind="data": measured, never shown. Read it as three copies of one
# idea, then the two lines that combine them.
@finish(name="Hubble", inputs=("Linear SHO", "Linear RGB Stars"),
        alt_primaries=("Linear Narrowband Starless",),
        optional=("Linear RGB Stars",))
def hubble_ghs(nb, stars,
               levelS=Param(0.04, -0.1, 0.2, step=0.005, label="sky level", group="SII (red)"),
               nebS=Param(1.0, 0.5, 1.5, step=0.01, label="nebula level", group="SII (red)"),
               strS=Param(4.0, 0.0, 10.0, step=0.05, label="stretch", group="SII (red)"),
               skyS=Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", group="SII (red)", kind="data"),
               sigS=Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", group="SII (red)", kind="data"),
               topS=Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", group="SII (red)", kind="data"),
               levelH=Param(0.04, -0.1, 0.2, step=0.005, label="sky level", group="Hα (green)"),
               nebH=Param(1.0, 0.5, 1.5, step=0.01, label="nebula level", group="Hα (green)"),
               strH=Param(4.0, 0.0, 10.0, step=0.05, label="stretch", group="Hα (green)"),
               skyH=Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", group="Hα (green)", kind="data"),
               sigH=Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", group="Hα (green)", kind="data"),
               topH=Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", group="Hα (green)", kind="data"),
               levelO=Param(0.04, -0.1, 0.2, step=0.005, label="sky level", group="OIII (blue)"),
               nebO=Param(1.0, 0.5, 1.5, step=0.01, label="nebula level", group="OIII (blue)"),
               strO=Param(4.0, 0.0, 10.0, step=0.05, label="stretch", group="OIII (blue)"),
               skyO=Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", group="OIII (blue)", kind="data"),
               sigO=Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", group="OIII (blue)", kind="data"),
               topO=Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", group="OIII (blue)", kind="data"),
               star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars", group="Stars"),
               star_mid=Param(0.25, 0.05, 0.95, step=0.03, label="star mid", scale="log", group="Stars"),
               star_white=Param(0.0089, 0.001, 0.5, step=0.03, label="star white", scale="log", group="Stars"),
               scnr=Param(0.9, 0.0, 1.0, step=0.1, label="green→gold", group="Colour")):
    """Hubble palette: R from SII, G from H-alpha, B from OIII, each through
    the pinned GHS stretch so its sky level, nebula level and stretch are
    independent sliders; `scnr` turns green toward gold; the stars are
    screened back on top."""
    s = ghs_pinned(nb.r, skyS, sigS, topS, levelS, nebS, strS)
    h = ghs_pinned(nb.g, skyH, sigH, topH, levelH, nebH, strH)
    o = ghs_pinned(nb.b, skyO, sigO, topO, levelO, nebO, strO)
    h = minimum(h, (1.0 - scnr) * h + scnr * 0.5 * (s + o))
    return screen(vec3(s, h, o), stars_layer(stars, star_s, star_mid, star_white))


@finish(name="Emission Hues", inputs=("Linear SHO", "Linear RGB Stars"),
        alt_primaries=("Linear Narrowband Starless",),
        optional=("Linear RGB Stars",))
def emission_hues(nb, stars,
                  scale=Param(0.7, 0.1, 2.0, step=0.01, label="overall scale"),
                  colS=Color((1.0, 0.0, 0.0), label="colour", group="SII"),
                  levelS=Param(0.04, -0.1, 0.2, step=0.005, label="sky level", group="SII"),
                  nebS=Param(1.0, 0.5, 1.5, step=0.01, label="nebula level", group="SII"),
                  strS=Param(5.0, 0.0, 10.0, step=0.05, label="stretch", group="SII"),
                  skyS=Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", group="SII", kind="data"),
                  sigS=Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", group="SII", kind="data"),
                  topS=Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", group="SII", kind="data"),
                  colH=Color((1.0, 0.667, 0.0), label="colour", group="Hα"),
                  levelH=Param(0.04, -0.1, 0.2, step=0.005, label="sky level", group="Hα"),
                  nebH=Param(1.0, 0.5, 1.5, step=0.01, label="nebula level", group="Hα"),
                  strH=Param(5.0, 0.0, 10.0, step=0.05, label="stretch", group="Hα"),
                  skyH=Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", group="Hα", kind="data"),
                  sigH=Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", group="Hα", kind="data"),
                  topH=Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", group="Hα", kind="data"),
                  colO=Color((0.0, 0.75, 1.0), label="colour", group="OIII"),
                  levelO=Param(0.04, -0.1, 0.2, step=0.005, label="sky level", group="OIII"),
                  nebO=Param(1.0, 0.5, 1.5, step=0.01, label="nebula level", group="OIII"),
                  strO=Param(5.0, 0.0, 10.0, step=0.05, label="stretch", group="OIII"),
                  skyO=Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", group="OIII", kind="data"),
                  sigO=Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", group="OIII", kind="data"),
                  topO=Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", group="OIII", kind="data"),
                  star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars", group="Stars"),
                  star_mid=Param(0.25, 0.05, 0.95, step=0.03, label="star mid", scale="log", group="Stars"),
                  star_white=Param(0.0089, 0.001, 0.5, step=0.03, label="star white", scale="log", group="Stars")):
    """Each emission line in its own colour (a `Color` slider), weighted by
    its stretched intensity, and the three ADDED: every line keeps its
    structure where it emits and overlaps blend. `scale` is a plain gain on
    the sum, so contrast survives; a pixel whose sum passes 1 is scaled down
    by its own largest component, which keeps its hue."""
    s = ghs_pinned(nb.r, skyS, sigS, topS, levelS, nebS, strS)
    h = ghs_pinned(nb.g, skyH, sigH, topH, levelH, nebH, strH)
    o = ghs_pinned(nb.b, skyO, sigO, topO, levelO, nebO, strO)
    c = (colS * s + colH * h + colO * o) * scale
    c = c / maximum(maximum(maximum(c.r, c.g), c.b), 1.0)
    return screen(c, stars_layer(stars, star_s, star_mid, star_white))


@finish(name="Foraxx", inputs=("Linear SHO", "Linear RGB Stars"),
        alt_primaries=("Linear Narrowband Starless",),
        optional=("Linear RGB Stars",))
def foraxx(nb, stars,
           blackS=Param(0.00496, 0.0, 0.05, step=0.03, label="black S", scale="log"),
           whiteS=Param(0.0089, 0.002, 0.3, step=0.03, label="white S", scale="log"),
           midS=Param(0.088, 0.05, 0.95, step=0.015, label="mid S", scale="log"),
           blackH=Param(0.00496, 0.0, 0.05, step=0.03, label="black H", scale="log"),
           whiteH=Param(0.0089, 0.002, 0.3, step=0.03, label="white H", scale="log"),
           midH=Param(0.088, 0.05, 0.95, step=0.015, label="mid H", scale="log"),
           blackO=Param(0.00496, 0.0, 0.05, step=0.03, label="black O", scale="log"),
           whiteO=Param(0.0089, 0.002, 0.3, step=0.03, label="white O", scale="log"),
           midO=Param(0.088, 0.05, 0.95, step=0.015, label="mid O", scale="log"),
           star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars"),
           star_mid=Param(0.25, 0.05, 0.95, step=0.03, label="star mid", scale="log"),
           star_white=Param(0.0089, 0.001, 0.5, step=0.03, label="star white", scale="log"),
           scnr=Param(0.9, 0.0, 1.0, step=0.1, label="green→gold")):
    """Foraxx dynamic palette: per-pixel data-dependent narrowband weights
    (`~x = 1−x`): R = (O^~O)·S + ~(O^~O)·H; G blends H/O by (O·H)^~(O·H);
    B = O. Inputs saturated first so pow never sees a negative base."""
    s = saturate(stretch(nb.r, blackS, whiteS, midS))
    h = saturate(stretch(nb.g, blackH, whiteH, midH))
    o = saturate(stretch(nb.b, blackO, whiteO, midO))
    wr = o ** (1.0 - o)
    r = wr * s + (1.0 - wr) * h
    m = o * h
    wg = m ** (1.0 - m)
    g = wg * h + (1.0 - wg) * o
    g = minimum(g, (1.0 - scnr) * g + scnr * 0.5 * (r + o))
    return screen(vec3(r, g, o), stars_layer(stars, star_s, star_mid, star_white))


@finish(name="RGB", inputs=("Linear RGB Starless", "Linear RGB Stars"),
        optional=("Linear RGB Stars",))
def rgb(starless, stars,
        star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars"),
        blackpoint=Param(0.00496, 0.0, 0.1, step=0.03, label="black", scale="log"),
        whitepoint=Param(0.0089, 0.002, 1.0, step=0.03, label="white", scale="log"),
        midtones=Param(0.088, 0.01, 0.95, step=0.015, label="mid", scale="log")):
    """The broadband colour photo: stars added onto the starless layer
    (1 = plain photo, 0 = starless), then a LINKED stretch — one curve
    for all three channels, so the stretch never shifts hue."""
    c = starless + star_s * stars
    return stretch(c, blackpoint, whitepoint, midtones)


@finish(name="LRGB",
        inputs=("Linear RGB Starless", "Linear RGB Stars",
                "Linear L Starless", "Linear L Stars"),
        optional=("Linear RGB Stars", "Linear L Stars"))
def lrgb(starless, stars, lum, lum_stars,
         star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars"),
         blackpoint=Param(0.00496, 0.0, 0.1, step=0.03, label="black", scale="log"),
         whitepoint=Param(0.0089, 0.002, 1.0, step=0.03, label="white", scale="log"),
         midtones=Param(0.088, 0.01, 0.95, step=0.015, label="mid", scale="log"),
         lum_mid=Param(0.088, 0.01, 0.95, step=0.015, label="L mid", scale="log"),
         chroma=Param(1.2, 0.0, 3.0, step=0.1, label="chroma")):
    """LRGB combination: colour from the stretched RGB layers, lightness
    replaced by the (separately stretched) luminance in CIE Lab. `star_s`
    rides BOTH layer pairs, so stars keep their lightness in the L plane
    exactly as they keep their chroma in RGB."""
    c = stretch(starless + star_s * stars,
                 blackpoint, whitepoint, midtones)
    la = stretch(lum.r + star_s * lum_stars.r,
                  blackpoint, whitepoint, lum_mid)
    return replace_lightness(c, la, chroma)


@finish(name="HaLRGB",
        inputs=("Linear RGB Starless", "Linear RGB Stars",
                "Linear Narrowband Starless", "Linear L Starless"),
        optional=("Linear RGB Stars",))
def halrgb(starless, stars, nb, lum,
           star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars"),
           ha_k=Param(0.4, 0.0, 2.0, step=0.1, label="Hα→R"),
           ha_q=Param(0.0, 0.0, 1.0, step=0.05, label="continuum"),
           blackpoint=Param(0.00496, 0.0, 0.1, step=0.03, label="black", scale="log"),
           whitepoint=Param(0.0089, 0.002, 1.0, step=0.03, label="white", scale="log"),
           midtones=Param(0.088, 0.01, 0.95, step=0.015, label="mid", scale="log"),
           lum_mid=Param(0.088, 0.01, 0.95, step=0.015, label="L mid", scale="log"),
           chroma=Param(1.2, 0.0, 3.0, step=0.1, label="chroma")):
    """The galaxy special: Hα line flux into R with live continuum
    subtraction (`ha_q`) from the starless narrowband, then the LRGB
    combination. All four input slots are spent, so the L stars ride in
    as a PROXY — the RGB stars' mean is added into the linear lightness
    (L star flux ≈ broadband star flux; exact would need a fifth slot).
    Compact HII knots that native SXT classifies as stars land in the
    narrowband STARS layer and are excluded from the Hα injection — the
    lab's confetti gate watches that boundary."""
    c = starless + star_s * stars
    r2 = c.r + ha_k * maximum(nb.g - ha_q * c.r, 0.0)
    c = stretch(vec3(r2, c.g, c.b), blackpoint, whitepoint, midtones)
    star_l = star_s * (stars.r + stars.g + stars.b) / 3.0
    la = stretch(lum.r + star_l, blackpoint, whitepoint, lum_mid)
    return replace_lightness(c, la, chroma)


# ── the single-channel finishes: H, S, O, R, G, B, L ─────────────────────
# One filter alone through the pinned GHS stretch, no stars layer. Seven
# finishes share one body, so they are generated below rather than written
# out seven times; nothing here is a model to copy, the finishes above are.
# A mono image is broadcast to (r, r, r) by the viewer and the export, so
# `band` reads the same value whichever image binds. The primaries are in
# preference order; a per-filter image binds to the finish whose `role`
# matches its filter. "Mosaic" is a pipeline's finished per-filter mosaic,
# "Master" the fallback while a stack's post-processing is still building.
_NARROWBAND = ("Linear SHO", "Linear Narrowband Starless", "Mosaic Starless",
               "Post-Processed", "Channel", "Mosaic", "Master")
_BROADBAND = ("Linear RGB Starless", "Mosaic Starless",
              "Post-Processed", "Channel", "Mosaic", "Master")
_LUM = ("Linear L Starless", "Mosaic Starless",
        "Post-Processed", "Channel", "Mosaic", "Master")


def _channel(role: str, band: str, primaries: tuple):
    """Make the finish for one filter: Hubble's per-channel sliders (sky
    level, nebula level, stretch) on one band, the anchors measured from the
    image as Hubble's are."""
    def body(c, **k):
        x = ghs_pinned(getattr(c, band), k["sky" + role], k["sig" + role],
                        k["top" + role], k["level" + role], k["neb" + role],
                        k["str" + role])
        return vec3(x, x, x)

    kw = inspect.Parameter.KEYWORD_ONLY
    body.__name__ = role
    body.__doc__ = (f"The {role} channel alone through the pinned GHS stretch "
                    f"(sky level, nebula level, stretch), with no stars layer.")
    body.__signature__ = inspect.Signature([
        inspect.Parameter("c", inspect.Parameter.POSITIONAL_ONLY),
        inspect.Parameter("level" + role, kw, default=Param(0.04, -0.1, 0.2, step=0.005, label="sky level")),
        inspect.Parameter("neb" + role, kw, default=Param(1.0, 0.5, 1.5, step=0.01, label="nebula level")),
        inspect.Parameter("str" + role, kw, default=Param(5.0, 0.0, 10.0, step=0.05, label="stretch")),
        inspect.Parameter("sky" + role, kw, default=Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", kind="data")),
        inspect.Parameter("sig" + role, kw, default=Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", kind="data")),
        inspect.Parameter("top" + role, kw, default=Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", kind="data")),
    ])
    return finish(name=role, inputs=(primaries[0],),
                  alt_primaries=primaries[1:], role=role)(body)


for _role, _band in (("H", "g"), ("S", "r"), ("O", "b")):
    _channel(_role, _band, _NARROWBAND)
for _role, _band in (("R", "r"), ("G", "g"), ("B", "b")):
    _channel(_role, _band, _BROADBAND)
_channel("L", "r", _LUM)


@finish(name="Master", inputs=("Master",), role="none")
def master(c,
           blackpoint=Param(0.00496, 0.0, 0.1, step=0.03, label="black", scale="log"),
           whitepoint=Param(0.0089, 0.002, 1.0, step=0.03, label="white", scale="log"),
           midtones=Param(0.088, 0.01, 0.95, step=0.015, label="mid", scale="log")):
    """A filterless master (dark, bias): the autostretched integration."""
    return stretch(c, blackpoint, whitepoint, midtones)
