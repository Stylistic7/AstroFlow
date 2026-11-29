"""The built-in finishes: how a linear image becomes the picture on screen.

A finish is a short function that turns one pixel of linear data into one
displayed colour. Its positional arguments are the images it reads (the
`inputs` named on the decorator, as `.r .g .b` vectors), its keyword
arguments are the sliders, and its body is ordinary arithmetic plus a few
helpers (`mtf`, `saturate`, `screen`, `where`, `vec3`, ...). AstroFlow runs
the same body two ways: traced into a GPU shader for the viewer, and on
NumPy arrays for exports. That is why a body cannot use `if`, loops or NumPy
calls directly; `where(condition, a, b)` is the branch.

Sliders come in groups (`finishes.sliders`): `Stretch` is black point, white
point and midtones; `PinnedStretch` is one channel's sky level, nebula level
and stretch; `StarsLayer` is the stars added back. A group is one argument,
its sliders appear under one heading, and calling it does its math, so a
palette is a few lines however many sliders it shows. A lone `Param` is a
slider on its own; a `Color` is a colour picker.

Start with `rgb` below: two images, one slider and one group, two lines of
math. Then `hubble`: the same idea, one `PinnedStretch` per channel. To make
your own, copy one into `~/AstroFlow/finishes/`, rename it, change the
math; a user finish with the same name and primary input replaces the
built-in one.

Two things worth knowing:
  * Images come as STARLESS + STARS layer pairs; `starless + amount * stars`
    is the plain photo at `amount` = 1, the starless view at 0. A missing
    stars layer reads as black. H-alpha is the `.g` band of the S, H, O
    narrowband layout.
  * Sliders with a `seed` start at values measured from the image (the sky,
    its noise, a bright level), so every finish opens looking right.

The order of the finishes below is the default-view preference: the first
one that binds for an object is the view it opens on.
"""
from __future__ import annotations

from finishes.framework import Color, Param, finish
from finishes.sliders import PinnedStretch, StarsLayer, Stretch
from finishes.stdlib import maximum, minimum, replace_lightness, saturate, screen, stretch, vec3


@finish(name="Hubble", inputs=("Linear SHO", "Linear RGB Stars"),
        alt_primaries=("Linear Narrowband Starless",),
        optional=("Linear RGB Stars",))
def hubble(nb, stars,
           s=PinnedStretch(band="r", group="SII (red)", strength=4.0),
           h=PinnedStretch(band="g", group="Hα (green)", strength=4.0),
           o=PinnedStretch(band="b", group="OIII (blue)", strength=4.0),
           star=StarsLayer(),
           scnr=Param(0.9, 0.0, 1.0, step=0.1, label="green→gold", group="Colour",
                      help="How far green is pulled toward gold")):
    """Hubble palette: R from SII, G from H-alpha, B from OIII, each through
    its own pinned stretch; green pulled toward gold; the stars on top."""
    r, g, b = s(nb), h(nb), o(nb)
    g = minimum(g, (1.0 - scnr) * g + scnr * 0.5 * (r + b))
    return screen(vec3(r, g, b), star(stars))


@finish(name="Emission Hues", inputs=("Linear SHO", "Linear RGB Stars"),
        alt_primaries=("Linear Narrowband Starless",),
        optional=("Linear RGB Stars",))
def emission_hues(nb, stars,
                  scale=Param(0.7, 0.1, 2.0, step=0.01, label="overall scale",
                              help="A plain gain on the summed colour"),
                  s_colour=Color((1.0, 0.0, 0.0), label="colour", group="SII"),
                  s=PinnedStretch(band="r", group="SII"),
                  h_colour=Color((1.0, 0.667, 0.0), label="colour", group="Hα"),
                  h=PinnedStretch(band="g", group="Hα"),
                  o_colour=Color((0.0, 0.75, 1.0), label="colour", group="OIII"),
                  o=PinnedStretch(band="b", group="OIII"),
                  star=StarsLayer()):
    """Each emission line in its own colour, weighted by its stretched
    intensity, and the three ADDED: every line keeps its structure where it
    emits and overlaps blend. A pixel whose sum passes 1 is scaled down by
    its own largest component, which keeps its hue."""
    c = (s_colour * s(nb) + h_colour * h(nb) + o_colour * o(nb)) * scale
    c = c / maximum(maximum(maximum(c.r, c.g), c.b), 1.0)
    return screen(c, star(stars))


@finish(name="Foraxx", inputs=("Linear SHO", "Linear RGB Stars"),
        alt_primaries=("Linear Narrowband Starless",),
        optional=("Linear RGB Stars",))
def foraxx(nb, stars,
           s=Stretch(band="r", group="SII"),
           h=Stretch(band="g", group="Hα"),
           o=Stretch(band="b", group="OIII"),
           star=StarsLayer(),
           scnr=Param(0.9, 0.0, 1.0, step=0.1, label="green→gold", group="Colour",
                      help="How far green is pulled toward gold")):
    """Foraxx dynamic palette: the weights depend on the pixel. With
    `~x = 1 - x`: R = (O^~O)·S + ~(O^~O)·H, G blends H and O by (O·H)^~(O·H),
    B = O. Each channel is saturated first so pow never sees a negative."""
    s, h, o = saturate(s(nb)), saturate(h(nb)), saturate(o(nb))
    wr = o ** (1.0 - o)
    r = wr * s + (1.0 - wr) * h
    m = o * h
    wg = m ** (1.0 - m)
    g = wg * h + (1.0 - wg) * o
    g = minimum(g, (1.0 - scnr) * g + scnr * 0.5 * (r + o))
    return screen(vec3(r, g, o), star(stars))


@finish(name="RGB", inputs=("Linear RGB Starless", "Linear RGB Stars"),
        optional=("Linear RGB Stars",))
def rgb(starless, stars,
        star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars",
                     help="How much of the stars layer to add: 1 is the plain photo"),
        tone=Stretch()):
    """The broadband colour photo: stars added onto the starless layer, then
    ONE stretch for all three channels, so the stretch never shifts hue."""
    return tone(starless + star_s * stars)


@finish(name="LRGB",
        inputs=("Linear RGB Starless", "Linear RGB Stars",
                "Linear L Starless", "Linear L Stars"),
        optional=("Linear RGB Stars", "Linear L Stars"))
def lrgb(starless, stars, lum, lum_stars,
         star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars",
                      help="How much of the stars layers to add, in colour and in luminance alike"),
         tone=Stretch(),
         lum_mid=Param(0.088, 0.01, 0.95, step=0.015, label="L mid", scale="log",
                       help="The luminance's own midtones curve"),
         chroma=Param(1.2, 0.0, 3.0, step=0.1, label="chroma", help="Colour saturation")):
    """LRGB combination: colour from the stretched RGB layers, lightness
    replaced by the separately stretched luminance (in CIE Lab)."""
    c = tone(starless + star_s * stars)
    la = stretch(lum.r + star_s * lum_stars.r, tone.black, tone.white, lum_mid)
    return replace_lightness(c, la, chroma)


@finish(name="HaLRGB",
        inputs=("Linear RGB Starless", "Linear RGB Stars",
                "Linear Narrowband Starless", "Linear L Starless"),
        optional=("Linear RGB Stars",))
def halrgb(starless, stars, nb, lum,
           star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars"),
           ha_k=Param(0.4, 0.0, 2.0, step=0.1, label="Hα→R", help="How much H-alpha goes into red"),
           ha_q=Param(0.0, 0.0, 1.0, step=0.05, label="continuum",
                      help="How much of the red continuum to subtract from the H-alpha first"),
           tone=Stretch(),
           lum_mid=Param(0.088, 0.01, 0.95, step=0.015, label="L mid", scale="log"),
           chroma=Param(1.2, 0.0, 3.0, step=0.1, label="chroma")):
    """The galaxy special: H-alpha line flux into R, with its continuum
    subtracted live, then the LRGB combination. The L stars ride in as a
    proxy, the RGB stars' mean added to the luminance, because all four
    image slots are spent."""
    c = starless + star_s * stars
    r2 = c.r + ha_k * maximum(nb.g - ha_q * c.r, 0.0)
    c = tone(vec3(r2, c.g, c.b))
    star_l = star_s * (stars.r + stars.g + stars.b) / 3.0
    la = stretch(lum.r + star_l, tone.black, tone.white, lum_mid)
    return replace_lightness(c, la, chroma)


# ── the single-channel finishes: H, S, O, R, G, B, L ─────────────────────
# One filter alone through the pinned stretch, no stars layer. Seven
# finishes share one body, so they are made below rather than written out
# seven times. A mono image is broadcast to (r, r, r) by the viewer and the
# export, so the group's band reads it whichever image binds. The primaries
# are in preference order; a per-filter image binds to the finish whose
# `role` matches its filter. "Mosaic" is a pipeline's finished per-filter
# mosaic, "Master" the fallback while a stack's post-processing is building.
_NARROWBAND = ("Linear SHO", "Linear Narrowband Starless", "Mosaic Starless",
               "Post-Processed", "Channel", "Mosaic", "Master")
_BROADBAND = ("Linear RGB Starless", "Mosaic Starless",
              "Post-Processed", "Channel", "Mosaic", "Master")
_LUM = ("Linear L Starless", "Mosaic Starless",
        "Post-Processed", "Channel", "Mosaic", "Master")


def _channel(role: str, band: str, primaries: tuple):
    """The finish for one filter: a `PinnedStretch` on one band, shown grey."""
    def body(c, tone=PinnedStretch(band=band)):
        x = tone(c)
        return vec3(x, x, x)
    body.__name__ = role
    body.__doc__ = (f"The {role} channel alone through the pinned stretch "
                    f"(sky level, nebula level, stretch), with no stars layer.")
    return finish(name=role, inputs=(primaries[0],),
                  alt_primaries=primaries[1:], role=role)(body)


for _role, _band in (("S", "r"), ("H", "g"), ("O", "b")):
    _channel(_role, _band, _NARROWBAND)
for _role, _band in (("R", "r"), ("G", "g"), ("B", "b")):
    _channel(_role, _band, _BROADBAND)
_channel("L", "r", _LUM)


@finish(name="Master", inputs=("Master",), role="none")
def master(c, tone=Stretch()):
    """A filterless master (dark, bias): the autostretched integration."""
    return tone(c)
