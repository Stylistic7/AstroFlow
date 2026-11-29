"""The slider groups the built-in finishes are made of; import them into
your own finish. Each is one argument that brings its sliders with their
ranges, where each starts from the image, and the math that uses them:

    from finishes.sliders import PinnedStretch, StarsLayer

    @finish(name="My Hubble", inputs=("Linear SHO", "Linear RGB Stars"),
            optional=("Linear RGB Stars",))
    def my_hubble(nb, stars, s=PinnedStretch(band="r", group="SII"),
                  h=PinnedStretch(band="g", group="Hα"),
                  o=PinnedStretch(band="b", group="OIII"), star=StarsLayer()):
        return screen(vec3(s(nb), h(nb), o(nb)), star(stars))

A group's `band` is the band of the input it reads, "r", "g" or "b", and
the band its measured values come from; a mono image repeats its one band
three times, so any band reads it. `group` is the heading in the viewer.
To make a group of your own, see `finishes.framework.sliders`.
"""
from finishes.framework import Param, sliders
from finishes.stdlib import ghs_pinned, stars_layer, stretch


@sliders
class Stretch:
    """The plain stretch: black point, white point, midtones (PixInsight's
    STF). Seeded from the image: black just under the sky, white at a bright
    anchor, midtones so the sky lands on a dark grey. Applied to one band
    when the group has one, else to the whole colour, which keeps hue."""
    black: Param = Param(0.00496, 0.0, 0.1, step=0.03, label="black", scale="log", seed="black",
                         help="Everything darker than this is black")
    white: Param = Param(0.0089, 0.002, 1.0, step=0.03, label="white", scale="log", seed="white",
                         help="Everything brighter than this is white")
    mid: Param = Param(0.088, 0.01, 0.95, step=0.015, label="mid", scale="log", seed="mid",
                       help="The midtones curve: lower lifts the faint parts more")

    def __call__(self, image):
        x = getattr(image, self.band) if self.band else image
        return stretch(x, self.black, self.white, self.mid)


@sliders
class PinnedStretch:
    """One channel through the pinned GHS stretch: the sky lands exactly on
    `level`, the bright anchor exactly on `nebula`, and `strength` says how
    hard the curve lifts what lies between, so each slider moves only its
    own thing. `sky`, `sigma` and `top` are measured from the image and
    never shown."""
    level: Param = Param(0.04, -0.1, 0.2, step=0.005, label="sky level",
                         help="Where the sky lands on screen; below zero the sky goes black")
    nebula: Param = Param(1.0, 0.5, 1.5, step=0.01, label="nebula level",
                          help="Where the brightest nebula lands; above one it clips to white")
    strength: Param = Param(5.0, 0.0, 10.0, step=0.05, label="stretch",
                            help="How hard the curve lifts the faint signal")
    sky: Param = Param(0.005, 0.0, 0.05, step=0.03, label="sky", scale="log", kind="data", seed="sky")
    sigma: Param = Param(3e-5, 1e-7, 1e-2, step=0.03, label="noise σ", scale="log", kind="data", seed="sigma")
    top: Param = Param(0.0089, 0.001, 0.5, step=0.03, label="bright anchor", scale="log", kind="data", seed="high")

    def __call__(self, image):
        x = getattr(image, self.band) if self.band else image
        return ghs_pinned(x, self.sky, self.sigma, self.top, self.level, self.nebula, self.strength)


@sliders
class StarsLayer:
    """The RGB stars, stretched and ready to screen over a palette: `amount`
    for how much star to add back (1 is the plain photo's), `mid` for the
    stars' own midtones, `white` the level a bright star maps to, measured
    from the image."""
    group = "Stars"
    amount: Param = Param(1.0, 0.0, 2.0, step=0.1, label="stars", help="How much of the stars layer to add back")
    mid: Param = Param(0.25, 0.05, 0.95, step=0.03, label="star mid", scale="log",
                       help="The stars' own midtones curve")
    white: Param = Param(0.0089, 0.001, 0.5, step=0.03, label="star white", scale="log", seed="star_white",
                         help="The star brightness that maps to white")

    def __call__(self, stars):
        return stars_layer(stars, self.amount, self.mid, self.white)
