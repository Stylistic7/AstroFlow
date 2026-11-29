"""User-authored display finishes — Python traced to WGSL.

A *finish* is a short per-pixel Python function that turns the linear scene
formats (Linear RGB, Linear RGB Stars, Linear Narrowband, Linear L, Linear
SHO) into a display-ready colour image. ONE definition drives everything:

  * traced once at import with symbolic proxies → the WGSL the viewer runs
    live, with every `Param` a slider/uniform;
  * evaluated directly on numpy arrays → the server-side baker (previews,
    exports).

Drop a file in `~/AstroFlow/finishes/` to add or REPLACE a look (same
name + primary input overrides a stock finish). You are running that
Python — read what you install. Author surface:

    from finishes import finish, Param, PinnedStretch, vec3

    @finish(name="My HOO", inputs=("Linear Narrowband Starless",))
    def my_hoo(nb, h=PinnedStretch(band="g", group="Hα"), o=PinnedStretch(band="b", group="OIII")):
        return vec3(h(nb), o(nb), o(nb))

Params are SYMBOLIC at trace time (they become GPU uniforms — the slider
moves them without re-tracing), so `if some_param:` raises; per-pixel
branching is `where(cond, a, b)`. See docs/writing-a-finish.md.
"""
from finishes.framework import Color, Param, finish, sliders
from finishes.sliders import PinnedStretch, StarsLayer, Stretch
from finishes.stdlib import (
    absolute, clamp, dot, exp, ghs_pinned, log, maximum, minimum, mix, mtf, saturate,
    screen, sqrt, stars_layer, stretch, replace_lightness, vec3, where,
)

__all__ = [
    "Color", "Param", "finish", "sliders",
    "PinnedStretch", "StarsLayer", "Stretch",
    "absolute", "clamp", "dot", "exp", "ghs_pinned", "log", "maximum", "minimum", "mix",
    "mtf", "saturate", "screen", "sqrt", "stars_layer", "stretch", "replace_lightness", "vec3",
    "where",
]
