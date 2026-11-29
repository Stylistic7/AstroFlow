# Writing a finish

A finish is how a linear image becomes the picture on screen: a stretch, a
palette, stars added back. The viewer applies it live, so every slider moves
the picture at once, and the same function makes the exported file. The
built-in finishes are in `core/finishes/stock.py`; yours go in
`~/AstroFlow/finishes/` and appear in the viewer's finish menu the next time
AstroFlow starts.

## The shape of a finish

```python
from finishes.framework import Param, finish
from finishes.stdlib import maximum, mtf, saturate


@finish(name="My RGB", inputs=("Linear RGB Starless", "Linear RGB Stars"),
        optional=("Linear RGB Stars",))
def my_rgb(starless, stars,
           star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars"),
           blackpoint=Param(0.00496, 0.0, 0.1, step=0.03, label="black", scale="log"),
           whitepoint=Param(0.0089, 0.002, 1.0, step=0.03, label="white", scale="log"),
           midtones=Param(0.088, 0.01, 0.95, step=0.015, label="mid", scale="log")):
    """Stars added onto the starless layer, then one stretch for all three channels."""
    c = starless + star_s * stars
    return mtf(saturate((c - blackpoint) / maximum(whitepoint - blackpoint, 1e-6)), midtones)
```

- The positional arguments are the **images** the finish reads, named in
  `inputs`. Each is a vector with `.r .g .b`; a mono image repeats its one
  band three times. The first input gives the picture its geometry and cannot
  be optional.
- The keyword arguments are the **sliders**: `Param(default, low, high)`, with
  a `step`, a `label`, a `group` to put related sliders under one heading, and
  `scale="log"` for sliders that span decades. `Color((r, g, b))` is a colour
  picker.
- The body is **arithmetic on pixels**: `+ - * /`, `**`, comparisons, and the
  helpers in `finishes/stdlib.py`: `mtf` (midtones curve), `saturate` (clamp
  to 0..1), `clamp`, `mix`, `dot`, `screen`, `where(condition, a, b)`,
  `minimum`, `maximum`, `exp`, `log`, `sqrt`, `absolute`, `vec3`,
  `replace_lightness`, and the built-in finishes' own building blocks
  `stretch` (black point, white point, midtones), `stars_layer` and
  `ghs_pinned` (Hubble's per-channel stretch).

## What a body cannot do, and why

The body is traced into a GPU shader when AstroFlow starts, and run on NumPy
arrays for exports. So it cannot branch with `if`, `and` or `or` on pixel
values, cannot loop over pixels, and cannot call NumPy itself. Write a branch
as `where(x < sp, a, b)`. A finish that breaks these rules fails when it loads,
with a message saying so, and the other finishes still appear.

## Conventions the viewer understands

- Sliders named `blackpoint`, `whitepoint`, `midtones`, or `blackS`, `whiteS`,
  `midS` for a channel, start at values measured from the image.
- A slider with `kind="data"` is measured from the image and never shown: the
  sky level, the sky noise, a bright anchor. Hubble pins its stretch to these.
- Images come as a STARLESS and a STARS layer: `starless + star_s * stars` is
  the plain photo at `star_s` = 1 and the starless view at 0.
- A finish with the same name and primary input as a built-in replaces it.

## Reading the built-ins

Start with `rgb`, then `hubble_ghs`, which is the same idea applied to three
channels separately, which is why it has many sliders. The "Notes" comments
after a function hold the measurements behind its choices.
