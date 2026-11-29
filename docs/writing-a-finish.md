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
from finishes.sliders import Stretch


@finish(name="My RGB", inputs=("Linear RGB Starless", "Linear RGB Stars"),
        optional=("Linear RGB Stars",))
def my_rgb(starless, stars,
           star_s=Param(1.0, 0.0, 2.0, step=0.1, label="stars",
                        help="How much of the stars layer to add: 1 is the plain photo"),
           tone=Stretch()):
    """Stars added onto the starless layer, then one stretch for all three channels."""
    return tone(starless + star_s * stars)
```

- The positional arguments are the **images** the finish reads, named in
  `inputs`. Each is a vector with `.r .g .b`; a mono image repeats its one
  band three times. The first input gives the picture its geometry and cannot
  be optional.
- The keyword arguments are the **sliders**. A `Param(default, low, high)` is
  one slider, with a `step`, a `label`, a `help` sentence for its tooltip, a
  `group` heading and `scale="log"` for a range that spans decades. A
  `Color((r, g, b))` is a colour picker. A **slider group** such as
  `Stretch()` is one argument that brings several sliders under one heading
  and does its own math when called.
- The body is **arithmetic on pixels**: `+ - * /`, `**`, comparisons, and the
  helpers in `finishes/stdlib.py`: `mtf` (midtones curve), `saturate` (clamp
  to 0..1), `clamp`, `mix`, `dot`, `screen`, `where(condition, a, b)`,
  `minimum`, `maximum`, `exp`, `log`, `sqrt`, `absolute`, `vec3`,
  `replace_lightness`, and the groups' own math `stretch`, `ghs_pinned` and
  `stars_layer`.

## Slider groups

`finishes/sliders.py` has the three the built-ins are made of:

- `Stretch`: black point, white point, midtones. Linked over the whole colour
  when it has no band, which keeps hue; on one band with `band="r"`.
- `PinnedStretch`: one channel's sky level, nebula level and stretch, with the
  sky and a bright level measured from the image so each slider moves only
  its own thing. Hubble is three of these and a `StarsLayer`.
- `StarsLayer`: how much star to add back, the stars' midtones, their white.

A group takes `band=` ("r", "g" or "b") when it works on one band of the
input, and `group=` for the heading the viewer shows. A plain number in place
of a slider changes only its default: `PinnedStretch(band="r", group="SII",
strength=4.0)`. In the viewer its sliders are named `<argument>_<field>`,
`s_level` for example, which is also the name a saved look stores.

To make a group of your own, decorate a class with `@sliders`, give it
`Param` or `Color` fields with their defaults and a docstring, and put the
math in `__call__`. The body of a finish receives an instance whose fields
hold the live values.

```python
from finishes.framework import Param, sliders
from finishes.stdlib import saturate


@sliders
class Gamma:
    """A gamma curve on whatever it is given."""
    power: Param = Param(0.5, 0.1, 2.0, step=0.05, label="gamma",
                         help="Below 1 lifts the faint parts")

    def __call__(self, x):
        return saturate(x) ** self.power
```

## Starting values from the image

A slider with a `seed` starts at a measurement of the image rather than at
its default, so a finish opens looking right on any picture: `"black"`,
`"white"` and `"mid"` are the stretch solved from the sky level and a bright
level; `"sky"`, `"sigma"` and `"high"` are those measurements themselves;
`"star_white"` is the level a bright star maps to; `"floor"` the coverage
floor under which a pixel is no data. The slider's `band` says which band of
the input it is measured on, pooled over all three when empty. A measured
value the user should never move is a slider with `kind="data"`: passed to
the shader, never shown.

## What a body cannot do, and why

The body is traced into a GPU shader when AstroFlow starts, and run on NumPy
arrays for exports. So it cannot branch with `if`, `and` or `or` on pixel
values, cannot loop over pixels, and cannot call NumPy itself. Write a branch
as `where(x < sp, a, b)`. A finish that breaks these rules fails when it loads,
with a message saying what to write instead, and the other finishes still
appear.

## Reading the built-ins

Start with `rgb`, then `hubble`, which is the same idea with one
`PinnedStretch` per channel, then the groups in `finishes/sliders.py`. The
"Notes" comments after a function hold the measurements behind its choices.

## Sharing code

The Finishes page shows every finish present and the file behind it. Click a
row to read the file and copy it, into a forum post for example; Import
pastes code back into `~/AstroFlow/finishes/`, where it loads at the next start. Nothing
runs when you paste. A file that reaches beyond AstroFlow's own framework
(it runs other programs, reads or writes files on its own, uses the network,
loads code dynamically, or imports a package AstroFlow does not ship) is
listed but held back until you allow it: that file as it is now (an edit asks
again), or every installed file at once with the switch on the Options page
in the menu. The verdict names what the file reaches for, so you can decide with
your eyes open; it reads the file's own code and is a tripwire, not a sandbox.
