"""Slider groups: one argument that brings its sliders, one heading, and the
math behind a call."""
import numpy as np
import pytest

from finishes.framework import Color, FinishDefinitionError, Param, finish, sliders
from finishes.registry import refresh_finishes
from finishes.sliders import PinnedStretch, Stretch
from finishes.stdlib import vec3


@sliders
class Pair:
    """A test group: a gain and a colour."""
    group = "Look"
    gain: Param = Param(1.0, 0.0, 2.0, step=0.1, label="gain", help="How much")
    tint: Color = Color((1.0, 0.5, 0.0), label="tint")

    def __call__(self, c):
        return self.tint * c.r * self.gain


def test_a_group_expands_to_one_slider_per_field_under_its_heading():
    @finish(name="_t_group", inputs=("Linear RGB",))
    def t(c, look=Pair(gain=1.5), k=Param(1.0, 0.0, 2.0)):
        return look(c) * k
    refresh_finishes()
    authored = [p for p in t.params if not p.builtin]
    assert [p.name for p in authored] == ["look_gain", "look_tint_r", "look_tint_g", "look_tint_b", "k"]
    gain = authored[0]
    assert gain.default == 1.5 and gain.group == "Look" and gain.help == "How much" and gain.hi == 2.0
    assert all(p.kind == "color" and p.group == "Look" and p.label == "tint" for p in authored[1:4])
    src = np.full((2, 2, 3), 0.5, np.float32)
    out = t.bake([src], {"look_tint_g": 0.2})
    assert np.allclose(out[0, 0], (0.75, 0.15, 0.0))          # 0.5 * 1.5 * (1, 0.2, 0)
    assert np.allclose(out, t.interpret([src], {"look_tint_g": 0.2}))
    assert "look_gain: f32" in t.wgsl


def test_the_argument_name_is_the_heading_and_the_band_stamps_every_slider():
    @finish(name="_t_band", inputs=("Linear SHO",))
    def t(nb, h=PinnedStretch(band="g")):
        x = h(nb)
        return vec3(x, x, x)
    refresh_finishes()
    ps = {p.name: p for p in t.params if not p.builtin}
    assert set(ps) == {"h_level", "h_nebula", "h_strength", "h_sky", "h_sigma", "h_top"}
    assert all(p.group == "h" and p.band == "g" for p in ps.values())
    assert ps["h_sky"].kind == "data" and ps["h_sky"].seed == "sky" and ps["h_strength"].default == 5.0
    rng = np.random.default_rng(1)
    nb = (0.005 + rng.random((4, 4, 3)) * 0.004).astype(np.float32)
    other = nb.copy()
    other[..., 0] *= 3                                        # the body read band g only
    assert np.array_equal(t.bake([nb]), t.bake([other]))
    assert np.abs(t.bake([nb]) - t.interpret([nb])).max() < 1e-5


def test_seeds_are_read_by_seed_and_band_and_clamped_to_the_range():
    @finish(name="_t_seed", inputs=("Linear RGB Starless",))
    def t(c, tone=Stretch(), r=PinnedStretch(band="r"), b=PinnedStretch(band="b")):
        return tone(c) * r(c) * b(c)
    refresh_finishes()

    def band(sky):
        return {"black": sky - 1e-4, "white": 0.02, "mid": 0.1, "sky": sky, "sigma": 1e-5, "high": 0.02}
    table = {"bands": [band(0.004), band(0.005), band(0.006)], "pooled": band(0.005),
             "floor": 0.003, "star_white": 0.02}
    v = t.seeds(table)
    assert v["r_sky"] == 0.004 and v["b_sky"] == 0.006 and v["tone_black"] == 0.005 - 1e-4
    assert v["trim_floor"] == 0.003 and "r_level" not in v
    assert t.seeds({**table, "bands": [band(0.007)]})["b_sky"] == 0.007   # one band serves every band
    assert t.seeds({**table, "floor": 5.0})["trim_floor"] == 1.0          # clamped to the slider's range


def test_a_default_that_is_not_a_slider_is_refused_naming_the_three_kinds():
    with pytest.raises(FinishDefinitionError, match=r"Param.*Color.*@sliders"):
        @finish(name="_t_bad", inputs=("Linear RGB",))
        def t(c, k=0.5):
            return c * k
    refresh_finishes()
