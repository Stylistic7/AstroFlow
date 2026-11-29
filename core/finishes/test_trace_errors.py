"""A finish that uses Python's own control flow, NumPy or a plain-number
conversion on a pixel value fails to load with a message that names what
to write instead. These are the mistakes a newcomer makes first."""
import math

import numpy as np
import pytest

from finishes.framework import Param, finish
from finishes.stdlib import saturate
from finishes.tracer import FinishTraceError


def _load(body):
    with pytest.raises(FinishTraceError) as e:
        finish(name=body.__name__, inputs=("Linear RGB Starless",))(body)
    return str(e.value)


def test_an_if_on_a_pixel_points_at_where():
    def branches(c, k=Param(0.5, 0, 1)):
        return c if c.r > k else c * 2
    assert "where(condition, value_if_true, value_if_false)" in _load(branches)


def test_numpy_on_a_pixel_points_at_the_stdlib_helpers():
    def numpy_sqrt(c, k=Param(0.5, 0, 1)):
        return saturate(np.sqrt(c) * k)
    assert "finishes.stdlib" in _load(numpy_sqrt) and "NumPy" in _load(numpy_sqrt)


def test_a_loop_over_a_colour_points_at_the_bands():
    def loops(c, k=Param(0.5, 0, 1)):
        return sum(band for band in c)
    assert ".r .g .b" in _load(loops)


def test_a_plain_number_conversion_points_at_the_stdlib_helpers():
    def converts(c, k=Param(0.5, 0, 1)):
        return c * math.log(k)
    assert "math.*" in _load(converts) and "finishes.stdlib" in _load(converts)


def test_a_list_in_the_arithmetic_is_named():
    def lists(c, k=Param(0.5, 0, 1)):
        return c * [1, 2, 3]
    assert _load(lists).startswith("a list cannot take part in a finish's arithmetic")
