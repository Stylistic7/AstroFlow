"""Which frame stands for a stack in its previews."""
from types import SimpleNamespace

from decisions.subframe_selection import get_light_frames_sorted_by_stars


def _stack(frames):
    metadata = {
        name: SimpleNamespace(plate_solution=SimpleNamespace(num_stars=stars),
                              statistics=None if noise is None else SimpleNamespace(sky_rms=noise))
        for name, (stars, noise) in frames.items()
    }
    return SimpleNamespace(all_metadata=lambda: metadata, all_frames=lambda: list(metadata))


def test_more_stars_come_first():
    stack = _stack({"few": (800, 5.0), "many": (3000, 20.0)})
    assert get_light_frames_sorted_by_stars(stack) == ["many", "few"]


def test_frames_at_the_solvers_star_limit_are_ordered_by_the_quietest_sky():
    stack = _stack({"cloud": (5000, 17.6), "clear": (5000, 9.6), "haze": (5000, 12.0), "unmeasured": (5000, None)})
    assert get_light_frames_sorted_by_stars(stack) == ["clear", "haze", "cloud", "unmeasured"]
