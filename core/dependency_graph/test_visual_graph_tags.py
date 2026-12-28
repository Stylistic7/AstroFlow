"""Every snapshot node carries, besides the filters, the targets and the
stacks whose ancestor closure reaches it: `SLICE_TAGS`, which the per-object
graph slices in `web_server/backend/compute_graphs.py` prune on. Pure: fake
objects shaped like a Stack (runs inside), a Target (stacks inside) and a
Mosaic (targets inside, numbered panels), and plain functions as tasks."""
from dataclasses import dataclass
from types import SimpleNamespace

from dependency_graph.classes import Node
from dependency_graph.visual_graph import SLICE_TAGS, _membership, to_visual_graph


@dataclass(frozen=True)
class _Stack:
    stable_hash: str
    filter: str
    contents: tuple = ()


def _Target(id: str, stack_ids: tuple):
    """A Target by type alone -- what the slicer asks -- with the fields it
    and the node hashing read."""
    from targets.types import Target
    t = object.__new__(Target)
    t.__dict__.update(stable_hash=id, content_hash=id, stack_ids=stack_ids)
    return t


@dataclass(frozen=True)
class _Mosaic:
    id: str
    target_ids: tuple

    def panel_numbers(self):
        return {t: i + 1 for i, t in enumerate(self.target_ids)}


def calibrate(stack):
    return stack


def integrate(stack, master):
    return stack


def merge_channel(target, filter, master):
    return target


def merge_mosaic(mosaic, filter, *panels):
    return mosaic


def _node(fn, *args):
    return Node(SimpleNamespace(_function=fn), *args)


def test_targets_and_stacks_tag_their_own_ops_and_everything_upstream():
    s1, s2 = _Stack("s1", "H"), _Stack("s2", "H")
    t1, t2 = _Target("t1", ("s1",)), _Target("t2", ("s2",))
    m = _Mosaic("m", ("t1", "t2"))
    cal1, int1, ch1 = _node(calibrate, s1), _node(integrate, s1), _node(merge_channel, t1, "H")
    cal2, int2, ch2 = _node(calibrate, s2), _node(integrate, s2), _node(merge_channel, t2, "H")
    merge = _node(merge_mosaic, m, "H")
    vg = to_visual_graph({int1: [cal1], ch1: [int1], int2: [cal2], ch2: [int2], merge: [ch1, ch2]})
    vn = {v.canonical: v for v in vg}

    stacks = _membership(vg, "stacks")
    assert stacks[vn[cal1]] == {"s1"} and stacks[vn[int1]] == {"s1"}
    assert stacks[vn[cal2]] == {"s2"}
    assert stacks[vn[ch1]] == set(), "a channel merge is downstream of its stack, not part of it"
    assert stacks[vn[merge]] == set()

    targets = _membership(vg, "targets")
    assert targets[vn[cal1]] == {"t1"} and targets[vn[int1]] == {"t1"} and targets[vn[ch1]] == {"t1"}
    assert targets[vn[ch2]] == {"t2"}
    assert targets[vn[merge]] == set(), "a mosaic is not a target; its merge belongs to no panel"

    filters = _membership(vg, "filters")
    assert filters[vn[merge]] == {"H"} and filters[vn[cal1]] == {"H"}


def test_a_shared_ancestor_belongs_to_every_object_downstream_of_it():
    s1, s2 = _Stack("s1", "O"), _Stack("s2", "O")
    shared = _node(calibrate, "master-flat")        # carries no stack: a flat both stacks use
    int1, int2 = _node(integrate, s1), _node(integrate, s2)
    vg = to_visual_graph({int1: [shared], int2: [shared]})
    vn = {v.canonical: v for v in vg}
    stacks = _membership(vg, "stacks")
    assert stacks[vn[shared]] == {"s1", "s2"}
    assert stacks[vn[int1]] == {"s1"} and stacks[vn[int2]] == {"s2"}


def viewbox(*geometries):
    return geometries


def geometry(target, filter):
    return target


def place(mosaic, target, filter, viewbox):
    return target


def test_a_fan_in_does_not_hand_one_panel_the_other_panels_chains():
    """The mosaic's viewbox is fed by every panel's geometry, and every panel's
    placement reads the viewbox. The walk up from one panel's placement may
    cross the viewbox, which carries no target, but must stop at the other
    panels' geometry: a node that carries another target is that target's."""
    t1, t2 = _Target("t1", ("s1",)), _Target("t2", ("s2",))
    m = _Mosaic("m", ("t1", "t2"))
    g1, g2 = _node(geometry, t1, "H"), _node(geometry, t2, "H")
    vb = _node(viewbox)
    p1, p2 = _node(place, m, t1, "H"), _node(place, m, t2, "H")
    vg = to_visual_graph({vb: [g1, g2], p1: [vb], p2: [vb]})
    vn = {v.canonical: v for v in vg}
    targets = _membership(vg, "targets")
    assert targets[vn[p1]] == {"t1"} and targets[vn[g1]] == {"t1"}
    assert targets[vn[vb]] == {"t1", "t2"}, "the viewbox is an input of both placements"
    assert targets[vn[g2]] == {"t2"}, "t1's walk showed the viewbox but did not follow it"


def sky_flat(*solved):
    return solved


def solve(master):
    return master


def post_calibrate(stack, solved):
    return stack


def flat_gain(stack, flat):
    return stack


def test_a_shared_input_built_from_other_stacks_is_shown_but_not_followed():
    """A night-sky flat is built from other stacks' solved masters and read by
    many stacks' gain fits. A stack's slice holds the flat, as the input it
    is, and nothing of the stacks the flat was built from; nor does the
    target's slice, whose stacks they are not."""
    s1, s2, s3 = _Stack("s1", "H"), _Stack("s2", "H"), _Stack("s3", "H")
    t1 = _Target("t1", ("s1",))
    int2, int3 = _node(integrate, s2, None), _node(integrate, s3, None)
    sol2, sol3 = _node(solve, "m2"), _node(solve, "m3")
    cal2 = _node(post_calibrate, s2, None)
    flat = _node(sky_flat)
    gain1, gain2 = _node(flat_gain, s1, None), _node(flat_gain, s2, None)
    int1 = _node(integrate, s1, None)
    ch1 = _node(merge_channel, t1, "H", None)
    vg = to_visual_graph({
        sol2: [int2], sol3: [int3], cal2: [sol2], flat: [sol2, sol3],
        gain1: [flat], gain2: [flat], int1: [gain1], ch1: [int1],
    })
    vn = {v.canonical: v for v in vg}
    stacks = _membership(vg, "stacks")
    assert stacks[vn[flat]] == {"s1", "s2"}, "the flat is an input of both gain fits, followed by neither"
    assert stacks[vn[int2]] == {"s2"} and stacks[vn[int3]] == {"s3"}
    assert "s1" not in stacks[vn[sol2]] and "s1" not in stacks[vn[int2]], "s1's walk stopped at the flat"
    assert stacks[vn[sol2]] == {"s2"}, "s2's solved master is read by s2's own calibration"
    targets = _membership(vg, "targets")
    assert targets[vn[gain1]] == {"t1"} and targets[vn[flat]] == {"t1"}
    assert targets[vn[sol2]] == set() and targets[vn[int2]] == set(), "other stacks' work is no panel's"


def colour(mosaic, *channels):
    return mosaic


colour._tap_filter = "RGB"


def test_a_node_says_which_panel_frames_or_filter_it_is_for():
    from dependency_graph.visual_graph import _node_description

    def frames(image_type, filter, exposure):
        return SimpleNamespace(contents=(), image_type=image_type, filter=filter, exposure=exposure)
    assert _node_description(_node(integrate, frames("light", "H", 300.0))) == "light H 300 s"
    assert _node_description(_node(integrate, frames("dark", "none", 300.0))) == "dark 300 s"
    assert _node_description(_node(integrate, frames("light", "Ha", 1800.0))) == "light Ha 1800 s"
    assert _node_description(_node(integrate, frames("flat", "O", 0.216666))) == "flat O 0.217 s"
    assert _node_description(_node(integrate, frames("bias", None, 0.0001))) == "bias"
    assert _node_description(_node(calibrate)) is None


def test_a_panels_step_names_its_panel_and_a_mosaic_wide_step_names_none():
    """A mosaic is named after its oldest panel: the two have one id."""
    from dependency_graph.visual_graph import _node_description
    m = _Mosaic("t1", ("t1", "t2"))
    assert _node_description(_node(place, m, _Target("t1", ()), "H")) == "Panel 1 · H"
    assert _node_description(_node(place, m, _Target("t2", ()), "H")) == "Panel 2 · H"
    assert _node_description(_node(merge_mosaic, m, "S")) == "S"
    assert _node_description(_node(colour, m)) is None, "the tap's routing filter is not what it works on"
