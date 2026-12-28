"""What every mosaic pipeline shares, so a pipeline file can be short.

A pipeline file answers two questions and registers itself:

    def raw_master(stack, config):          # how one stack becomes a master
        return stacked_master(stack, config, integrate_with_siril)

    def post_processed_master(stack, config):   # and how that master is calibrated
        return calibrated_master(stack, config, raw_master, post_stack_calibrate)

    register("My Pipeline", post_processed_master)

Everything after the per-stack master is the same for every pipeline and
lives here: combining a filter's stacks into one channel, deconvolution and
star separation per panel, placing the panels on one canvas, merging them,
polishing the merged mosaic, and the colour images at the end. `register`
wires those shared steps around the recipes it is given and offers the
pipeline for stacks, targets, mosaics and the All-Sky Image, every master
of a filter on one HEALPix sky (`allsky.recipe`).

One optional recipe lets a pipeline differ further down: `channel`, a
`ChannelRecipe` saying how one filter's stacks become one channel master.
Without it PixInsight HDR-combines the post-processed masters; `oss_channel`
builds the open-source alternative from the two per-stack recipes.

Any PixInsight process (`pix.processes`) or Siril command (`siril`) is a
function a recipe calls on the master; consecutive calls run in one session
of the program (see docs/writing-a-pipeline.md).

Nothing in this module is a cached node: these functions describe how the
nodes connect (they run at trace time, in a fraction of a second), so a
change here never invalidates a product on disk by itself.
"""
import dataclasses
import sys
from typing import Callable, NamedTuple

from allsky.recipe import sky_filter
from allsky.sky import Sky
from astroflow.pipeline import pipeline
from dependency_graph.tracing import subgraph
from metadata.master_analysis import analyze_master
from metadata.solve_nodes import inherit_plate_solution, plate_solve_image, solved_channel
from mosaics.color.post_process import color_post_process, native_star_separation, panel_source_manifest
from mosaics.merging.oss import merge_images_oss, merge_scope, merge_stars_scope
from mosaics.merging.polish import polish_background
from mosaics.placement.astroflow import place_image
from mosaics.types import Mosaic
from mosaics.viewbox_measured import compute_viewbox_measured
from pipelines.parameters import fix
from stacks.calibration_selection import calibrate
from stacks.composite_stack import Stack
from stacks.foreign import foreign_geometry_master, foreign_post_processed_master, is_foreign
from stacks.master_identity import declare_master
from targets.target_channel import live_mosaic, live_target
from targets.merging.oss import calibrate_channel, hdr_merge_masters, merge_target_channel_oss
from targets.merging.pixinsight import merge_target_channel
from targets.types import Target


# ── the building blocks a pipeline file composes ─────────────────────────

class ChannelRecipe(NamedTuple):
    """How one filter's stacks become one channel master. `combine(target,
    filter, stacks, config)` builds the channel. `geometry(target, filter,
    stacks, config)`, when given, is the master the channel takes its plate
    solution from BEFORE calibration: the shared canvas is measured on those,
    so a channel refused at calibration (too few stars for the Gaia gain)
    loses only its own merges, not the canvas every channel of the object
    shares (2026-10-09: one refused B panel left all 17 Coalsack finishes
    absent)."""
    combine: Callable
    geometry: Callable | None = None


def stacked_master(stack, config, integrate, *extra_inputs):
    """One stack's raw master: its calibration masters (bias, dark, flat,
    each made with the same `integrate`), the integration of its frames,
    a plate solution, and the master's analysis written beside it.

    `integrate` is the stacking program's node: `integrate_with_siril`, or
    PixInsight's `stack_files`. `extra_inputs` are anything else the
    integration should receive, such as a site's sky-glow model."""
    master = plate_solve_image(integrate(
        stack, config, *calibrate(stack, config, integrate=integrate), *extra_inputs))
    analyze_master(master)
    return master


def calibrated_master(stack, config, raw_master, post_process):
    """The raw master after post-processing (`post_process` is the node:
    `post_stack_calibrate` for the Gaia gain, GraXpert and the pedestal, or
    PixInsight's `post_process_stack`), keeping the raw master's plate
    solution. A stack someone else shared arrives as a master already, so
    only the post-processing runs on it. The master's sidecar is told what
    the master is (`stacks.master_identity`), for whoever receives it shared."""
    if is_foreign(stack):
        return foreign_post_processed_master(stack, config, post_process)
    raw = raw_master(stack, config)
    master = inherit_plate_solution(post_process(stack, config, raw), raw)
    declare_master(stack, master, raw)
    return master


def longest_exposure_first(stacks):
    """The order stacks are HDR-combined in: the longest exposure first (it
    is the reference whose grid and plate solution the channel keeps), ties
    broken by the stable hash so the order never flaps."""
    return tuple(sorted(stacks, key=lambda s: (-float(s.exposure), str(s.stable_hash))))


def oss_channel(raw_master, post_processed_master):
    """The open-source way to make one filter's channel, from the pipeline's
    two per-stack recipes. Returns the `ChannelRecipe` for `register`.

    One stack: its post-processed master is the channel. Several stacks of
    one filter (different exposures, say): their RAW masters are HDR-combined,
    longest exposure first, and the combination is calibrated once as a whole.
    A shared (foreign) stack has no raw master here, so a channel holding one
    combines the post-processed masters instead and skips that second
    calibration, each input being calibrated already."""
    post_processed_master = subgraph(post_processed_master, unit=False)

    def channel(target, filter, stacks, config):
        if len(stacks) == 1:
            master = post_processed_master(stacks[0], config)
            return inherit_plate_solution(
                merge_target_channel_oss(target, filter, tuple(stacks), config, master), master)
        ordered = longest_exposure_first(stacks)
        if any(is_foreign(s) for s in ordered):
            masters = [post_processed_master(s, config) for s in ordered]
            return inherit_plate_solution(
                hdr_merge_masters(target, filter, ordered, config, *masters), masters[0])
        raws = [raw_master(s, config) for s in ordered]
        merged = inherit_plate_solution(hdr_merge_masters(target, filter, ordered, config, *raws), raws[0])
        return inherit_plate_solution(calibrate_channel(target, filter, ordered, config, merged), raws[0])

    def geometry(target, filter, stacks, config):
        """The channel's plate solution comes from its first raw master, so a
        channel refused at calibration still has a place on the canvas."""
        first = longest_exposure_first(stacks)[0]
        return foreign_geometry_master(first) if is_foreign(first) else raw_master(first, config)

    return ChannelRecipe(channel, geometry)


# ── the shared steps after the per-stack master ──────────────────────────

@subgraph(unit=False)
def channels_for_target(target, config, post_processed_master, channel=None):
    """Per-filter channel masters for one target. `post_processed_master` is
    the pipeline's per-stack recipe; a pipeline with its own `channel` recipe
    builds each channel with it, otherwise PixInsight HDR-combines the
    post-processed masters."""
    channels = {}
    for filter, stacks in target.channels(config.decisions).items():
        if channel is not None:
            channels[filter] = channel.combine(target, filter, stacks, config)
            continue
        masters = [post_processed_master(s, config) for s in stacks]
        channels[filter] = solved_channel(merge_target_channel(
            target, filter, stacks, config, *masters,
        ), masters)
    return channels


@subgraph
def merge_polish_scope(mosaic, filter, viewbox, config, targets, *layers):
    """`merge_scope` with a global background polish appended. The polish
    is the terminal: its output is the "Mosaic" tap and the source identity
    the colour tail's panel manifests fold in."""
    placed = [place_image(mosaic, target, filter, viewbox, config, layer)
              for target, layer in zip(targets, layers)]
    return polish_background(mosaic, filter, merge_images_oss(mosaic, filter, *placed))


class FeatheredMerge:
    """The default merge recipe: each layer's placed panels blended by
    distance to their edges and by depth (`mosaics/merging/oss.py`), the
    starless layer level-solved over the overlaps and, on multi-panel
    mosaics, polished; deconvolution per panel first.

    A merge recipe has `bxt` (deconvolve each panel before placing it) and
    two methods, `starless(...)` and `stars(...)`, each returning the
    presented handle of one filter's layer mosaic from `entries`, the
    panels' `(target, channel, starless, stars)` in merge order. The
    proper coadd (`mosaics.merging.coadd.ProperCoadd`) is the other one."""
    bxt = True

    def starless(self, mosaic, filter, viewbox, config, entries, polish):
        targets = tuple(t for t, _, _, _ in entries)
        layers = [s for _, _, s, _ in entries]
        # Multi-panel mosaics are polished. Targets skip it: a single panel
        # was already GraXpert-extracted per stack; a second global model
        # has nothing panel-relative to fix.
        scope = merge_polish_scope if polish else merge_scope
        return scope(mosaic, filter, viewbox, config, targets, *layers)

    def stars(self, mosaic, filter, viewbox, config, entries):
        # Merged with no level matching: offsets cancel in
        # `stars = channel − starless`.
        targets = tuple(t for t, _, _, _ in entries)
        return merge_stars_scope(mosaic, filter, viewbox, config, targets, *(s for _, _, _, s in entries))


FEATHER = FeatheredMerge()


def measured_viewbox(channels, single_panel: bool):
    """ONE canvas for the whole object, from the channels' MEASURED geometry.

    Recorded as a node over the PRE-BXT channel masters — same measured WCS
    as the BXT'd copies (BXT preserves geometry and the output is re-solved),
    but the canvas doesn't re-key when BXT settings change and doesn't wait
    on GPU work. Sorted for a deterministic arg order (the call hash folds
    it). The returned HANDLE threads through `merged_channels` (place +
    merge) and `color_post_process` (panel crops), so every stage shares one
    pixel grid; the runtime resolves it to a `Viewbox` carrying the same
    content_hash the handle predicts (the pure-Merkle result stamp)."""
    ordered = [channels[k] for k in sorted(channels)]
    return compute_viewbox_measured(
        "Master", single_panel,
        tuple(c.content_hash for c in ordered), *ordered)


def merged_channels(mosaic, targets_by_id, channels, config, viewbox, polish: bool = False,
                    bxt: bool = True, merge=None, order: tuple = (), separate: bool = True) -> tuple:
    """Per-filter LAYER mosaics: `({filter: starless}, {filter: stars})`.

    The native per-panel chain runs first, per (target, filter):
    deconvolution (when the recipe wants it) → star separation into a
    starless and a stars layer. The `merge` recipe (`FEATHER` by default;
    see `FeatheredMerge`) then places and merges both layers per filter.

    The panels merge in `order` (the mosaic's strips by default, plus any
    extra panels a pipeline admitted), which the variadic merge key folds,
    so changing it re-keys every channel. `viewbox` is the SHARED
    measured-geometry handle from `measured_viewbox`: one canvas across
    every filter and layer, so the colour tail combines them pixel by
    pixel. It resolves at runtime inside the scopes.

    `separate=False` skips the native chain: each channel is placed and
    merged as it is, stars included, in the starless layer's place, and no
    stars layer is made."""
    merge = merge or FEATHER
    order = tuple(order) or tuple(tid for strip in mosaic.strips for tid in strip)
    starless_out, stars_out = {}, {}
    for filter in mosaic.filters:
        entries = []
        for tid in order:
            if (tid, filter) not in channels:
                continue
            channel = channels[(tid, filter)]
            starless, stars = (native_star_separation(targets_by_id[tid], filter, config, channel,
                                                      bxt=bxt and merge.bxt)
                               if separate else (channel, None))
            entries.append((targets_by_id[tid], channel, starless, stars))
        if not entries:
            continue
        starless_out[filter] = merge.starless(mosaic, filter, viewbox, config, entries, polish)
        if separate:
            stars_out[filter] = merge.stars(mosaic, filter, viewbox, config, entries)
    return starless_out, stars_out


def register(name: str, post_processed_master, channel: ChannelRecipe | None = None,
             panel_graxpert: bool = True, polish: bool = True, merge=None,
             admits_foreign: bool = False, rc_astro: bool = True) -> tuple:
    """Offer a pipeline under `name` for stacks, targets, mosaics and the
    All-Sky Image, built from its per-stack recipe `post_processed_master(
    stack, config)` and, optionally, its `channel` recipe (see
    `ChannelRecipe`) and its `merge` recipe (see `FeatheredMerge`, the
    default). Returns the four entry points.

    `admits_foreign=True` adds to a mosaic the shared masters' targets that
    overlap it, whatever their rig (`mosaics.neighbours`), as extra panels:
    the mosaic stays the user's own panels, so the same mosaic page shows
    this pipeline beside one without them; the canvas is the mosaic's own
    extent. A merge that admits other rigs' panels wants the proper coadd.

    `panel_graxpert=False` is the same pipeline with no background extraction
    on any master: each panel's gradients are left to the flats, the
    pedestal and the overlap level solve; the polish of the merged mosaic
    still runs. `polish=False` leaves the merged mosaic's background as the
    level solve made it (the PixInsight pipeline predates the polish).

    `rc_astro=False` is a pipeline that needs none of the RC Astro tools: no
    deconvolution, no star separation, no denoising. The panels are merged
    with their stars in them and the colour images are made from that."""
    post_processed_master = subgraph(post_processed_master, unit=False)
    geometry = channel.geometry if channel is not None else None
    # The pipeline is the FILE that calls register: that is where the
    # Pipelines page points and whose docstring describes it.
    caller = sys._getframe(1)
    home = {"file": caller.f_globals.get("__file__"), "line": caller.f_lineno,
            "doc": caller.f_globals.get("__doc__")}

    def _config(config):
        if panel_graxpert:
            return config
        fix(("extraction",))   # this pipeline's own choice: not the user's to change
        return dataclasses.replace(config, background_extraction=False)

    def _viewbox(targets, channels, config, single_panel):
        if geometry is None:
            return measured_viewbox(channels, single_panel)
        return measured_viewbox({(t.id, f): geometry(t, f, stacks, config)
                                 for t in targets
                                 for f, stacks in t.channels(config.decisions).items()},
                                single_panel)

    @pipeline(name, processes=Stack, home=home)
    def for_stack(stack, config):
        """One stack's post-processed master."""
        return post_processed_master(stack, _config(config))

    @pipeline(name, processes=Target, home=home)
    def for_target(target, config):
        """Per-filter channel masters plus the full colour tail — a Target IS a
        single-panel mosaic, so it runs the same machinery `for_mosaic` does."""
        config = _config(config)
        target = live_target(target, config.decisions)
        if target is None:   # quarantined: no products of its own
            return {}
        channels = {
            (target.id, filter): sink
            for filter, sink in channels_for_target(target, config, post_processed_master, channel).items()
        }
        if not channels:   # quarantined: no products of its own
            return {}
        viewbox = _viewbox([target], channels, config, single_panel=True)
        starless, stars = merged_channels(target, {target.id: target}, channels,
                                          config, viewbox, separate=rc_astro)
        # Per-panel pre-merge identity — this is what keeps one pipeline's colour
        # tail distinct from another's on the same target (see panels.py).
        panel_sources = {
            f: panel_source_manifest({target.id: target}, f, config, channels)
            for f in starless
        } if rc_astro else None
        color = color_post_process(target, starless, stars, config, viewbox,
                                   panel_sources, denoise=rc_astro)
        return {**starless, **{f"{f} Stars": h for f, h in stars.items()}, **color}

    @pipeline(name, processes=Mosaic, home=home)
    def for_mosaic(mosaic, config):
        """Per-filter mosaic layer channels plus the colour deliverables."""
        config = _config(config)
        panels = mosaic.panels(config.decisions)
        if not panels:   # quarantined: no products
            return {}
        mosaic = live_mosaic(mosaic, panels)
        extra = _admitted_foreign(mosaic, config) if admits_foreign else ()
        targets_by_id = {t.id: t for t in (*panels, *extra)}
        channels = {}
        for target in panels:
            for filter, sink in channels_for_target(target, config, post_processed_master, channel).items():
                channels[(target.id, filter)] = sink
        viewbox = _viewbox(panels, channels, config, single_panel=len(panels) == 1)   # the mosaic's own extent
        for target in extra:
            channels.update(_foreign_channels(mosaic, target, config, post_processed_master, channel))
        starless, stars = merged_channels(mosaic, targets_by_id, channels, config, viewbox,
                                          polish=polish and len(targets_by_id) > 1, merge=merge,
                                          order=(*(t.id for t in panels), *(t.id for t in extra)),
                                          separate=rc_astro)
        panel_sources = {
            f: panel_source_manifest(targets_by_id, f, config, channels, bxt=(merge or FEATHER).bxt)
            for f in starless
        } if rc_astro else None
        color = color_post_process(mosaic, starless, stars, config, viewbox,
                                   panel_sources, denoise=rc_astro)
        return {**starless, **{f"{f} Stars": h for f, h in stars.items()}, **color}

    @pipeline(name, processes=Sky, home=home)
    def for_sky(sky, config):
        """One filter's All-Sky Image over this pipeline's masters."""
        return sky_filter(sky, _config(config), post_processed_master)

    return for_stack, for_target, for_mosaic, for_sky


def _foreign_channels(mosaic, target, config, post_processed_master, channel) -> dict:
    """A foreign target's channels under the mosaic's own filter names: its
    "H-Alpha 656/3" joins the mosaic's "H" (`normalize_filter`); a band the
    mosaic was not shot in is left out."""
    from pix.tasks.filters import normalize_filter
    by_role = {normalize_filter(f): f for f in mosaic.filters}
    out = {}
    for filter, sink in channels_for_target(target, config, post_processed_master, channel).items():
        f = by_role.get(normalize_filter(filter))
        if f is not None:
            out[(target.id, f)] = sink
    return out


def _admitted_foreign(mosaic, config) -> tuple:
    """The foreign targets overlapping `mosaic`, as they are live
    (`live_target`), in a fixed order: a pipeline's extra panels."""
    from mosaics.neighbours import foreign_neighbours
    live = (live_target(t, config.decisions) for t in foreign_neighbours(mosaic))
    return tuple(sorted((t for t in live if t is not None), key=lambda t: t.stable_hash))
