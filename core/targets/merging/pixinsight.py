"""Merge per-stack masters into one per-(target, filter) master.

PixInsight implementation: pre-register via StarAlignment, then run
HDRComposition. n=1 short-circuits to a copy of the single stack's
master — no PixInsight invocation needed.
"""
from pathlib import Path

from beartype import beartype

from cache.context_ref import ContextRef
from decisions.settings import ProcessingConfig
from decorators import node
from file_io.types import Produced, XisfFilePath
from pix import Image
from pix.tasks import HDRComposition, StarAlignment
from stacks.composite_stack import Stack
from targets.target_channel import TargetChannel
from targets.types import Target


def _merge_target_channel_narrow(args, kwargs):
    """Cache-key hook: drop calibration_stacks from the config hash so a
    new bias for an unrelated camera doesn't invalidate every merged
    target-channel master.

    Signature: `(target, filter, stacks, config, *masters)`. The
    `masters` tail flows through unchanged.
    """
    from stacks.stacking import narrow_stack_config
    target, filter, stacks, config, *masters = args
    narrowed = narrow_stack_config(stacks[0], config) if stacks else config
    return (target, filter, stacks, narrowed, *masters), kwargs


_FORMAT = {".fit": "fits", ".fits": "fits", ".xisf": "xisf"}


def publish_single_master(src: Path, out: Path) -> Produced:
    """n=1: a channel is just its single master, in the channel's own format
    (FITS on the open-source path, XISF on PixInsight's). A byte copy when the
    master already has that format; a conversion otherwise, FITS keywords
    (STBLHASH, FILTER, ...) preserved — the bytes of one format under the
    other's name have no valid signature and crash the downstream metadata
    read."""
    src_format, out_format = _FORMAT[src.suffix.lower()], _FORMAT[Path(out).suffix.lower()]
    if src_format == out_format:
        import shutil
        shutil.copyfile(src, out)
    elif out_format == "xisf":
        from file_io.conversion import convert_fits_to_xisf
        convert_fits_to_xisf(src, out)
    else:
        from file_io.fits_file_io import write_fits_image
        from file_io.generic import read_header, read_image
        write_fits_image(out, read_image(src), read_header(src))
    return Produced(out)


def _merge_target_channel_impl(
    target: Target, filter: str, stacks: tuple[Stack, ...],
    config: ProcessingConfig, masters: tuple,
    out: XisfFilePath,
) -> Produced:
    """Shared body for the per-pipeline `merge_target_channel_*`
    variants. The split exists because pipelines with different stackers
    call this with identical literal args (target, filter, stacks,
    config) — only the data-dep `*masters` differ. Identical
    literals → identical call_hash → same filename → collision.
    Per-op-name split keeps each variant's output in its own dir."""
    assert len(stacks) >= 1, "merge_target_channel needs at least one stack"

    master_paths = [m.filename for m in masters]

    if len(master_paths) == 1:
        return publish_single_master(Path(master_paths[0]), out)

    stack_master_pairs = sorted(
        zip(stacks, master_paths), key=lambda p: -float(p[0].exposure),
    )
    sorted_stacks, sorted_masters = zip(*stack_master_pairs)

    images = Image.open_many(list(sorted_masters), filters=[s.filter for s in sorted_stacks])
    aligned = StarAlignment(images)
    composed = HDRComposition(aligned)
    composed.save_to(out, mock=config.development_settings.mock_pixinsight)

    # HDRComposition refits its inputs and rescales the result anchored near
    # zero, silently discarding the linear background-pedestal convention
    # every other master honors (post_process_stack applies it; the n=1
    # branch above copies it through). Uncorrected, an n>=2 channel sits
    # ~30x darker than its n=1 siblings and renders black in the mosaic
    # under the shared display stretch. Re-establish the baseline.
    from stacks.post_processing.background_pedestal import (
        apply_background_pedestal_to_xisf,
    )
    apply_background_pedestal_to_xisf(out)
    return Produced(out)


@node(
    display="Channel",
    cache_key_narrow=_merge_target_channel_narrow,
    resources={"PixInsight": 1},
    scheduling_strategy="SPREAD",
    auto_memory=True,
)
def merge_target_channel(
    target: Target, filter: str, stacks: tuple[Stack, ...],
    config: ProcessingConfig,
    *masters, out: XisfFilePath,
) -> Produced:
    """HDR-combine per-stack masters into one (target, filter) channel.

    Pipeline-agnostic. Every pipeline that combines with PixInsight calls this
    with their own per-stack post-processed masters as `*masters`;
    those masters' content_hashes differ between pipelines, so the
    call_hash (literals + masters) differs, so the output filename
    differs. The framework's runtime tap-path recorder captures
    the actual path the body writes to."""
    return _merge_target_channel_impl(target, filter, stacks, config, masters, out)
