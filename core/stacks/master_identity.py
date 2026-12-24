"""What a master says about itself to an instance that never saw its
subframes.

Every key downstream of a master folds three identities: the stack's (its
subframe membership, which the targets and mosaics it is in are hashed
from), the master's as the pipeline hands it on (the last step laid on the
file, not the file's own call), and the raw master's, which the canvas is
measured on. An instance holding the subframes computes all three; one that
receives only the master cannot, so the pipeline that made the master
writes them into its sidecar (`declare_master`), the sidecar travels with
the master (`stacks.publish_shared`), and the receiver adopts them
(`stacks.foreign.ForeignStack.from_master`). Two instances then key every
later step of a shared panel alike, and a product one of them made is the
product the other would make.

The stack's own attributes travel too. A receiver that read them off the
cropped master would see another sensor size and another footprint than the
owner does, and file the panel under another target and mosaic.
"""
from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np

from decorators import node
from metadata.classes import ImageMetadata
from stacks.composite_stack import Stack

SECTION = "identity"


def stack_record(stack: Stack) -> dict:
    """`stack` without its subframes, as JSON."""
    return {
        "content_hash": str(stack.content_hash), "stable_hash": str(stack.stable_hash),
        "oldest_date": stack.oldest_date.isoformat(), "newest_date": stack.newest_date.isoformat(),
        "image_type": stack.image_type, "camera": stack.camera, "camera_id_hash": stack.camera_id_hash,
        "filter": stack.filter, "mean_temperature": float(stack.mean_temperature),
        "exposure": float(stack.exposure), "integration": float(stack.integration),
        "width_pixels": int(stack.width_pixels), "height_pixels": int(stack.height_pixels),
        "name": stack.name, "center": [float(v) for v in stack.center],
        "stable_center": [float(v) for v in stack.stable_center],
        "image_scale": float(stack.image_scale), "rotation_angle": float(stack.rotation_angle),
        "footprint": {"points": np.asarray(stack.footprint.points, dtype=float).tolist(),
                      "inside": np.asarray(stack.footprint.inside, dtype=float).tolist()},
    }


def stack_attributes(record: dict) -> dict:
    """The Stack fields `stack_record` wrote, as a Stack's constructor takes
    them. What is derived from the footprint is derived again here."""
    from frozendict import frozendict
    from spherical_geometry.polygon import SingleSphericalPolygon
    import geometry.footprints as footprints
    from attributes.astrometric_attributes import healpix_cells_from_poly
    from units import ArcsecondsPerPixel, Celsius, Degrees, Radians, Seconds

    footprint = SingleSphericalPolygon(np.array(record["footprint"]["points"], dtype=float),
                                       inside=np.array(record["footprint"]["inside"], dtype=float))
    return {
        "content_hash": record["content_hash"], "stable_hash": record["stable_hash"],
        "oldest_date": datetime.datetime.fromisoformat(record["oldest_date"]),
        "newest_date": datetime.datetime.fromisoformat(record["newest_date"]),
        "image_type": record["image_type"], "camera": record["camera"],
        "camera_id_hash": record["camera_id_hash"], "filter": record["filter"],
        "mean_temperature": Celsius(record["mean_temperature"]),
        "exposure": Seconds(record["exposure"]), "integration": Seconds(record["integration"]),
        "width_pixels": record["width_pixels"], "height_pixels": record["height_pixels"],
        "name": record["name"],
        "center": (Degrees(record["center"][0]), Degrees(record["center"][1])),
        "stable_center": (Degrees(record["stable_center"][0]), Degrees(record["stable_center"][1])),
        "image_scale": ArcsecondsPerPixel(record["image_scale"]),
        "rotation_angle": Radians(record["rotation_angle"]),
        "footprint": footprint, "healpix_cells": healpix_cells_from_poly(footprint),
        "projected_footprints": frozendict(footprints.all_projections(footprint)),
    }


@node(num_cpus=0.1, sidecar_witness=True)
def declare_master(stack: Stack, master: ImageMetadata, raw: ImageMetadata) -> None:
    """Write into `master`'s sidecar what an instance without the subframes
    needs to key its work as this one does: the stack, the master as the
    pipeline hands it on, and the raw master the canvas is measured on."""
    from file_io.sidecar import set_section
    set_section(Path(master.filename), SECTION, {
        "master": str(master.content_hash), "raw": str(raw.content_hash), "stack": stack_record(stack)})


def declared(path: Path | str) -> dict | None:
    """The identities a master's sidecar declares, when its pipeline wrote them."""
    from file_io.sidecar import get_section
    section = get_section(Path(path), SECTION)
    return section if isinstance(section, dict) and section.get("stack") else None
