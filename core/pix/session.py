"""The node behind PixInsight functions called on a master in a pipeline
file: one PixInsight session running every deferred step on the master.

    master = SCNR(master, amount=0.8)
    master = CurvesTransformation(master)

records, when something needs the result, `pixinsight_session(config,
master, steps)`, with the steps the author wrote (`dependency_graph.deferred`).
The steps are part of the product's identity and of its pipeline stamp, so
two pipelines with different steps never share a master. The master's plate
solution is handed to PixInsight first, so processes that need astrometry
find it.
"""
from __future__ import annotations

import importlib

from decisions.settings import ProcessingConfig
from decorators import node
from file_io.types import Produced, XisfFilePath
from metadata.classes import ImageMetadata


def apply_step(image, step: tuple):
    """One deferred step on a `pix.Image`: `(module, function, parameters,
    mode)`, the function being a process of `pix.processes` or a task of
    `pix.tasks`, `mode` "on" the image or "global"."""
    module, name, parameters, mode = step
    parameters = dict(parameters)
    if module == "pix.processes":
        from pix.processes import get
        process = get(name)
        return process.globally(image, **parameters) if mode == "global" else process(image, **parameters)
    return getattr(importlib.import_module(module), name)(image, **parameters)


@node(display="PixInsight", resources={"PixInsight": 1}, auto_memory=True)
def pixinsight_session(config: ProcessingConfig, master: ImageMetadata, steps: tuple, *, out: XisfFilePath) -> Produced:
    """`master` through `steps` in one PixInsight session, saved as XISF."""
    from pix.image import Image
    from pix.tasks.write_astrometric_solution import WriteAstrometricSolution
    image = Image.open(master.filename, filter=master.header.get("FILTER"))
    if master.plate_solution is not None:
        image = WriteAstrometricSolution(image, master.plate_solution.header)
    for step in steps:
        image = apply_step(image, step)
    image.save_to(out, mock=config.development_settings.mock_pixinsight)
    return Produced(out)
