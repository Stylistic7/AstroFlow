"""PixInsight processes as a pipeline step: one node that opens a master,
runs a list of processes on it in one PixInsight session, and saves it.

    from pix.steps import pixinsight_steps

    def post_processed_master(stack, config):
        master = raw_master(stack, config)
        return pixinsight_steps(stack, config, master, (
            ("SCNR", {"amount": 0.8}),
            ("CurvesTransformation", {}),
        ))

Each step is a process name and the parameters it changes (`pix.processes`
lists them with PixInsight's defaults). The steps are part of the product's
identity and of its pipeline stamp, so two pipelines with different steps
never share a master. A master's plate solution is handed to PixInsight
first, so processes that need astrometry find it.
"""
from __future__ import annotations

from decisions.settings import ProcessingConfig
from decorators import node
from file_io.types import Produced, XisfFilePath
from metadata.classes import ImageMetadata
from stacks.composite_stack import BaseStack


@node(display="PixInsight Steps", resources={"PixInsight": 1}, auto_memory=True)
def pixinsight_steps(
    stack: BaseStack, config: ProcessingConfig, master: ImageMetadata, steps: tuple, *, out: XisfFilePath,
) -> Produced:
    """`master` through `steps`, each `(process name, {parameter: value})`,
    in one PixInsight session; the result saved as XISF."""
    import pix.processes as processes
    from pix.image import Image
    from pix.tasks.write_astrometric_solution import WriteAstrometricSolution
    image = Image.open(master.filename, filter=stack.filter)
    if master.plate_solution is not None:
        image = WriteAstrometricSolution(image, master.plate_solution.header)
    for name, parameters in steps:
        image = processes.get(name)(image, **dict(parameters))
    image.save_to(out, mock=config.development_settings.mock_pixinsight)
    return Produced(out)
