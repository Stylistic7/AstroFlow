# Writing a pipeline

A pipeline is how AstroFlow turns the frames of a stack into a master, and
masters into channels, mosaics and colour images. Each built-in pipeline is one
short Python file in `core/pipelines/`; yours go in `~/AstroFlow/pipelines/`
and appear in the cart next to the built-ins the next time AstroFlow starts.

## The shape of a pipeline file

Every pipeline answers two questions and registers itself:

```python
"""Pipeline "My Siril pipeline": what it does, in a few plain sentences."""
from pipelines.framework import calibrated_master, oss_channel, register, stacked_master
from stacks.post_processing.graxpert_stack import post_stack_calibrate
from stacks.stacking.siril import integrate_with_siril

PIPELINE = "My Siril pipeline"          # the name the cart shows


def raw_master(stack, config):
    """How one stack becomes a master: calibration masters, Siril, a plate solution."""
    return stacked_master(stack, config, integrate_with_siril)


def post_processed_master(stack, config):
    """How that master is calibrated: Gaia gain, GraXpert, pedestal."""
    return calibrated_master(stack, config, raw_master, post_stack_calibrate)


channel = oss_channel(raw_master, post_processed_master)
for_stack, for_target, for_mosaic, for_sky = register(PIPELINE, post_processed_master, channel=channel)
```

Everything after the per-stack master is shared (`core/pipelines/framework.py`):
combining a filter's stacks into a channel, deconvolution and star separation
per panel, placing the panels on one canvas, merging them, polishing the
merged mosaic, and the colour images. `register` wires those steps around the
recipes you give it, and offers the pipeline for stacks, targets, mosaics and
the All-Sky Image: every master of a filter, made by this pipeline, on one
HEALPix sky (`allsky/recipe.py`), which the user adds to the cart from the
Starmap.

## Changing a step

- **A different stacker.** Pass another integration node to `stacked_master`:
  PixInsight's `stack_files` instead of `integrate_with_siril`
  (`hybrid_graxpert_oss_mosaic.py` does exactly this).
- **A different post-processing.** Pass another node to `calibrated_master`:
  PixInsight's `post_process_stack` instead of `post_stack_calibrate`
  (`hybrid_pi_oss_mosaic.py`).
- **No background extraction.** `register(..., panel_graxpert=False)`; that is
  the whole of `hybrid_siril_oss_mosaic.py`.
- **Something fed into the integration.** Add it after the integrator:
  `stacked_master(stack, config, integrate_with_siril, *extra)`; the site-model
  pipeline passes each frame's predicted sky glow this way.
- **A different way to make a channel.** Pass `register` a `ChannelRecipe`
  whose `combine(target, filter, stacks, config)` builds one filter's channel
  from its stacks; without one PixInsight HDR-combines the post-processed
  masters, and `oss_channel` is the open-source alternative.
- **Proper coaddition, other telescopes' panels included.**
  `register(..., merge=ProperCoadd(), admits_foreign=True)`, as
  `hybrid_siril_graxpert_proper_coadd.py` does. The mosaic's panels are
  combined in Fourier space, each weighted by its depth and matched by its
  point-spread function, instead of feathered at their edges; and the
  shared-folder masters that overlap the mosaic join it as extra panels,
  whatever rig made them (a survey's panels under your own, say). The mosaic
  itself stays your panels, so the page shows this pipeline beside the
  feathered one.

## Calling PixInsight and Siril

Any PixInsight process and any Siril command is a function you call on the
master, one after another; the framework runs each run of calls in one
session of the program when the result is needed:

```python
import siril
from pix.processes import CurvesTransformation, SCNR
from pix.tasks.blurxterminator import BlurXTerminator


def post_processed_master(stack, config):
    master = raw_master(stack, config)
    master = siril.subsky(master, "-rbf")          # one Siril session...
    master = siril.rmgreen(master)
    master = SCNR(master, amount=0.8)               # ...then one PixInsight session
    master = CurvesTransformation(master)
    return BlurXTerminator(master, sharpen_stars=0.3)
```

- **PixInsight.** Every installed process is a function in `pix/processes.py`,
  with PixInsight's own defaults from `pix/pixinsight_processes.json`;
  `dir(pix.processes)` lists them and `pix.processes.SCNR.parameters` the
  parameters of one. Pass only the parameters you change; a wrong name is
  refused with the closest right one. Enumerated values are their PixInsight
  names, written `"SCNR.AverageNeutral"`; table parameters are lists of rows.
  The tasks in `pix/tasks/` are the same functions with AstroFlow's tuned
  defaults for the processes the built-ins use.
- **Siril.** Every command the installed Siril knows is a function in
  `siril`: positional arguments as Siril's documentation writes them,
  keyword arguments as `-name=value` options, `True` for a bare `-name`. A
  misspelt command is refused where you write it, with the closest real
  ones. Loading, saving and the session's settings are the framework's.

Nothing runs where you write these lines: the master is not made yet. Each
run of consecutive PixInsight calls, or Siril calls, becomes one node that
opens the master, runs the steps in one session and saves the result; the
steps are part of that product's identity and of its pipeline stamp, so two
pipelines whose steps differ never share a master. Inside a node body the
same PixInsight functions work on a `pix.Image` and gather into one script
the same way.

## What the pieces are

- A **stack** is one set of frames of one target in one filter; a **target** is
  a panel with its filters; a **mosaic** is several overlapping targets.
- A **node** such as `integrate_with_siril` or `post_stack_calibrate` is a
  cached step. You compose nodes; you rarely write one. The pipeline file runs
  in a fraction of a second: it only describes how the nodes connect, and
  AstroFlow runs the nodes whose results are not already on disk.
- `config` carries the settings and the user's decisions; pass it along.

## Reading the built-ins

Each built-in file opens with what the pipeline does and what it needs, then
the recipe, then a "Notes" section with the measurements behind the choices.
Start with `hybrid_siril_oss_mosaic.py` (one setting), then
`hybrid_siril_graxpert_oss_mosaic.py` (the full shape), then
`hybrid_siril_site_model_oss_mosaic.py` (an extra input to the integration),
then `hybrid_siril_graxpert_proper_coadd.py` (another merge).

## Sharing masters

A master AstroFlow makes carries a pipeline stamp in its header, `PIPEHASH`:
a hash of the science code, the chain of steps that made it, and the settings
the pipeline set (background extraction on or off, the pedestal). Two
machines running the same pipeline file on the same AstroFlow release make
masters with the same stamp. When a shared master folder brings in someone
else's master, AstroFlow compares its stamp with the masters the same-named
pipeline has built here: a match merges silently; a different stamp merges
with a concern on the stack saying whether it is another version of the same
pipeline or a different pipeline; a master from a pipeline that has built
nothing here yet merges without a verdict. For a group to see one identical
mosaic, everyone runs the same pipeline file on the same release.

## Sharing code

The Pipelines page shows every pipeline present and the file behind it. Click a
row to read the file and copy it, into a forum post for example; Import
pastes code back into `~/AstroFlow/pipelines/`, where it loads at the next start. Nothing
runs when you paste. A file that reaches beyond AstroFlow's own framework
(it runs other programs, reads or writes files on its own, uses the network,
loads code dynamically, or imports a package AstroFlow does not ship) is
listed but held back until you allow it: that file as it is now (an edit asks
again), or every installed file at once with the switch on the Options page
in the menu. The verdict names what the file reaches for, so you can decide with
your eyes open; it reads the file's own code and is a tripwire, not a sandbox.
