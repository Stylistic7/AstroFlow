"""A master with steps waiting to run in one session of an outside program.

In a pipeline file the master is a handle to a node's result; nothing has
run yet. So `SCNR(master, amount=0.8)` cannot run PixInsight there and then:
it returns a `Deferred`, the master plus that step, and
`CurvesTransformation(…)` on the result adds a second step. When the
deferred image is handed to anything that needs a real result — another
node, the framework, the pipeline's return — it becomes ONE node that runs
every step in a single session of the program, the way `pix.Image` gathers
steps into one script inside a node body. PixInsight steps followed by a
Siril step become two nodes, in order. The author sees functions; the graph
sees sessions.

`current_config` is the pipeline's ProcessingConfig while its recipe is
traced (`pipelines.decorators` sets it); a session takes it for its
settings and its stamp.
"""
from __future__ import annotations

import contextvars
import importlib
from typing import Any

current_config: contextvars.ContextVar = contextvars.ContextVar("current_config", default=None)

#: engine -> the session node that runs its steps: (module, name)
ENGINES = {"pixinsight": ("pix.session", "pixinsight_session"), "siril": ("siril_session", "siril_session")}


class Deferred:
    """`source` (a node handle or an ImageMetadata) with `steps` to run in
    one `engine` session. Immutable: a further step makes a new Deferred."""

    def __init__(self, engine: str, source: Any, steps: tuple = ()):
        self.engine = engine
        self.source = source
        self.steps = steps
        self._node = None

    def then(self, step: tuple) -> "Deferred":
        return Deferred(self.engine, self.source, self.steps + (step,))

    def node(self):
        """The session node for these steps, recorded once."""
        if self._node is None:
            config = current_config.get()
            if config is None:
                raise RuntimeError(
                    "PixInsight and Siril functions work on a master inside a pipeline's recipe, "
                    "where the pipeline's config is known")
            module, name = ENGINES[self.engine]
            session = getattr(importlib.import_module(module), name)
            self._node = session(config, self.source, self.steps)
        return self._node

    @property
    def content_hash(self) -> str:
        return self.node().content_hash

    def __repr__(self) -> str:
        return f"<Deferred {self.engine}: {len(self.steps)} step(s) on {self.source!r}>"


def defer(engine: str, image: Any, step: tuple) -> Deferred:
    """`image` with `step` added in `engine`: a continuation of a deferred
    image in the same engine, else a new session on the image, or on the
    result of a deferred image from another engine."""
    if isinstance(image, Deferred):
        return image.then(step) if image.engine == engine else Deferred(engine, image.node(), (step,))
    return Deferred(engine, image, (step,))


def resolve(value: Any) -> Any:
    """`value` with every Deferred in it (alone, or inside a dict, list or
    tuple) replaced by its node, so a recipe that returns one still builds it."""
    if isinstance(value, Deferred):
        return value.node()
    if isinstance(value, dict):
        return {k: resolve(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(resolve(v) for v in value)
    return value
