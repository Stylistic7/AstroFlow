"""User-facing pipeline / stage decorators.

* `@pipeline("Display Name", processes=Mosaic)` — registers a function
  as a user-selectable pipeline entry point. The decorated function
  is a plain Python callable (NOT a Ray task): the cart-branch
  dispatcher in `compute_graph.build_main_processing_graph` calls
  it directly, on the same worker that's already running
  `build_main_processing_graph`, and splices the recorded `Graph`
  into the outer graph. So pipelines have the same execution shape
  as `build_compute_graph`: graph-building code, runs in-process,
  returns a `Graph`. There's no cloudpickle pass over the pipeline
  body — important because the trace machinery references a
  `ContextVar` that doesn't survive pickling.

  The `processes=` arg is the entity class this entry point handles
  (`Stack`, `Target`, or `Mosaic`). One pipeline name can register
  multiple entry points, one per class; the cart-branch dispatcher
  looks up `(display_name, processes)` to pick the right one. A
  pipeline that only handles mosaics declares one entry point; one
  that supports queueing at any granularity declares three. Using
  the actual class (not a string) means a typo is a `NameError` at
  decoration time rather than a silent registry miss.

* `@stage` — pipeline-local cacheable Ray-task op. Today this is just a
  re-export of `@node`, kept as a distinct name so we can fork the
  implementation later (e.g. pipeline-identity in the cache key)
  without touching every `@node` call site in the existing codebase.
"""
import functools
from typing import Callable

from decorators.decorators import node
from dependency_graph.tracing import trace, set_workflow_key
from pipelines.registry import _REGISTRY


# URL-friendly tag for each entity class. Workflow-graph keys are
# stored as `(type_tag, id, pipeline_name)`, mirroring the cart-entry
# tuple shape, so the web server's `/api/workflow_graph/<type>/<id>/<pipeline>`
# routes look up cleanly.
_TYPE_TAG = {
    "Stack": "stack",
    "Target": "target",
    "Mosaic": "mosaic",
    "Sky": "sky",
}


def pipeline(display_name: str, processes: type,
             listed: bool = True, author: "str | None" = None,
             version: "str | None" = None,
             description: "str | None" = None,
             supersede: bool = True, home: "dict | None" = None) -> Callable:
    """Decorator: register the wrapped function as an entry point for
    pipeline `display_name`, handling cart entries whose object class
    is `processes`. Re-registration silently overrides (so a user
    file in `~/AstroFlow/pipelines/` can replace a built-in by reusing
    the (name, class) pair). `author` / `version` / `description` are what the
    Pipelines page lists (see `extension_info`); the description defaults to
    the pipeline file's docstring. The wrapped function, when called, runs
    the user's body under a fresh trace context and returns the
    recorded `Graph` (or `None` if the body returned `None`).

    `supersede=False` opts the pipeline out of N-1 version supersession
    (`compute_graph._version_supersede_map`): for a pipeline that lands MANY
    versions of one product identity in a single run — the time-lapse, one
    per night — supersession would delete each earlier landing as the next
    one completes, while other nodes of the same run still read it.

    `home` is the pipeline FILE when the entry point is written elsewhere
    (`pipelines.framework.register` makes entry points for a file that only
    calls it): `{"file", "line", "doc"}` of that file, for the listing.

    The runner ONLY traces — it does not snapshot the workflow graph.
    Snapshotting lives at the cart-dispatch sites (`_eager_trace_pipeline`),
    so dashboard callers that trace purely to extract taps don't pay
    for an O(graph)·O(args repr) serialization they'll never read.
    """
    def decorate(fn: Callable) -> Callable:
        runner = entry_point(fn, display_name, processes, listed, supersede, home,
                             {"author": author, "version": version, "description": description})
        _REGISTRY[(display_name, processes)] = runner
        return runner

    return decorate


def entry_point(fn: Callable, display_name: str, processes: type, listed: bool, supersede: bool,
                home: "dict | None", about: dict) -> Callable:
    """The traced runner `pipeline` registers, on its own: a preset
    (`pipelines.presets`) is one made from another pipeline's function."""
    @functools.wraps(fn)
    def runner(*args, **kwargs):
        type_tag = _TYPE_TAG.get(processes.__name__)
        entity = args[0] if args else None
        entity_id = getattr(entity, "stable_hash", None)

        from decisions.settings import ProcessingConfig
        from dependency_graph.deferred import current_config, resolve

        def keyed_fn(*a, **kw):
            if type_tag and entity_id:
                set_workflow_key(type_tag, entity_id, display_name)
            # A recipe may return a deferred image (PixInsight or Siril
            # steps on a master); it is built like any other result.
            return resolve(fn(*a, **kw))

        config = next((a for a in args if isinstance(a, ProcessingConfig)), None)
        token = current_config.set(config)
        try:
            return trace(keyed_fn, *args, **kwargs)
        finally:
            current_config.reset(token)

    runner._function = fn
    runner._is_pipeline = True
    runner._pipeline_name = display_name
    runner._pipeline_processes = processes
    # `listed=False`: an app-internal pipeline (Subframe) that runs
    # implicitly on every mosaic — it must not appear in the cart's
    # pipeline dropdowns, but is otherwise entirely normal: traceable,
    # cacheable, sweepable, and the catalog's DEFAULT view when nothing
    # user-chosen has been built (it ranks below every preferred name in
    # `catalog._PIPELINE_PREFERENCE`, so anything real front-runs it).
    runner._pipeline_listed = listed
    runner._pipeline_supersedes = supersede
    runner._pipeline_about = about
    runner._pipeline_home = home
    return runner


# `@stage` is `@node` under a friendly name. Same call signature, same
# cache behaviour, same `.remote(...)`. Distinct alias so the future
# pipeline-identity refactor can fork @stage without disturbing the
# rest of the codebase.
stage = node
