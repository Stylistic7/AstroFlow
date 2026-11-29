"""Factory for simple PixInsight process tasks.

Most PixInsight processes follow the same pattern: create a process instance,
set parameters, and execute on one or more views. This module provides a
factory that generates task functions for these simple cases.
"""
import re
import sys
from functools import wraps
from typing import Any

from pix.image import Image
from pix.recipe import Step
from pix.tasks.js import execute_on_views


def on_master(fn):
    """A single-image task that also takes a MASTER in a pipeline file: on a
    `pix.Image` it is the task; on a master (a node's handle, or a deferred
    image) it defers, and the framework runs the deferred steps in one
    PixInsight session (`dependency_graph.deferred`)."""
    @wraps(fn)
    def wrapper(image, **kwargs):
        if isinstance(image, Image):
            return fn(image, **kwargs)
        from dependency_graph.deferred import defer
        return defer("pixinsight", image, (fn.__module__, fn.__name__, tuple(sorted(kwargs.items())), "on"))
    return wrapper


def make_process_task(
    process_name: str,
    default_parameters: dict[str, Any],
    tag: str | None = None,
    error_patterns: list[re.Pattern] | None = None,
):
    """Create a task function for a simple execute-on-views process.

    The returned function takes an Image (or list of Images) and optional
    kwargs to override default parameters, appends a step to the recipe,
    and returns new Image(s) sharing the same recipe.
    """
    step_error_patterns = error_patterns or []

    def task(image: Image, **kwargs: Any) -> Image:
        js = execute_on_views(
            process_name,
            default_parameters | kwargs,
            [image.view_id],
        )
        image.recipe.add_step(Step(
            javascript=js,
            name=process_name,
            error_patterns=step_error_patterns,
        ))
        return Image(
            view_id=image.view_id,
            recipe=image.recipe,
            filter=image.filter,
        )

    task.__name__ = process_name
    task.__qualname__ = process_name
    # The task is an attribute of the module that made it; a deferred step
    # names it by that module, so it resolves back to this function.
    task.__module__ = sys._getframe(1).f_globals.get("__name__", task.__module__)
    return on_master(task)
