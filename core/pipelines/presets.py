"""A pipeline run with some parameters changed, as the graph knows it.

The cart holds `(type, id, pipeline)`. An entry carted with changed
parameters (`pipelines.parameters`) names a VARIANT of its pipeline there:
`Siril + GraXpert + OSS Mosaic [3fa2c1]`, the pipeline's name and a digest
of the changes. Everything keyed by pipeline name (pages, products, saved
finishes, traces) then keeps the two apart with no change of its own, and
the same object can be built both ways and compared. Each node takes only
the parameters it uses into its key, so the two share everything up to the
first node the change reaches.

The user never sees or types a variant's name: the cart shows the pipeline
with its changed parameters beneath, and a variant exists exactly as long
as a cart entry uses it. A pipeline carted with no changes is carted under
its plain name and runs exactly as before variants existed.
"""
from __future__ import annotations

import json

import xxhash

from pipelines.parameters import changes


def name_of(pipeline: str, changed: dict) -> str:
    """The name a variant is carted under; the pipeline's own when nothing is changed."""
    if not changed:
        return pipeline
    return f"{pipeline} [{xxhash.xxh64(json.dumps(changed, sort_keys=True)).hexdigest()[:6]}]"


def variant(pipeline: str, overrides: dict) -> tuple[str, dict | None]:
    """`(name to cart under, the variant's record or None for the plain pipeline)`."""
    changed = changes(overrides)
    return name_of(pipeline, changed), ({"pipeline": pipeline, "parameters": changed} if changed else None)


def stored() -> dict:
    """`{variant name: {"pipeline", "parameters"}}`, read from wherever this
    process reads the durable store: a Ray task on any machine through the
    context, the web server straight from the disk."""
    import ray
    from context import context, local_context
    return (context if ray.is_initialized() else local_context).get("pipeline_presets") or {}


def in_use(variants: dict, cart) -> dict:
    """The variants some cart entry still names."""
    carted = {pipeline for _, _, pipeline in cart}
    return {name: record for name, record in variants.items() if name in carted}
