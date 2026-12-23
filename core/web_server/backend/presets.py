"""What the parameter panel and the cart need to know about parameters:
which ones a pipeline offers for an object, and which variants the cart's
entries name (`pipelines.parameters`, `pipelines.presets`). Carting with
changed parameters goes through the cart's own route."""
from __future__ import annotations

from flask import Blueprint, jsonify

from context import local_context as context
from pipelines import parameters, presets

presets_bp = Blueprint("presets", __name__)

_OFFERED: dict[tuple, list] = {}


@presets_bp.route("/api/presets", methods=["GET"])
def get_variants():
    """`{variant name: {"pipeline", "parameters"}}` for the variants in the
    cart, so a cart entry can be shown as its pipeline with its changes."""
    return jsonify({"variants": presets.stored()})


@presets_bp.route("/api/parameters/<object_type>/<object_id>/<path:pipeline_name>", methods=["GET"])
def get_parameters(object_type, object_id, pipeline_name):
    """The parameters `pipeline_name` offers for this object: those of every
    tool its graph reaches, in groups, with defaults, help and ranges. Found
    by tracing the pipeline once per version of the object (seconds for a
    large mosaic), then remembered."""
    from dependency_graph.trace_paths import _resolve_pipeline_call, _snapshot_key
    if object_type == "sky" and object_id == "sky":
        object_id = next(iter(sorted(context.skies or {})), object_id)
    item = (object_type, object_id, pipeline_name)
    key = _snapshot_key(item)
    if key is None:
        return jsonify({"error": f"no {object_type} {object_id} under {pipeline_name}"}), 404
    if key not in _OFFERED:
        recipe, entity, config = _resolve_pipeline_call(item)
        _OFFERED[key] = parameters.describe(parameters.groups_read(recipe, entity, config))
    return jsonify({"groups": _OFFERED[key]})
