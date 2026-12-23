"""Presets: a pipeline with some processing parameters changed, offered as a
pipeline of its own (`pipelines.presets`). Made and deleted here; carted like
any pipeline through the cart's own routes."""
from __future__ import annotations

from flask import Blueprint, abort, jsonify, request

from context import local_context as context
from pipelines import presets

presets_bp = Blueprint("presets", __name__)


@presets_bp.route("/api/presets", methods=["GET"])
def get_presets():
    """The parameters a preset may change, with their defaults, and the presets there are."""
    return jsonify({
        "parameters": presets.parameters(),
        "presets": [{"name": name, **preset} for name, preset in sorted(presets.stored().items())],
    })


@presets_bp.route("/api/presets", methods=["POST"])
def create_preset():
    """`{"pipeline", "label", "parameters"}` -> the preset's pipeline name."""
    from pipelines.registry import _REGISTRY, discover_pipelines
    discover_pipelines()
    body = request.get_json(silent=True) or {}
    try:
        name, preset = presets.create(str(body.get("pipeline", "")), str(body.get("label", "")),
                                      dict(body.get("parameters") or {}), {n for n, _ in _REGISTRY})
    except ValueError as e:
        abort(400, description=str(e))
    context.pipeline_presets = {**presets.stored(), name: preset}
    return jsonify({"name": name, **preset})


@presets_bp.route("/api/presets/<path:name>", methods=["DELETE"])
def delete_preset(name):
    """Remove a preset nothing in the cart uses; its cart entries go first."""
    kept = presets.stored()
    if name not in kept:
        abort(404)
    if any(pipeline == name for _, _, pipeline in context.shopping_cart or []):
        abort(409, description=f"{name} is in the cart; remove those entries first")
    context.pipeline_presets = {n: p for n, p in kept.items() if n != name}
    return ("", 204)
