"""The Options page: the few switches that change how AstroFlow behaves for
everyone who opens this instance, kept in the durable store.

  show_function_names   the progress dropdown lists task types by their
                        function names, for developers, instead of in words
  allow_unsafe_code     every installed pipeline or finish file loads without
                        asking, whatever it reaches for (`extension_safety`)
"""
from __future__ import annotations

from flask import Blueprint, abort, jsonify, request

import extension_safety
from context import local_context as context

options_bp = Blueprint("options", __name__)

NS = "options"
DEFAULTS = {"show_function_names": False}


def current() -> dict:
    stored = {k: bool(context.get((NS, k), default)) for k, default in DEFAULTS.items()}
    return {**stored, "allow_unsafe_code": extension_safety.allow_all()}


@options_bp.route("/api/options", methods=["GET"])
def get_options():
    return jsonify(current())


@options_bp.route("/api/options", methods=["PATCH"])
def patch_options():
    """Set any of the options; unknown names and non-boolean values are refused."""
    body = request.get_json(silent=True) or {}
    unknown = set(body) - set(DEFAULTS) - {"allow_unsafe_code"}
    if unknown or not all(isinstance(v, bool) for v in body.values()):
        abort(400, f"options are booleans named {sorted(DEFAULTS) + ['allow_unsafe_code']}")
    for name, value in body.items():
        if name == "allow_unsafe_code":
            extension_safety.set_allow_all(value)
        else:
            context.set((NS, name), value)
    from web_server.backend.announcer import announce
    announce("options")
    return jsonify(current())
