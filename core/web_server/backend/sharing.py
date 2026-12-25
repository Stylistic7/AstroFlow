"""Sharing folders (`shared_output.session`): folders this AstroFlow keeps in
step with other people's through a sync tool, each made with one recipe.

`GET /api/sharing` lists them: owner, recipe, what is carted into each, and
why one is not being used. `POST /api/sharing {"path", "email"}` joins the
folder at `path`, or with `"pipeline"` (a pipeline's name, or a variant's
from the cart) makes a new one with that recipe. `DELETE /api/sharing
{"path"}` leaves one. `POST` and `DELETE /api/sharing/cart {"path", "type",
"id"}` cart an object into a folder and take it out."""
from pathlib import Path

from flask import Blueprint, abort, jsonify, request

sharing_bp = Blueprint("sharing", __name__)


def _body() -> dict:
    return request.get_json(force=True) or {}


def _folder(body: dict) -> Path:
    given = str(body.get("path") or "").strip()
    if not given or not Path(given).expanduser().is_absolute():
        abort(400, description="Give the folder's full path")
    return Path(given).expanduser()


def _changed():
    from shared_output.session import status
    from state.actor import state
    from web_server.backend.announcer import announce
    state.drain_and_restart()
    announce("reload_data")
    return jsonify(status())


@sharing_bp.route("/api/sharing", methods=["GET"])
def get_sharing():
    from shared_output.session import status
    return jsonify(status())


@sharing_bp.route("/api/sharing", methods=["POST"])
def post_sharing():
    from context import local_context as context
    from pipelines import presets
    from shared_output import session

    body = _body()
    email = str(body.get("email") or "").strip()
    if "@" not in email:
        abort(400, description="Give the email address the people you share with know you by")
    if context.output_dir is None:
        abort(400, description="Choose an output folder first")
    root = _folder(body)
    if root == Path(context.output_dir) or Path(context.output_dir).is_relative_to(root):
        abort(400, description="A sharing folder is a folder of its own, apart from the output folder")
    # A recipe is a pipeline, or a variant of one that is in the cart.
    chosen = str(body.get("pipeline") or "").strip() or None
    variant = presets.stored().get(chosen) if chosen else None
    try:
        session.add(root, email, variant["pipeline"] if variant else chosen,
                    variant["parameters"] if variant else None)
    except (ValueError, OSError) as e:
        abort(400, description=str(e))
    return _changed()


@sharing_bp.route("/api/sharing", methods=["DELETE"])
def delete_sharing():
    from shared_output import session
    session.leave(_folder(_body()))
    return _changed()


@sharing_bp.route("/api/sharing/cart", methods=["POST", "DELETE"])
def sharing_cart():
    from shared_output import session
    body = _body()
    root = _folder(body)
    object_type, object_id = str(body.get("type") or ""), str(body.get("id") or "")
    if root not in session.roots() or not object_type or not object_id:
        abort(400, description="Name one of your sharing folders, and an object")
    try:
        (session.cart if request.method == "POST" else session.uncart)(root, object_type, object_id)
    except ValueError as e:
        abort(409, description=str(e))
    return _changed()
