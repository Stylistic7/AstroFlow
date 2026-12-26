"""Sharing folders (`shared_output.session`): folders this AstroFlow keeps in
step with other people's through a sync tool, each made with one recipe.

`GET /api/sharing` lists them: the recipe, who set it, whether this
AstroFlow's person accepted it, what is carted into each, and why one is not
being used. `GET /api/sharing/recipe?path=` is the recipe of any folder,
joined or not, to read before accepting it: every file it carries, with its
source and what it reaches for. `POST /api/sharing {"path", "email"}` joins
the folder at `path` with `"accept"` (the digest that was read), or with
`"pipeline"` (a pipeline's name, or a variant's from the cart) and
`"finishes"` makes a new one with that recipe. `POST /api/sharing/recipe
{"path", "pipeline", "finishes"}` sets a joined folder's recipe anew
(`"keep"`: one of two standing recipes), and `POST /api/sharing/accept
{"path", "digest"}` takes up one somebody else set. `DELETE /api/sharing
{"path"}` leaves a folder. `POST` and `DELETE /api/sharing/cart {"path",
"type", "id"}` cart an object into a folder and take it out."""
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
    try:
        session.add(root, email, *_chosen(body), finishes=body.get("finishes") or (), accept=body.get("accept"))
    except (ValueError, OSError) as e:
        abort(400, description=str(e))
    return _changed()


def _chosen(body: dict) -> tuple:
    """`(pipeline, changed parameters)` of the recipe a body names: a
    pipeline, or a variant of one that is in the cart."""
    from pipelines import presets
    chosen = str(body.get("pipeline") or "").strip() or None
    variant = presets.stored().get(chosen) if chosen else None
    return (variant["pipeline"], variant["parameters"]) if variant else (chosen, None)


@sharing_bp.route("/api/sharing/recipe", methods=["GET"])
def get_recipe():
    from shared_output import session
    try:
        return jsonify(session.look(_folder({"path": request.args.get("path")})))
    except (ValueError, OSError) as e:
        abort(400, description=str(e))


@sharing_bp.route("/api/sharing/recipe", methods=["POST"])
def post_recipe():
    from shared_output import session
    body = _body()
    try:
        session.change(_folder(body), *_chosen(body), finishes=body.get("finishes") or (), keep=body.get("keep"))
    except (ValueError, OSError) as e:
        abort(400, description=str(e))
    return _changed()


@sharing_bp.route("/api/sharing/accept", methods=["POST"])
def post_accept():
    from shared_output import session
    body = _body()
    try:
        session.accept(_folder(body), str(body.get("digest") or ""))
    except (ValueError, OSError) as e:
        abort(409, description=str(e))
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
