"""Sharing the output folder with other people's AstroFlow
(`shared_output.session`). `GET /api/sharing` says whether the folder is
shared, who owns it and whether this install may write to it; `POST
/api/sharing {"email"}` shares it, joins it, or (for its owner) brings it up
to this install."""
from flask import Blueprint, abort, jsonify, request

sharing_bp = Blueprint("sharing", __name__)


@sharing_bp.route("/api/sharing", methods=["GET"])
def get_sharing():
    from shared_output.session import status
    return jsonify(status())


@sharing_bp.route("/api/sharing", methods=["POST"])
def post_sharing():
    from context import local_context as context
    from shared_output.session import share, status
    from state.actor import state

    email = str((request.get_json(force=True) or {}).get("email") or "").strip()
    if "@" not in email:
        abort(400, description="Give the email address the people you share with know you by")
    if context.output_dir is None:
        abort(400, description="Choose an output folder first")
    share(email)
    state.drain_and_restart()
    return jsonify(status())
