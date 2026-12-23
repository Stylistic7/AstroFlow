#!/usr/bin/env python
import sys

sys.path.append("../..")

# TODO: Don't connect to Ray until instructed to by the user.
# from ray_infra import ray_init

import io
import flask
from flask import request, jsonify, Response
from dataclasses import asdict
import operator
from dataclasses import replace
from flask.json.provider import DefaultJSONProvider
from pathlib import Path

from state.state_machine import enqueue_action
from context import local_context as context, get_cache
from cache.context_ref import use_local_context_for_refs

# Opt this gunicorn worker into reading ContextRef values directly from
# the local diskcache. Safe because the web server only runs on the Ray
# head node (see state_machine._init).
use_local_context_for_refs()
from stacks.composite_stack import Stack
from web_server.backend.files import files_bp
from web_server.backend.tiles import tiles_bp
from web_server.backend.metadata import metadata_bp
from web_server.backend.settings import settings_bp
from web_server.backend.dust import dust_bp
from web_server.backend.sites import sites_bp
from web_server.backend.sky_flats import sky_flats_bp
from web_server.backend.thumbnails import thumbnails_bp
from web_server.backend.videos import videos_bp
from web_server.backend.compute_graphs import compute_graphs_bp
from web_server.backend.performance import performance_bp
from web_server.backend.decisions import decisions_bp
from web_server.backend.suggestions import suggestions_bp
from web_server.backend.asiair_panel import asiair_panel_bp
from web_server.backend.code_sync import code_sync_bp
from web_server.backend.finish_saves import finish_saves_bp
from web_server.backend.extensions import extensions_bp
from web_server.backend.options import options_bp
from web_server.backend.presets import presets_bp
from web_server.backend.finish_export import finish_export_bp
from web_server.backend.router import stateful_route
from web_server.backend.planner import planner_bp
from web_server.backend.storage import storage_bp
from web_server.backend.tools_api import tools_bp
from web_server.backend.nodes import nodes_bp
from web_server.backend.healpix import healpix_bp
from web_server.backend.sky import sky_bp

debug = False
STREAM_PORT = 8001

cache = get_cache()


def strtobool(val: str) -> bool:
    val = val.lower()
    if val in {"y", "yes", "t", "true", "on", "1"}:
        return True
    if val in {"n", "no", "f", "false", "off", "0"}:
        return False
    raise ValueError(f"invalid truth value {val!r}")


from base_path import get_base_path
from ray_infra.ray_init import RayNotUpError

base_path = get_base_path()
print(f"### base_path {base_path}")

# The built frontend (`npm run build`) is the UI on :8000; in development
# the CRA dev server on :3000 serves it instead and proxies the API here.
_FRONTEND_BUILD = f"{base_path}/core/web_server/frontend/build"
app = flask.Flask(
    __name__,
    static_folder=f"{_FRONTEND_BUILD}/static",
)

from flask_cors import CORS
# Global CORS: tags every response (including `abort(404)` 404s and
# `redirect(...)` 307s from `stateful_route`) with the right headers,
# and handles OPTIONS preflights without each view needing its own
# decorator. The per-route `@cross_origin` inside `stateful_route` is
# idempotent with this.
# `expose_headers`: tiles are fetched cross-origin (frontend origin → the
# object's sharded backend port), and the WebGPU loader reads the tile's
# dimensions + band count from RESPONSE HEADERS. Without an explicit
# Access-Control-Expose-Headers, the browser hides all non-safelisted response
# headers from JS, so `X-Tile-Bands` reads as null → defaults to 1 → a colour
# (3-band) tile uploads as r32float → the shader's colour branch samples
# `(R,0,0)` and the image renders ALL RED. Mono is unaffected (bands defaults to
# 1 anyway). Expose the tile headers so colour tiles decode correctly.
CORS(app, resources={r"/*": {"origins": "*"}},
     expose_headers=["X-Tile-Width", "X-Tile-Height", "X-Tile-Bands"])


@app.errorhandler(RayNotUpError)
def _ray_not_up(_e):
    """A request that needs Ray before the head's Ray is up (the web servers
    answer about a minute earlier): 503 and a retry hint, not a 500 with a
    traceback in the log for every request an open tab makes at startup."""
    return jsonify({"status": "starting", "detail": "AstroFlow is still starting"}), 503, {"Retry-After": "5"}

app.register_blueprint(files_bp)
app.register_blueprint(tiles_bp)
app.register_blueprint(healpix_bp)
app.register_blueprint(sky_bp)
app.register_blueprint(metadata_bp)
app.register_blueprint(settings_bp)
app.register_blueprint(dust_bp)
app.register_blueprint(sites_bp)
app.register_blueprint(sky_flats_bp)
app.register_blueprint(thumbnails_bp)
app.register_blueprint(videos_bp)
app.register_blueprint(compute_graphs_bp)


import time
import sys
import faulthandler
import signal
from flask import g

# On-demand thread dump triggered by an external `kill -USR1 <pid>`.
# Faster + dependency-free vs py-spy when investigating a hung request:
#   pgrep -f 'gunicorn.*bind 0.0.0.0:8000' | tail -n +2 | xargs kill -USR1
# Stacks land on the worker's stderr, which gunicorn's `--capture-output`
# already collects. Trades a `SIGUSR1` signal slot for a always-available
# "what is this process doing right now" mechanism.
try:
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False)
except (AttributeError, ValueError):
    # SIGUSR1 not available on this platform (Windows), or already taken.
    pass

# Auto-dump on requests that exceed a generous deadline. faulthandler's
# `dump_traceback_later` arms a watchdog that fires once after N seconds
# if the worker hasn't called `cancel_dump_traceback_later` first. Picks
# up reproductions automatically while we're not looking.
_SLOW_REQUEST_DEADLINE_S = 60

@app.before_request
def _start_timer():
    g.start_time = time.monotonic()
    faulthandler.dump_traceback_later(
        _SLOW_REQUEST_DEADLINE_S, repeat=False, file=sys.stderr,
    )

@app.after_request
def _log_slow_requests(response):
    faulthandler.cancel_dump_traceback_later()
    elapsed = time.monotonic() - g.start_time
    if elapsed > 0.2:
        print(f"SLOW [{elapsed:.2f}s] {request.method} {request.path}")
    return response
app.register_blueprint(performance_bp)
app.register_blueprint(decisions_bp)
app.register_blueprint(suggestions_bp)
app.register_blueprint(asiair_panel_bp)
app.register_blueprint(code_sync_bp)
app.register_blueprint(finish_saves_bp)
app.register_blueprint(extensions_bp)
app.register_blueprint(options_bp)
app.register_blueprint(presets_bp)
app.register_blueprint(finish_export_bp)
app.register_blueprint(planner_bp)
app.register_blueprint(storage_bp)
app.register_blueprint(tools_bp)
app.register_blueprint(nodes_bp)


class CustomJSONProvider(DefaultJSONProvider):
    def default(self, o):
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


app.json_provider_class = CustomJSONProvider
app.json = app.json_provider_class(app)


def _index_page():
    """The build's index.html, read from disk on every request and never
    cached by the browser. Not a Jinja template: Flask compiles a template
    once per worker, so after a rebuild every worker kept serving the old
    page, whose scripts the rebuild had deleted, and the UI went blank
    (2026-10-17)."""
    response = flask.send_from_directory(_FRONTEND_BUILD, "index.html", max_age=0)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.route("/")
def index():
    return _index_page()


@app.route("/static/images/<path:filename>")
def static_image(filename):
    return flask.send_from_directory(f"{base_path}/core/web_server/backend/static/images", filename)


@app.route("/<path:path>")
def frontend(path):
    """The single-page app owns every other URL (/mosaic/…, /stack/…): its
    files at the build's root, else index.html for the router to resolve."""
    if path.startswith("api/"):
        flask.abort(404)
    if (Path(_FRONTEND_BUILD) / path).is_file():
        return flask.send_from_directory(_FRONTEND_BUILD, path)
    return _index_page()



@app.route("/api/shopping_cart")
def get_shopping_cart():
    return list(context.shopping_cart or [])


@app.route("/api/pipelines")
def get_pipelines():
    """Pipelines available for cart selection. Returns every distinct
    display name in the `@pipeline` registry — built-ins in
    `core/pipelines/*.py` (`PixInsight Master`, `Subframe`, the hybrids) and any user-registered pipelines in
    `~/AstroFlow/pipelines/`. A pipeline may register multiple entry
    points (per Stack / Target / Mosaic class it processes); they
    collapse to the single display name in this listing.
    """
    from pipelines.registry import registered_pipeline_names

    return {
        "pipelines": [
            {"name": name}
            for name in sorted(registered_pipeline_names())
        ],
    }


@app.route("/api/registry/pipelines")
def get_pipeline_listing():
    """Every pipeline present, built-in or installed, with its author,
    version, description, location and the entity classes it processes —
    the Pipelines page."""
    from pipelines.registry import pipeline_listing
    return {"pipelines": pipeline_listing()}


@app.route("/api/registry/finishes")
def get_finish_listing():
    """Every finish present, built-in or installed, with its author,
    version, description, location and the taps it reads — the Finishes
    page."""
    from finishes.registry import finish_listing
    return {"finishes": finish_listing()}


def _cart_entries(object_type: str, object_id: str, pipeline_name: str) -> list[tuple]:
    """The cart entries one request means. The All-Sky Image is one thing to
    the user and one entry per filter's sky in the cart (`allsky.sky`), so
    `sky/sky/<pipeline>` is every sky the library holds, under that pipeline,
    in ONE request: seven requests at once lost entries to each other, each
    writing the cart it had read (2026-12-02, three filters of seven)."""
    if object_type == "sky" and object_id == "sky":
        return [("sky", sid, pipeline_name) for sid in sorted(context.skies or {})]
    return [(object_type, object_id, pipeline_name)]


@app.route("/api/shopping_cart/<object_type>/<object_id>/<path:pipeline_name>", methods=["POST"])
def add_to_shopping_cart(object_type, object_id, pipeline_name):
    """Add a cart entry: `(type, id, pipeline_name)` in
    `context.shopping_cart`, the pipeline's own name or, with changed
    parameters in the body, a variant's (`pipelines.presets`).

    Uses `<path:pipeline_name>` because pipeline display names contain
    spaces ('PixInsight Master').
    """
    from pipelines import presets
    from web_server.backend.announcer import announce
    from state.actor import state as state_handle
    # Changed parameters (`{"parameters": {name: value}}`) cart the entry
    # under a variant of the pipeline, kept as long as an entry names it.
    try:
        name, record = presets.variant(pipeline_name, (request.get_json(silent=True) or {}).get("parameters") or {})
    except ValueError as e:
        return {"error": str(e)}, 400
    if record is not None:
        context.pipeline_presets = {**presets.stored(), name: record}
    cart = list(context.shopping_cart or [])
    added = [e for e in _cart_entries(object_type, object_id, name) if e not in cart]
    if added:
        context.shopping_cart = cart + added
        state_handle.drain_and_restart()
    announce("reload_data")
    return Response(status=204)


@app.route("/api/shopping_cart/<object_type>/<object_id>/<path:pipeline_name>", methods=["DELETE"])
def remove_from_shopping_cart(object_type, object_id, pipeline_name):
    """Remove an entry from the cart. Its products are no longer declared:
    the next pass's orphan sweep deletes them (raw frames are never touched)."""
    from web_server.backend.announcer import announce
    from state.actor import state as state_handle
    cart = list(context.shopping_cart or [])
    gone = set(_cart_entries(object_type, object_id, pipeline_name))
    kept = [e for e in cart if tuple(e) not in gone]
    if len(kept) != len(cart):
        context.shopping_cart = kept
        from pipelines import presets
        variants = presets.stored()
        used = presets.in_use(variants, kept)
        if used != variants:
            context.pipeline_presets = used
    state_handle.drain_and_restart()
    announce("reload_data")
    return Response(status=204)


@app.route("/api/shopping_cart/footprints")
def get_cart_footprints():
    """Bytes on disk per cart entry, keyed "type/id/pipeline", as the last
    pass's orphan sweep measured them: what removing the entry frees."""
    return context.get("cart_footprints") or {}


def _cached_json(data, max_age=10):
    """Return a JSON response with Cache-Control headers."""
    response = jsonify(data)
    response.headers['Cache-Control'] = f'public, max-age={max_age}'
    return response


@app.route("/api/mosaics")
def mosaics():
    return _cached_json(context.ui_mosaics or {})


@app.route("/api/targets")
def targets():
    return _cached_json(context.ui_targets or {})


@app.route("/api/stacks")
def stacks():
    return _cached_json(context.ui_stacks or {})


@app.route("/api/catalog/entries")
def catalog_entries():
    """[designation, canonical name] for every catalog designation
    (NGC/IC/Sh2/LBN/LDN/B/vdB + Messier aliases). Lets the frontend
    resolve designation queries ("SH2 132", "M31") to the names that
    stacks/targets/mosaics are actually stored under."""
    from catalogs.ngc2000_catalog import designation_pairs

    return _cached_json(designation_pairs(), max_age=3600)


@app.route("/api/decision_overrides")
def decision_overrides():
    """All decision overrides for the frontend to resolve locally, plus the
    ids each level of quarantine resolves to (`decisions/quarantine.py`):
    the keys alone cannot say that a stack is out because its every run is,
    or a target because its every stack is."""
    from decisions.decisions import ObjectType
    from decisions.quarantine import Quarantine
    from web_server.backend.decisions import _serialize_key, _serialize_choice
    overrides = context.settings.decision_overrides or {}
    stacks = context.stacks or {}
    targets = context.ui_targets or {}
    mosaics = context.ui_mosaics or {}

    def stack_of(sid):
        ref = stacks.get(sid)
        return ref.get() if ref is not None else None

    quarantine = Quarantine(overrides, stack_of)
    keyed_stacks = [s for sid in quarantine.explicit[ObjectType.STACK] if (s := stack_of(sid))]
    return {
        "overrides": [
            # Calibration choices are plain strings (a stack hash, a path,
            # or "none"); only the binary decisions carry an enum.
            {"key": _serialize_key(k), "choice": _serialize_choice(v.choice)}
            for k, v in overrides.items()
        ],
        "quarantined": {
            "run": sorted(quarantine.explicit[ObjectType.RUN]
                          | {r for s in keyed_stacks for r in s.contents}),
            "stack": sorted(sid for sid in stacks if quarantine.stack(sid)),
            "target": sorted(tid for tid, t in targets.items()
                             if quarantine.target(tid, t["stack_ids"])),
            "mosaic": sorted(
                mid for mid, m in mosaics.items()
                if quarantine.mosaic(mid, ((tid, targets[tid]["stack_ids"])
                                           for tid in m["panel_target_ids"] if tid in targets))),
        },
    }


@app.route("/api/stacks/<stack_id>/detail")
def stack_detail(stack_id):
    """Return full stack detail including contents (runs with dependencies).

    This is fetched on demand when the user opens a specific stack,
    not on every page load.
    """
    from flask import jsonify, abort
    from decisions.resolve import resolve_calibration
    from stacks.convert_to_dict import convert_to_dict
    import numpy as np
    from spherical_geometry.polygon import SingleSphericalPolygon

    stack_ref = (context.stacks or {}).get(stack_id)
    if stack_ref is None:
        return abort(404)

    stack = stack_ref.get()

    # Resolve calibration so the UI shows which bias/dark/flat is assigned.
    cal_stacks = context.calibration_stacks or {}
    decisions = context.settings.decision_overrides
    stack = resolve_calibration(stack, cal_stacks, decisions)

    def transform(v):
        if type(v) is np.ndarray:
            return v.tolist()
        if type(v) is SingleSphericalPolygon:
            return v.points.tolist()
        return v

    result = convert_to_dict(
        stack, [["contents", "*", "metadata"]], transform=transform
    )

    # Per-run selected-vs-total so the RunsTab can show "10 frames
    # (6 selected)" — the runs here keep their FULL frame list (no
    # subframe selection applied), and this reflects the resolved
    # per-Stack quality setting (default keeps all).
    from decisions.subframe_selection import selected_counts_by_run

    counts = selected_counts_by_run(stack, decisions)
    for content_hash, run in result.get("contents", {}).items():
        if content_hash in counts:
            run["selected_frame_count"] = counts[content_hash][0]

    return jsonify(result)


@app.route("/api/calibration_stacks")
def calibration_stacks():
    return _cached_json(context.ui_calibration_stacks or {})


@app.route("/api/recent")
def recent():
    ui_targets = context.ui_targets or {}
    ui_mosaics = context.ui_mosaics or {}

    items = []
    for tid, t in ui_targets.items():
        if "newest_date" in t:
            items.append((("target", tid), t["newest_date"]))
    for mid, m in ui_mosaics.items():
        if "newest_date" in m:
            items.append((("mosaic", mid), m["newest_date"]))

    sorted_items = sorted(items, key=operator.itemgetter(1), reverse=True)
    return [i[0] for i in sorted_items]


# TODO: Loading stuff from the cache on every endpoint call is very slow.
@app.route("/api/flats/<width>/<height>/<filter>")
def flats_for_sensor_and_filter(width, height, filter):
    """Flats the user may pick from for a stack of this sensor and filter.

    Keyed on sensor GEOMETRY *and*, when the caller passes `?focal_length=`,
    the optical train — matching what `resolve_calibration` considers
    automatically (geometry bucket, then FOCALLEN refusal within 2%). This
    list is the manual-override path for the same decision, so offering a
    different candidate set than the automatic matcher would be its own bug:
    the two same-geometry rigs differ only by focal length, and a flat from
    the wrong train must not even appear as a tie-breaking option. Absent
    focal_length (or a candidate with none) is a wildcard, as in the matcher.
    It was keyed on the INSTRUME string, which silently returned nothing
    whenever a driver had renamed the camera.
    """
    from calibration.calibration_frames import focal_length_of, same_optical_train

    sensor = (int(width), int(height))
    raw = request.args.get("focal_length")
    target_focal = float(raw) if raw not in (None, "", "null") else None
    matching = [
        (k, s)
        for k, s in context.calibration_stacks.items()
        if s.image_type == "flat"
        and (s.width_pixels, s.height_pixels) == sensor
        and s.filter == filter  # calibration_stacks holds real Run objects
        and same_optical_train(target_focal, focal_length_of(s))
    ]
    # The masters `_default_choice` picks among first (night-sky and real
    # flats), then the star flats, which are only ever the user's choice.
    return ([k for k, s in matching if getattr(s, "kind", None) != "star"]
            + [k for k, s in matching if getattr(s, "kind", None) == "star"])


@app.route("/api/ray/status")
def ray_status():
    """The cluster as the 1 Hz sampler last saw it (`ray_metrics`): node list
    and totals plus the utilization histories. Ray-free — a web worker
    never joins the cluster, so this reads the sampler's snapshot rather
    than calling `ray.nodes()`."""
    from web_server.backend.ray_metrics import (
        get_cluster_summary, get_cpu_history, get_mem_history,
        get_object_store_history,
    )

    summary = get_cluster_summary()
    if summary is None:
        return jsonify(
            {
                "healthyNodes": 0,
                "unhealthyNodes": 0,
                "totalNodes": 0,
                "totalCPUs": 0,
                "totalRAM": 0,
                "nodes": [],
                "error": "No cluster sample yet — the head has not started sampling.",
            }
        )
    return jsonify(
        {
            **summary,
            # Last 60 samples of each utilization stream, oldest first.
            # CPU / memory / object-store are sampled in lockstep so
            # indices line up.
            "cpuHistory": get_cpu_history(),
            "memHistory": get_mem_history(),
            "objectStoreHistory": get_object_store_history(),
        }
    )


@app.route("/api/ray/publish_status")
def publish_ray_status():
    from web_server.backend.announcer import announce

    announce("ray_status")
    return Response(status=200)


@app.route("/api/logs/last_run")
def get_last_run_logs():
    return cache["last_run_logs"] or {}


@app.route("/api/ray/head_node_enabled", methods=["GET", "POST"])
def ray_head_node_enabled():
    from state.network_settings import get_network_settings, update_network_settings

    if request.method == "POST":
        data = request.get_json() or request.form
        enabled_str = data.get("enabled")

        if enabled_str is None:
            return jsonify({"error": 'Missing "enabled" parameter'}), 400

        try:
            enabled = bool(strtobool(enabled_str))
        except ValueError:
            return jsonify({"error": "Invalid boolean value"}), 400

        update_network_settings(ray_head_node_enabled=enabled)
        enqueue_action(dict(type="restart_ray"))
        return Response(status=200)

    return jsonify({"enabled": get_network_settings().ray_head_node_enabled})


@app.route("/api/network_interfaces", methods=["GET"])
def network_interfaces():
    """List candidate network interfaces for the cluster bind dropdown.

    Returns up-interfaces that have at least one IPv4 address, with
    their name, current IPv4 address, link speed (Mbps; 0 = unknown),
    and MTU. Loopback is excluded — not useful for cluster bind.
    """
    import socket as _socket
    import psutil

    stats = psutil.net_if_stats()
    addrs = psutil.net_if_addrs()
    out = []
    for name, st in stats.items():
        if not st.isup:
            continue
        ipv4 = next(
            (a.address for a in addrs.get(name, []) if a.family == _socket.AF_INET),
            None,
        )
        if ipv4 is None or ipv4.startswith("127."):
            continue
        out.append({
            "name": name,
            "ip": ipv4,
            "speed_mbps": st.speed,
            "mtu": st.mtu,
        })
    out.sort(key=lambda i: (-i["speed_mbps"], i["name"]))
    return jsonify({"interfaces": out})


@app.route("/api/network_settings", methods=["GET", "PATCH"])
def network_settings_endpoint():
    """Read or partially-update the per-node network/Ray settings.

    PATCH body fields are optional; any combination of
    `ray_head_node_enabled` and `cluster_interface` is accepted.
    A successful PATCH dispatches `restart_ray` so the change takes
    effect immediately.
    """
    from state.network_settings import get_network_settings, update_network_settings

    if request.method == "PATCH":
        data = request.get_json() or {}
        updates = {}
        if "ray_head_node_enabled" in data:
            updates["ray_head_node_enabled"] = bool(data["ray_head_node_enabled"])
        if "cluster_interface" in data:
            iface = data["cluster_interface"]
            updates["cluster_interface"] = iface if iface else None
        if updates:
            update_network_settings(**updates)
            enqueue_action(dict(type="restart_ray"))

    ns = get_network_settings()
    return jsonify({
        "ray_head_node_enabled": ns.ray_head_node_enabled,
        "cluster_interface": ns.cluster_interface,
    })


