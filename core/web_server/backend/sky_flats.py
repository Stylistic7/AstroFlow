"""Night-sky flats panel: what each rig has and where to shoot the next one,
as a Telescopius plan that runs anywhere; a rig whose ASIAir is online can
also have the plan written into it.

  * `GET  /api/sky_flats` — per rig and filter: the night-sky flats built so
    far (with the quality the build recorded) and the exposure the rig
    usually uses in that filter.
  * `GET  /api/sky_flats/fields` — the blank fields best placed for a rig on
    a night (`stacks/sky_flat_plans.rank_fields`), each with its five SkyFlat
    panes for the filter asked, which the panel shows as Telescopius pane
    lines the moment a field is picked, without the ASIAir.
  * `POST /api/sky_flats/plan` — those five panes around a field for one
    filter and exposure, ADDED to the rig's ASIAir as a new, disabled plan
    beside whatever is armed (enabling it is a tap on the tablet). Frames shot
    under those pane names group into one Stack that is a night-sky flat
    source without anyone promoting it.

Everything is read from the UI summaries, the observing sites and the device
list — no stack is loaded on a request.
"""
from __future__ import annotations

import datetime as _dt
import statistics

from flask import Blueprint, abort, jsonify, request

from context import local_context as context

sky_flats_bp = Blueprint("sky_flats", __name__)

NARROWBAND = ("H", "S", "O")
DEFAULT_EXPOSURE_S = 300.0
DEFAULT_FRAMES_PER_PANE = 4
FOCAL_TOLERANCE = 0.03


def _rigs() -> list[dict]:
    from planner.inventory import PIXEL_UM, SENSOR
    out = []
    for r in context.asiair_devices or []:
        focal = r.get("focal_len_mm")
        if not focal:
            continue
        out.append({"key": r["key"], "name": r.get("name") or r["key"], "ip": r.get("ip"),
                    "focal_mm": float(focal), "pixel_um": PIXEL_UM, "sensor": list(SENSOR)})
    return out


def _rig(key: str) -> dict:
    """The rig of the page with this key: a plan needs its optics only, so
    any rig will do, its ASIAir online or not."""
    for r in _rigs_of((context.ui_stacks or {}).values(), (context.ui_calibration_stacks or {}).values()):
        if r["key"] == key:
            return r
    abort(404, description=f"no rig {key!r}")


def _sites() -> list[dict]:
    """Where a plan can be made for: every observing site the library's
    frames state (the Observing Sites page's own list), the most used first."""
    table = context.get("site_models")
    reports = table.report if table is not None else []
    return [{"key": r["key"], "lat": r["lat"], "lon": r["lon"], "frames": r["frames"]}
            for r in sorted(reports, key=lambda r: -r["frames"])]


def _site(key: str | None) -> tuple[float, float]:
    """(lon, lat) of the site asked for by its key, else the most used one."""
    sites = _sites()
    for s in sites:
        if key in (None, "", s["key"]):
            return float(s["lon"]), float(s["lat"])
    abort(409 if not sites else 404,
          description="no observing site is known yet" if not sites else f"no observing site {key!r}")


def _same_train(focal, rig_focal: float) -> bool:
    try:
        return abs(float(focal) - rig_focal) <= FOCAL_TOLERANCE * rig_focal
    except (TypeError, ValueError):
        return False


def _role(filt) -> str:
    from pix.tasks.filters import normalize_filter
    return normalize_filter(str(filt)) or str(filt)


def _sky_flat_record(sf: dict) -> dict:
    from file_io.sidecar import get_section
    from stacks.sky_flat import sky_flat_master_path
    from stacks.sky_flat_ramp import ramp_of
    path = sky_flat_master_path(sf["stable_hash"], context.private_dir)
    q = (get_section(path, "sky_flat") or {}) if path else {}
    try:
        ramp = ramp_of(path) if path else None
    except (OSError, ValueError):
        ramp = None
    m = ramp or {}
    return {
        "ramp_pct": m.get("ramp_pct"), "ramp_angle_deg": m.get("angle_deg"),
        "vignetting_pct": m.get("vignetting_pct"),
        "structure_rms_pct": m.get("structure_rms_pct"), "structure_p2p_pct": m.get("structure_p2p_pct"),
        "flat_range_pct": m.get("flat_range_pct"), "structure_range_pct": m.get("structure_range_pct"),
        "id": sf["stable_hash"], "source_stack_id": sf.get("source_stack_id"),
        "frames": sf.get("n_frames"), "newest_date": sf.get("newest_date"),
        "built": path is not None, "good": q.get("good"), "reason": q.get("reason"),
        "motes_cleaned": len(q.get("motes") or []),
    }


def _rigs_of(lights, cals) -> list[dict]:
    """The rigs, as AstroFlow knows them: a camera (its identity's first 8 hex,
    as the Dust Correction page names it) at a focal length, read from the
    stacks themselves, so a rig's flats show with its ASIAir switched off. A
    rig is a night-sky flat's, or any light stack's on a train an ASIAir has
    reported; the ASIAir on the same train (focal length) lends its name,
    address and plans. An ASIAir whose train has no stack yet is a rig of
    its own, so the first flat can be planned."""
    from planner.inventory import PIXEL_UM, SENSOR
    asiairs = _rigs()
    rigs: dict[str, dict] = {}

    def found(s) -> dict | None:
        focal, cam = s.get("focal_length"), s.get("camera_id_short")
        return next((r for r in rigs.values()
                     if r["camera_id"] == cam and _same_train(focal, r["focal_mm"])), None)

    def new_rig(s) -> dict | None:
        focal, cam = s.get("focal_length"), s.get("camera_id_short")
        if not focal or not cam:
            return None
        air = next((a for a in asiairs if _same_train(focal, a["focal_mm"])), None)
        key = f"{cam}@{round(float(focal))}"
        rigs[key] = {"key": key, "camera_id": cam, "camera": s.get("camera"), "focal_mm": float(focal),
                     "pixel_um": PIXEL_UM, "sensor": list(SENSOR), "asiair": air and air["key"],
                     "name": air and air["name"], "ip": air and air["ip"], "exposures": {}, "flats": {}}
        return rigs[key]

    for c in cals:
        if c.get("kind") == "sky" and (r := found(c) or new_rig(c)):
            r["flats"].setdefault(_role(c.get("filter")), []).append(_sky_flat_record(c))
    for s in lights:
        if not s.get("exposure"):
            continue
        on_an_asiair = any(_same_train(s.get("focal_length"), a["focal_mm"]) for a in asiairs)
        if r := found(s) or (new_rig(s) if on_an_asiair else None):
            r["exposures"].setdefault(_role(s.get("filter")), []).append(float(s["exposure"]))
    for a in asiairs:
        if not any(r["asiair"] == a["key"] for r in rigs.values()):
            rigs[a["key"]] = {**a, "camera_id": None, "camera": None, "asiair": a["key"],
                              "exposures": {}, "flats": {}}
    return sorted(rigs.values(), key=lambda r: (r["focal_mm"], r["camera_id"] or ""))


@sky_flats_bp.route("/api/sky_flats")
def list_sky_flats():
    from stacks.sky_flat_plans import field_of_view_deg
    lights = (context.ui_stacks or {}).values()
    cals = (context.ui_calibration_stacks or {}).values()
    out = []
    for rig in _rigs_of(lights, cals):
        exposures, flats = rig.pop("exposures"), rig.pop("flats")
        filters = []
        for f in sorted(set(exposures) | set(flats), key=lambda f: ("HSOLRGB".find(f) % 99, f)):
            exp = statistics.median(exposures[f]) if f in exposures else DEFAULT_EXPOSURE_S
            filters.append({
                "filter": f,
                "exposure_s": exp,
                "frames_per_pane": DEFAULT_FRAMES_PER_PANE,
                "sky_flats": sorted(flats.get(f, []), key=lambda x: str(x.get("newest_date")), reverse=True),
            })
        fov = field_of_view_deg(rig["focal_mm"], rig["pixel_um"], tuple(rig["sensor"]))
        out.append({**rig, "fov_deg": [round(fov[0], 2), round(fov[1], 2)], "filters": filters})
    return jsonify({"rigs": out, "sites": _sites()})


def _night(arg: str | None, lon: float) -> _dt.date:
    if arg:
        return _dt.date.fromisoformat(arg)
    local = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(hours=lon / 15.0)
    return local.date()


def _panes(filt: str, field: dict, short_side_deg: float) -> list[tuple[str, float, float]]:
    """The five `(name, ra_deg, dec_deg)` panes of a sky-flat plan: the names
    the frames will carry and the J2000 centres around the field."""
    from stacks.sky_flat_plans import pane_centres, pane_names
    return [(name, ra, dec)
            for name, (ra, dec) in zip(pane_names(filt, field["id"]), pane_centres(field, short_side_deg))]


@sky_flats_bp.route("/api/sky_flats/fields")
def ranked_fields():
    from stacks.sky_flat_plans import field_of_view_deg, plan_minutes, rank_fields
    rig = _rig(request.args.get("rig", ""))
    filt = str(request.args.get("filter") or "").strip()
    if not filt:
        abort(400, description="missing filter")
    exposure = float(request.args.get("exposure_s", DEFAULT_EXPOSURE_S))
    frames = int(request.args.get("frames_per_pane", DEFAULT_FRAMES_PER_PANE))
    lon, lat = _site(request.args.get("site"))
    night = _night(request.args.get("date"), lon)
    minutes = plan_minutes(exposure, frames)
    _, short = field_of_view_deg(rig["focal_mm"], rig["pixel_um"], tuple(rig["sensor"]))
    ranked = rank_fields(rig["focal_mm"], rig["pixel_um"], tuple(rig["sensor"]), night, lon, lat, minutes)
    for f in ranked:
        f["panes"] = [{"name": name, "ra_deg": round(ra, 5), "dec_deg": round(dec, 5)}
                      for name, ra, dec in _panes(filt, f, short)]
    return jsonify({"rig": rig["key"], "date": night.isoformat(), "plan_minutes": round(minutes), "fields": ranked})


@sky_flats_bp.route("/api/sky_flats/plan", methods=["POST"])
def push_sky_flat_plan():
    from asiair.plan_push import ExposureRow, PlanTarget, build_plan, next_plan_id, push_plan, wheel_slots
    from asiair.rpc_session import AsiairSession
    from asiair.rsa_sign import default_key_path
    from stacks.sky_flat_plans import PANES, field_by_id, field_of_view_deg, plan_minutes

    body = request.get_json(force=True)
    rig = _rig(body.get("rig", ""))
    filt = str(body.get("filter") or "").strip()
    if not filt:
        abort(400, description="missing filter")
    exposure = float(body.get("exposure_s") or DEFAULT_EXPOSURE_S)
    frames = int(body.get("frames_per_pane") or DEFAULT_FRAMES_PER_PANE)
    if exposure <= 0 or frames <= 0:
        abort(400, description="exposure and frames per pane must be positive")
    try:
        field = field_by_id(str(body.get("field_id")))
    except KeyError as e:
        abort(400, description=str(e))
    night = _night(body.get("date"), _site(body.get("site"))[0])
    _, short = field_of_view_deg(rig["focal_mm"], rig["pixel_um"], tuple(rig["sensor"]))
    targets = [PlanTarget(name, ra, dec, (ExposureRow(filt, exposure, frames),))
               for name, ra, dec in _panes(filt, field, short)]
    name = f"AstroFlow sky flat {filt} {field['id']} {night.isoformat()}"
    summary = {"rig": rig["key"], "filter": filt, "field": field, "panes": PANES,
               "frames": PANES * frames, "exposure_s": exposure,
               "plan_minutes": round(plan_minutes(exposure, frames)),
               "targets": [{"name": t.name, "ra_deg": round(t.ra_deg, 5), "dec_deg": round(t.dec_deg, 5)}
                           for t in targets]}
    if not rig.get("ip"):
        abort(409, description=f"no ASIAir is online for rig {rig['key']}; copy the plan instead")
    key = default_key_path()
    if not key.exists():
        abort(409, description=f"no ASIAir signing key at {key}")
    with AsiairSession(rig["ip"]) as session:
        if not session.verify(key):
            abort(502, description=f"ASIAir {rig['ip']} refused the handshake")
        slots = wheel_slots(session)
        if filt not in slots:
            abort(400, description=f"filter {filt!r} is not in the wheel {sorted(slots)}")
        existing = session.call("get_plan") or []
        like = next((p for p in existing if p.get("enable")), existing[0] if existing else None)
        plan = build_plan(next_plan_id(session), name, targets, slots, night, like=like)
        try:
            result = push_plan(session, plan)
        except RuntimeError as e:
            abort(502, description=str(e))
    return jsonify({"plan_name": name, **summary, **result})


# The fine-structure view's diverging scale, from below the flat's level
# through neutral to above it: the stops of a dark-centred map, so the etalon's
# cells read on the page's light and dark grounds alike.
_DIVERGING = ((-1.0, (56, 152, 230)), (-0.5, (40, 88, 150)), (0.0, (28, 28, 30)),
              (0.5, (170, 80, 40)), (1.0, (245, 150, 60)))


def _diverging(t):
    """RGB uint8 for `t` in [-1, 1] on `_DIVERGING`."""
    import numpy as np
    xs = [x for x, _ in _DIVERGING]
    return np.stack([np.interp(t, xs, [c[k] for _, c in _DIVERGING]) for k in range(3)], -1).astype(np.uint8)


@sky_flats_bp.route("/api/sky_flats/<sky_flat_id>/thumbnail.png")
def sky_flat_thumbnail(sky_flat_id):
    """A stretched picture of the BUILT night-sky flat, to eyeball it.
    `view=flat` (the default): the flat itself in grey over its own 0.5-99.5 %
    range about its level — vignetting, a ramp, the strongest etalon cells.
    `view=structure`: what the vignetting and the ramp leave
    (`stacks.sky_flat_ramp.residual_of`) on a diverging scale symmetric about
    zero — the etalon's cells, residual dust. The ranges are the measurement's
    (`flat_range_pct`, `structure_range_pct`), the ones the panel labels."""
    import io

    import numpy as np
    from flask import send_file
    from PIL import Image
    from file_io.generic import read_image
    from stacks.sky_flat import sky_flat_master_path
    from stacks.sky_flat_ramp import SAMPLE, ramp_of, views_of

    path = sky_flat_master_path(sky_flat_id, context.private_dir)
    if path is None:
        abort(404, description=f"night-sky flat {sky_flat_id} is not built")
    view = request.args.get("view", "flat")
    if view not in ("flat", "structure"):
        abort(400, description=f"view must be flat or structure, not {view!r}")
    width = max(64, min(int(request.args.get("w", 360)), 1200))
    m = ramp_of(path) or {}
    img = np.asarray(read_image(path))
    if img.ndim == 3:
        img = img[..., 0]
    # The sampling the measurement used, so the picture's smoothing and the
    # legend's range are the same ones.
    flat, residual = views_of(img[::SAMPLE, ::SAMPLE])
    if view == "structure":
        span = (m.get("structure_range_pct") or 100 * float(np.nanpercentile(np.abs(residual), 99.5))) / 100
        pic = Image.fromarray(_diverging(np.clip(np.nan_to_num(residual) / max(span, 1e-9), -1, 1)))
    else:
        lo, hi = (np.asarray(m["flat_range_pct"]) / 100 if m.get("flat_range_pct")
                  else np.nanpercentile(flat, [0.5, 99.5]))
        v = np.clip((np.nan_to_num(flat, nan=float(np.nanmedian(flat))) - lo) / max(hi - lo, 1e-9), 0, 1)
        pic = Image.fromarray((v * 255).astype(np.uint8))
    if pic.width < width:                     # the full-size view: up, smoothly
        pic = pic.resize((width, round(width * pic.height / pic.width)), Image.LANCZOS)
    pic.thumbnail((width, width))
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    buf.seek(0)
    resp = send_file(buf, mimetype="image/png")
    resp.headers["Cache-Control"] = "max-age=3600"
    return resp
