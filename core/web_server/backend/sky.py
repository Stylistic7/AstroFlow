"""The All-Sky Image's endpoints.

* `/api/sky` -- the skies: per filter, whether it is carted, its map name
  for the viewer (`AstroFlow-<F>`, served by `/api/healpix/...`), and the
  published manifest's mtime and region count.
* `/hips/<name>/<path>` -- the sky as a standard HiPS tree over HTTP, for
  Aladin and any other HiPS client: `properties`, `Moc.fits`,
  `Norder3/Allsky.fits`, `Norder<k>/Dir<d>/Npix<n>.fits`. Rendered from the
  products on request (`allsky.manifest`); nothing is written.
"""
import re

from flask import Blueprint, Response, abort, jsonify

from allsky.maps import SKY_NAME, load_map, sky_manifest
from allsky.sky import FILTERS
from context import local_context as context

sky_bp = Blueprint("sky", __name__)
PIPELINE = "All-Sky Image"
_TILE = re.compile(r"Norder(\d+)/Dir(\d+)/Npix(\d+)\.fits")


@sky_bp.route("/api/sky")
def skies():
    cart = {(t, i) for t, i, p in (context.shopping_cart or []) if p == PIPELINE}
    known = set(context.skies or {})
    out = []
    for f in FILTERS:
        entry = {"filter": f, "name": f"AstroFlow-{f}", "id": f"sky-{f}", "exists": f"sky-{f}" in known,
                 "carted": ("sky", f"sky-{f}") in cart, "published": False}
        try:
            path = sky_manifest(f)
            m = load_map(entry["name"])
            entry.update(published=True, mtime=m.mtime, maxOrder=m.max_order,
                         regions=len(m.tree.regions), path=str(path))
        except (FileNotFoundError, ValueError):
            pass
        out.append(entry)
    return jsonify({"skies": out, "pipeline": PIPELINE})


def _sky_map(name: str):
    if not SKY_NAME.fullmatch(name):
        return abort(404)
    try:
        return load_map(name)
    except FileNotFoundError:
        return abort(404)


@sky_bp.route("/hips/<name>/<path:rel>")
def hips(name: str, rel: str):
    from allsky.manifest import allsky_fits, hips_properties, hips_tile_fits, moc_fits
    m = _sky_map(name)
    source = m.tree
    if rel == "properties":
        return Response(hips_properties(source, name, m.mtime, m.stats), mimetype="text/plain")
    if rel == "Moc.fits":
        return Response(moc_fits(source), mimetype="application/fits")
    if rel == "Norder3/Allsky.fits":
        return Response(allsky_fits(source), mimetype="application/fits")
    tile = _TILE.fullmatch(rel)
    if tile is None:
        return abort(404)
    order, npix = int(tile.group(1)), int(tile.group(3))
    if order > m.max_order or npix >= 12 << (2 * order):
        return abort(404)
    raster = source.tile(order, npix)
    if raster is None:
        return abort(404)
    resp = Response(hips_tile_fits(raster, order, npix), mimetype="application/fits")
    resp.headers["Cache-Control"] = "public, max-age=300"
    return resp
