"""The All-Sky Image's endpoints.

* `/api/sky` -- the skies the library holds, one per filter, and every
  registered pipeline: whether the sky is carted under it, and per filter
  the viewer's map name (`AstroFlow-<pipeline slug>-<F>`, served by
  `/api/healpix/...`), whether its manifest is published, with its mtime
  and region count, and the members the last run left without a master
  (`leftOut`).
* `/hips/<name>/<path>` -- a sky as a standard HiPS tree over HTTP, for
  Aladin and any other HiPS client: `properties`, `Moc.fits`,
  `Norder3/Allsky.fits`, `Norder<k>/Dir<d>/Npix<n>.fits`. Rendered from the
  products on request (`allsky.manifest`); nothing is written.
"""
import re

from flask import Blueprint, Response, abort, jsonify

from allsky.manifest import manifest_size
from allsky.maps import load_map, map_mtime, map_name, sky_manifest, sky_of_map, sky_pipelines, slugify
from allsky.sky import FILTERS
from context import local_context as context
from dependency_graph.members import unfinished_key

sky_bp = Blueprint("sky", __name__)
_TILE = re.compile(r"Norder(\d+)/Dir(\d+)/Npix(\d+)\.fits")


@sky_bp.route("/api/sky")
def skies():
    cart = {(i, p) for t, i, p in (context.shopping_cart or []) if t == "sky"}
    refs = context.skies or {}
    members = {sid: set(ref.get().stack_ids) for sid, ref in refs.items()}
    out_skies = [{"filter": f, "id": f"sky-{f}", "exists": f"sky-{f}" in refs} for f in FILTERS]
    pipelines = []
    for pipeline in sky_pipelines():
        filters = []
        for f in FILTERS:
            sid = f"sky-{f}"
            left_out = context.get(unfinished_key("sky", sid, pipeline)) or {}
            entry = {"filter": f, "id": sid, "name": map_name(pipeline, f), "carted": (sid, pipeline) in cart,
                     "published": False,
                     "leftOut": [{"stack": s, **why} for s, why in sorted(left_out.items())
                                 if s in members.get(sid, ())]}
            try:
                path = sky_manifest(pipeline, f)
                max_order, regions = manifest_size(path)
                entry.update(published=True, mtime=map_mtime(path), maxOrder=max_order,
                             regions=regions, path=str(path))
            except FileNotFoundError:
                pass
            filters.append(entry)
        pipelines.append({"name": pipeline, "slug": slugify(pipeline),
                          "carted": any(e["carted"] for e in filters), "filters": filters})
    return jsonify({"skies": out_skies, "pipelines": pipelines})


def _sky_map(name: str):
    if sky_of_map(name) is None:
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
