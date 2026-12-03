"""The All-Sky Image: every master of a filter on one HEALPix sky.

What it does: each eligible stack of the filter is integrated by Siril,
plate-solved and calibrated with the Gaia gain and the pedestal, with
background extraction OFF (the diffuse emission is what the sky is for; a
shared master arrives calibrated already). Each master's sky level is
measured against the masters it overlaps and one offset per master is
solved for the whole filter. Then the sky is reduced one region at a time,
an order-4 HEALPix cell each, by proper coaddition at the order the finest
master reaching the region asks for, and the filter's manifest lists the
regions. The HEALPix viewer shows it; the HiPS facade serves it.

The cart holds one Sky per filter (`allsky/sky.py`), so a new H master
re-traces the H sky alone.
"""
from dataclasses import replace

import numpy as np

from allsky import reduce as rd
from allsky.regions import REGION_ORDER, regions_touched
from allsky.sky import Sky
from allsky.sky_nodes import coadd_region, measure_master_pairs, publish_sky, solve_sky_offsets
from context import context
from pipelines.decorators import pipeline
from pipelines.hybrid_siril_graxpert_oss_mosaic import post_processed_master

PIPELINE = "All-Sky Image"


def footprint_cone(stack) -> tuple[float, float, float]:
    """A stack's centre (lon, lat in degrees) and the radius to its farthest
    footprint vertex: all the geometry the recipe needs, from the stack alone."""
    lon0, lat0 = float(stack.center[0]), float(stack.center[1])
    ra, dec = stack.footprint.to_radec()
    c = np.radians([lon0, lat0])
    v0 = np.array([np.cos(c[1]) * np.cos(c[0]), np.cos(c[1]) * np.sin(c[0]), np.sin(c[1])])
    r, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    v = np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], axis=-1)
    radius = float(np.degrees(np.arccos(np.clip(v @ v0, -1.0, 1.0)).max()))
    return lon0, lat0, radius


def neighbours_of(cones: dict[str, tuple[float, float, float]]) -> dict[str, list[str]]:
    """For each stack, the stacks whose cones meet its own, by id."""
    ids = sorted(cones)
    lon = np.radians([cones[i][0] for i in ids]); lat = np.radians([cones[i][1] for i in ids])
    radius = np.array([cones[i][2] for i in ids])
    vec = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    sep = np.degrees(np.arccos(np.clip(vec @ vec.T, -1.0, 1.0)))
    meets = sep < radius[:, None] + radius[None, :]
    np.fill_diagonal(meets, False)
    return {ids[i]: [ids[j] for j in np.nonzero(meets[i])[0]] for i in range(len(ids))}


@pipeline(PIPELINE, processes=Sky)
def for_sky(sky, config):
    """The filter's manifest over every region its masters reach. A member
    whose master the last run could not make is made again, and kept off the
    sky until it lands (`Sky.blocked_ids`): one bad stack never holds the
    filter back."""
    config = replace(config, background_extraction=False)
    stacks = {sid: context.stacks[sid].get() for sid in sky.stack_ids if sid in context.stacks}
    masters = {sid: post_processed_master(stack, config) for sid, stack in stacks.items()}
    cones = {sid: footprint_cone(stack) for sid, stack in stacks.items() if sid not in sky.blocked_ids}
    # Offsets: each pair measured once, by the master whose id sorts first.
    measured = []
    for sid, others in neighbours_of(cones).items():
        later = [o for o in others if o > sid]
        if later:
            measured.append(measure_master_pairs(sky, masters[sid], *[masters[o] for o in later]))
    offsets = solve_sky_offsets(sky, sky.filter, *measured)
    # Regions: the cells each footprint reaches, at the finest reaching master's order.
    members: dict[int, list[str]] = {}
    for sid, (lon, lat, radius) in cones.items():
        for region in regions_touched(lon, lat, radius):
            members.setdefault(region, []).append(sid)
    regions = []
    for region in sorted(members):
        sids = sorted(members[region])
        order = max(REGION_ORDER, rd.order_for(min(float(stacks[s].image_scale) for s in sids), rd.TILE_WIDTH))
        regions.append(coadd_region(sky, sky.filter, region, order, offsets, *[masters[s] for s in sids]))
    return publish_sky(sky, sky.filter, *regions)
