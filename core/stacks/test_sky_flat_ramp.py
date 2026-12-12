"""The ramp measurement of a night-sky flat (`stacks/sky_flat_ramp.py`)."""
import numpy as np

from stacks.sky_flat_ramp import measure_ramp, residual_of

H, W = 400, 600


def _flat(ramp_pct=0.0, angle_deg=0.0, vignetting=0.08, seed=0, etalon=0.0):
    yy, xx = np.mgrid[0:H, 0:W]
    hd = 0.5 * np.hypot(W, H)
    x, y = (xx - (W - 1) / 2) / hd, (yy - (H - 1) / 2) / hd
    r2 = x * x + y * y
    flat = 1.0 - vignetting * r2
    if ramp_pct:
        t = np.radians(angle_deg)
        u = x * np.cos(t) + y * np.sin(t)                    # rises along angle_deg
        span = np.ptp(u)
        flat = flat + (ramp_pct / 100.0) * (u - u.mean()) / span
    if etalon:
        flat = flat + etalon * np.sin(xx / 9.0) * np.sin(yy / 7.0)   # cells a few tens of px across
    rng = np.random.default_rng(seed)
    flat = flat + 0.001 * rng.standard_normal(flat.shape)
    stars = rng.random(flat.shape) < 0.002                    # residual stars the clip must ignore
    flat[stars] += 0.2
    return flat


def test_centred_vignetting_alone_is_no_ramp():
    m = measure_ramp(_flat())
    assert m["ramp_pct"] < 0.05, m
    assert 7.0 < m["vignetting_pct"] < 9.0, m


def test_a_ramp_is_measured_with_its_size_and_direction():
    for angle in (0.0, 90.0, 225.0):
        m = measure_ramp(_flat(ramp_pct=1.0, angle_deg=angle))
        assert 0.8 < m["ramp_pct"] < 1.3, (angle, m)
        d = (m["angle_deg"] - angle + 180) % 360 - 180
        assert abs(d) < 10, (angle, m)


def test_nan_and_zero_pixels_are_ignored():
    f = _flat(ramp_pct=0.6, angle_deg=45.0)
    f[:20] = 0.0
    f[50:60, 100:200] = np.nan
    m = measure_ramp(f)
    assert 0.4 < m["ramp_pct"] < 0.8, m


def test_the_etalon_is_what_vignetting_and_ramp_leave():
    """Fine structure on top of the vignetting is measured on its own, and the
    vignetting does not leak into it."""
    plain = measure_ramp(_flat(vignetting=0.12))
    cells = measure_ramp(_flat(vignetting=0.12, etalon=0.004))
    assert plain["structure_rms_pct"] < 0.15, plain                 # only the 0.1 % pixel noise
    assert 0.18 < cells["structure_rms_pct"] < 0.25, cells           # sin·sin of 0.4 % has rms 0.2 %
    assert 11.0 < cells["vignetting_pct"] < 13.0, cells
    assert cells["structure_p2p_pct"] > 2 * plain["structure_p2p_pct"]
    lo, hi = cells["flat_range_pct"]
    assert lo < -9.0 and -0.5 < hi < 1.5, cells                       # the corners, darkest
    res = residual_of(_flat(vignetting=0.12, etalon=0.004))
    assert np.nanstd(res) < 0.01 and abs(np.nanmedian(res)) < 1e-3   # the vignetting is gone from it
