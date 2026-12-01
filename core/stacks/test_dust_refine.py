"""A run's mote shadows read at full resolution (`stacks/dust_refine.py`):
the epoch's coarse profile misses a sharp edge by a percent or two of the
sky; the refined one brings the corrected light under TOLERANCE."""
import numpy as np
from astropy.io import fits

from stacks.dust_epochs import TOLERANCE, Mote, MoteModel, render_motes
from stacks.dust_refine import refine_motes

H, W = 600, 800
TRUE = (500.3, 300.6, 20.0, 0.15)         # centre, radius, depth of a sharp-edged shadow
SKY, OFFSET = 250.0, 50                    # ADU above a pedestal of 10 x OFFSET (as the dust maps take it); the
                                           # noise below is 6 % of it per pixel, as a real narrowband sub's is


def _true_shadow(xx, yy):
    x, y, r, depth = TRUE
    return 1.0 - depth / (1.0 + np.exp((np.hypot(xx - x, yy - y) - r) / 2.5))


def _subs(tmp_path, n=32, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    vignette = 1.0 - 0.1 * ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / 400.0 ** 2
    shadow = _true_shadow(xx, yy)
    frames = []
    for i in range(n):
        img = SKY * vignette * shadow
        dx, dy = rng.uniform(-15, 15, 2)                   # the stars dither; the dust does not
        for _ in range(40):
            sx, sy, peak = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(400, 4000)
            img += peak * np.exp(-((xx - sx - dx) ** 2 + (yy - sy - dy) ** 2) / (2 * 2.0 ** 2))
        img += 10.0 * OFFSET + rng.normal(0, 15, (H, W))
        p = tmp_path / f"sub_{i:02d}.fit"
        fits.writeto(p, np.clip(img, 0, 65535).astype(np.uint16), fits.Header({"OFFSET": OFFSET}))
        frames.append((p, {"NAXIS1": W, "NAXIS2": H, "OFFSET": OFFSET}))
    return frames


def _coarse_model():
    """What the fold reads off 8 px blocks: the true profile blurred over a
    block, sampled every 4 px, the centre rounded to 2 px."""
    r = np.arange(0, 400) / 10.0
    true = 0.15 / (1.0 + np.exp((r - 20.0) / 2.5))
    blurred = np.convolve(true, np.ones(80) / 80, mode="same")       # an 8 px box
    prof = tuple(float(blurred[int(k * 40)]) for k in range(0, 9))    # every 4 px to 32 px
    return MoteModel.of((Mote(502.0, 302.0, 32.0, prof),), epoch="rig/O:1", final=True, error=0.001)


def _residual(model):
    yy, xx = np.mgrid[:H, :W]
    corrected = _true_shadow(xx, yy) / render_motes(model, (H, W), 8)
    d = np.hypot(xx - TRUE[0], yy - TRUE[1])
    return max(abs(float(np.median(corrected[(d >= r) & (d < r + 1)])) - 1.0) for r in range(0, 30))


def test_the_refined_shadow_corrects_a_sharp_edge_the_coarse_one_misses(tmp_path):
    frames = _subs(tmp_path)
    coarse = _coarse_model()
    refined = refine_motes(frames, coarse, run="run-1")
    (m,) = refined.motes
    assert refined.run == "run-1" and refined.epoch == coarse.epoch and m.step == 1.0
    assert abs(m.x - TRUE[0]) < 0.5 and abs(m.y - TRUE[1]) < 0.5
    assert abs(m.depth - TRUE[3]) < 0.005 and 22 <= m.extent <= 30
    assert _residual(coarse) > 0.01                       # the ring every corrected master showed
    assert _residual(refined) < TOLERANCE


def test_a_mote_that_cannot_be_read_keeps_the_epochs_shadow(tmp_path):
    """Too shallow to read, or off the frame: the epoch's mote stays as it is,
    so the correction never gets worse than before."""
    frames = _subs(tmp_path, n=4)
    faint = Mote(200.0, 150.0, 24.0, (0.001, 0.001, 0.0005, 0.0))
    edge = Mote(795.0, 300.0, 24.0, (0.05, 0.05, 0.02, 0.0))
    model = MoteModel.of((faint, edge), epoch="rig/O:1")
    refined = refine_motes(frames, model, run="run-2")
    assert refined.motes == model.motes and refined.run == "run-2"


def test_a_soft_mote_keeps_the_epochs_shadow():
    """The fold's block sampling cannot miss a gentle edge by more than
    TOLERANCE, and the pooled epoch profile beats one run's noisy read of a
    low-contrast shadow: a soft mote is left alone, a sharp one is read."""
    from stacks.dust_refine import worth_refining
    assert worth_refining(Mote(100.0, 100.0, 48.0, (0.19, 0.19, 0.1)))         # 19 % over 48 px
    assert worth_refining(Mote(100.0, 100.0, 120.0, (0.024, 0.024, 0.01)))     # 2.4 % over 120 px, just
    assert not worth_refining(Mote(100.0, 100.0, 160.0, (0.005, 0.005, 0.002)))  # the S filter's 0.5 % over 160 px
    assert not worth_refining(Mote(100.0, 100.0, 300.0, (0.017, 0.017, 0.01)))   # 1.7 % over 300 px


def test_too_few_subs_keep_the_epochs_shadow(tmp_path):
    """One, two or three subs cannot median their stars out or read a core
    to half a percent: the run takes the epoch's shadows unchanged."""
    frames = _subs(tmp_path, n=3)
    coarse = _coarse_model()
    refined = refine_motes(frames, coarse, run="run-3")
    assert refined.motes == coarse.motes and refined.run == "run-3" and refined.epoch == coarse.epoch


def test_the_thresholds_are_arguments_of_the_node():
    """A changed gate or rule must move the node's key, and only its
    arguments do: `calibrate` passes the module's constants in."""
    import inspect
    from stacks.dust_refine import refine_run_motes
    params = list(inspect.signature(refine_run_motes).parameters)
    assert params == ["run", "model", "min_subs", "max_subs", "star_sigma", "edge"]
