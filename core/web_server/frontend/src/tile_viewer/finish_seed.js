/**
 * Starting values measured from the image, for the sliders that ask for them.
 *
 * A finish's sliders declare a `seed` (what measurement they start at) and a
 * `band` (which band of the primary input it is measured on, '' pooling every
 * band). `seedTable` turns input 0's per-band stats (tile_metadata
 * `inputs[0].channelStats`) into every value a finish may ask for, and
 * `seedValues` reads them off for one finish's sliders. The stretch is the
 * PixInsight STF AutoStretch recipe:
 *   black    = skyMedian − 2.8σ        (clip the noise floor)
 *   white    = high                    (bracket the top so the midtones stays sane)
 *   midtones = solve(sky → target)     (map the background to a target grey)
 * Twin of core/finishes/seeding.py — the server-side bake must land on the
 * same numbers, so the recipe changes in both places or neither.
 */

// Where the BACKGROUND lands in display units. 0.10 puts a real broadband
// frame's background at ~0.11 and p99 at ~0.6, so the frame actually uses the
// screen; lower values render a frame that is ~99% background as almost
// entirely dark — correct by the recipe, unusable to look at.
export const TARGET = 0.10;

/** The MTF midtones m with MTF(m, x0) == target (closed form). */
function solveMidtones(x0, target) {
    const denom = 2 * target * x0 - target - x0;
    if (Math.abs(denom) < 1e-12) return 0.5;
    return Math.min(0.999, Math.max(1e-4, (x0 * (target - 1)) / denom));
}

const mean = (a) => a.reduce((s, x) => s + x, 0) / Math.max(a.length, 1);

function clampTo(v, b) {
    return b ? Math.min(b.hi, Math.max(b.lo, v)) : v;
}

// The stretch for one band's stats → { black, white, mid }.
//
// 2026-09-03 recalibration (validated on the γ Cyg starless mosaics):
//   * SKY anchoring — black + midtones derive from the sky-subset stats
//     (`skyMedian`/`skySigma`, shipped when the backend can compute them on
//     the COMPOSITE = starless + stars). Every band's displayed sky then
//     lands on the same target grey, so the background renders neutral.
//   * BRIGHT white anchor — `high` (= max(p99.9, median + 60σ)). NOT p99: an
//     astro frame is ~99% background, so p99 sits a few sigma above sky, the
//     span collapses, and everything brighter than sky+noise blows out.
//
// `bpB`/`wpB` are the DECLARED ranges of the black and white sliders that
// will take these values. Clamping here — before solving midtones — is
// load-bearing: the viewer clamps whatever it applies, so a midtones solved
// for an out-of-range span renders the background at the wrong level
// (measured 2026-09-03: a white range starting at 0.02 against a natural
// white of 0.0088 rendered the background near-black).
function channelStf(c, target, bpB, wpB) {
    const med = c.skyMedian ?? c.median;
    const sig = c.skySigma ?? c.sigma;
    const bright = c.high ?? c.p999 ?? c.p99;
    const black = clampTo(Math.max(0, med - 2.8 * sig), bpB);
    let white = clampTo(Math.max(bright, black + Math.max(0.02 * med, 1e-6)), wpB);
    if (white <= black) white = black + 1e-6;
    const x0 = (med - black) / Math.max(white - black, 1e-6);
    return { black, white, mid: solveMidtones(x0, target) };
}

// Every seed one band offers: its stretch, and the pinned-stretch anchors
// (sky median, sky noise, bright level) measured on the STARLESS stats when
// the backend ships them — that stretch never sees the stars.
function bandValues(c, anchors, target, bounds, band) {
    const a = anchors ?? c;
    return {
        ...channelStf(c, target, bounds('black', band), bounds('white', band)),
        sky: a.skyMedian ?? a.median,
        sigma: a.skySigma ?? a.sigma,
        high: a.high ?? a.p999 ?? a.p99,
        // An all-zero band (a partial narrowband set's missing filter) is
        // absent from the image; the framework's coverage trim skips it.
        absent: (a.empty || c.empty) ? 1 : 0,
    };
}

// A display-referred input (an already-stretched picture) seeds the identity
// stretch: nothing to lift, nothing to trim; the anchors keep their defaults.
function identityTable(nBands) {
    const band = () => ({ black: 0, white: 1, mid: 0.5 });
    return { bands: Array.from({ length: Math.max(nBands, 1) }, band), pooled: band(), floor: 0, star_white: 1 };
}

/** Every seed a finish may ask for, from input 0's per-band stats
 * (`{ skyMedian, skySigma, high, ... }` per band) and, for the pinned-stretch
 * anchors, the starless stats when shipped. `boundsFor(seed, band)` is the
 * finish's declared `{lo, hi}` for the slider seeded by `seed` on `band` (see
 * `boundsOf`). Returns
 *   { bands: [{ black, white, mid, sky, sigma, high, absent }, one per band],
 *     pooled: the same over every band, floor, star_white }
 * or null without stats. */
export function seedTable(channelStats, colorspace, boundsFor = null, target = TARGET,
                          starlessStats = null) {
    if (colorspace === 'display') return identityTable(channelStats?.length ?? 1);
    if (!channelStats || !channelStats.length) return null;
    const b = (seed, band) => (boundsFor ? boundsFor(seed, band) : null);
    const bands = channelStats.map((c, i) => bandValues(
        c, (starlessStats ?? channelStats)[i] ?? null, target, b, 'rgb'[i] ?? ''));
    // POOLED values come from pooled stats under the linked sliders' own
    // ranges — not the mean of separately-solved midtones, which is only
    // self-consistent when every band shares a span. An `empty` band (absent
    // from a partial narrowband set, all zeros) has no statistics to pool.
    const present = channelStats.filter((c) => !c.empty);
    const pool = present.length ? present : channelStats;
    const pooled = bandValues({
        skyMedian: mean(pool.map((c) => c.skyMedian ?? c.median)),
        skySigma: mean(pool.map((c) => c.skySigma ?? c.sigma)),
        high: mean(pool.map((c) => c.high ?? c.p999 ?? c.p99)),
    }, null, target, b, '');
    // Coverage floor for the framework's ragged-edge trim: partial-coverage
    // rolloff pixels (between no-data zero and the sky pedestal) render as
    // no-data. 60% of the faintest band's sky level — comfortably above any
    // ramp, comfortably below real sky.
    const skyMin = Math.min(...pool.map((c) => c.skyMedian ?? c.median));
    return {
        bands,
        pooled,
        floor: skyMin > 0 ? 0.6 * skyMin : 0,
        // The stars layer is normalised by the same bright anchor the image
        // white uses; without it the stars curve saw raw linear star pixels
        // (~0.005) and screened a 3% brightening (2026-09-03).
        star_white: mean(bands.map((v) => v.white)),
    };
}

/** Starting values for the sliders of `params` that declare a `seed`, read
 * off the table by each slider's `band` (a mono image's one band serves every
 * band) and clamped to the slider's range. */
export function seedValues(params, table) {
    const out = {};
    for (const p of params) {
        if (!p.seed) continue;
        let v;
        if (typeof table[p.seed] === 'number') {
            v = table[p.seed];
        } else {
            const src = p.band
                ? table.bands[Math.min('rgb'.indexOf(p.band), table.bands.length - 1)]
                : table.pooled;
            v = src?.[p.seed];
        }
        if (v == null || !Number.isFinite(v)) continue;
        out[p.name] = Math.min(p.hi, Math.max(p.lo, v));
    }
    return out;
}

/** The `boundsFor` of a finish: the declared range of the slider seeded by
 * `seed` on `band`, or null when the finish has none. */
export function boundsOf(params) {
    return (seed, band) => {
        const p = params.find((q) => q.seed === seed && (q.band || '') === band);
        return p ? { lo: p.lo, hi: p.hi } : null;
    };
}
