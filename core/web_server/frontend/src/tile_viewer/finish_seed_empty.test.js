import { boundsOf, seedTable, seedValues } from './finish_seed';

const band = (sky, sigma, high) => ({ skyMedian: sky, skySigma: sigma, high, median: sky, sigma, p999: high });
const empty = { ...band(0, 0, 0), empty: true };
const slider = (name, seed, band) => ({ name, seed, band, lo: 0, hi: 1 });

// A partial narrowband set (2026-10-14): S absent (zero-filled, flagged empty),
// H and O measured. The empty band must not drag the pooled stretch to zero.
test('an empty band is left out of the pooled stretch and the coverage floor', () => {
  const withEmpty = seedTable([empty, band(0.005, 1e-5, 0.02), band(0.005, 1e-5, 0.02)], 'linear-sho');
  const without = seedTable([band(0.005, 1e-5, 0.02), band(0.005, 1e-5, 0.02)], 'linear-sho');
  expect(withEmpty.pooled.black).toBeCloseTo(without.pooled.black, 9);
  expect(withEmpty.pooled.white).toBeCloseTo(without.pooled.white, 9);
  expect(withEmpty.floor).toBeGreaterThan(0);
  expect(withEmpty.bands.map((b) => b.absent)).toEqual([1, 0, 0]);
});

test('a slider reads its band, a linked one the pool, and a mono image serves every band', () => {
  const params = [slider('s_sky', 'sky', 'r'), slider('o_sky', 'sky', 'b'), slider('tone_black', 'black', ''),
                  slider('trim_floor', 'floor', ''), slider('scnr', '', '')];
  const stats = [band(0.004, 1e-5, 0.02), band(0.005, 1e-5, 0.02), band(0.006, 1e-5, 0.02)];
  const table = seedTable(stats, 'linear-sho', boundsOf(params));
  const v = seedValues(params, table);
  expect(v.s_sky).toBe(0.004);
  expect(v.o_sky).toBe(0.006);
  expect(v.tone_black).toBeCloseTo(table.pooled.black, 12);
  expect(v.trim_floor).toBeCloseTo(0.6 * 0.004, 12);
  expect('scnr' in v).toBe(false);
  expect(seedValues(params, seedTable([band(0.005, 1e-5, 0.02)], 'linear')).o_sky).toBe(0.005);
});

test('a seed is clamped to the slider range it will be applied under', () => {
  const params = [{ name: 'tone_white', seed: 'white', band: '', lo: 0.05, hi: 1 }];
  const table = seedTable([band(0.005, 1e-5, 0.02)], 'linear', boundsOf(params));
  expect(table.pooled.white).toBe(0.05);                     // clamped before the midtones solve
  expect(seedValues(params, table).tone_white).toBe(0.05);
});

test('a display-referred picture seeds the identity stretch', () => {
  const params = [slider('tone_black', 'black', ''), slider('tone_white', 'white', ''), slider('s_sky', 'sky', 'r')];
  expect(seedValues(params, seedTable(null, 'display'))).toEqual({ tone_black: 0, tone_white: 1 });
});
