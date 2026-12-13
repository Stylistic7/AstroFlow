import { render, screen, within } from '@testing-library/react';
import SitesPanel, { accuracyWord, coverage, place } from './SitesPanel.jsx';

const grid = [...Array(16)].map((_, i) => [...Array(36)].map(() => (i < 8 ? 10 : null)));
const SITES = [
  { key: 'a', lat: 37.75, lon: -122.42, frames: 10157, runs: 996, usable_frames: 10065, moonlit_frames: 3756,
    newest_run: '2026-12-13T04:07:05', reason: '', samples: [[40, 200, true]], grid, sigma: null,
    min_runs: 20, min_explained: 0.4,
    explained_by_filter: { H: 0.73, O: 0.77, R: 0.48, none: -0.2 },
    gate: { previous: '8adcfbac12ffc2cc', kept: true, change: 0.202, noise: 0.215, local: 1.67, local_significance: 1.9, amplitudes_changed: false },
    model: { hash: '8adcfbac12ffc2cc', runs: 635, frames: 6305, explained: 0.744, explained_moonlit: 0.182,
             amplitudes: { H: { city: 0.44, moon: 1.15, nights: 42 }, O: { city: 1.03, moon: 0, nights: 0 } } } },
  { key: 'b', lat: -34.54, lon: 139.57, frames: 187, runs: 16, usable_frames: 160, moonlit_frames: 33,
    newest_run: '2026-02-16T17:04:53', reason: 'needs at least 20 moonless dark runs; has 15', samples: [],
    grid: null, model: null, min_runs: 20, min_explained: 0.4 },
  { key: 'c', lat: 26.72, lon: 100.03, frames: 946, runs: 105, usable_frames: 944, moonlit_frames: 432,
    newest_run: '2023-02-20T12:37:20', reason: 'the shape explains only 24% of the tilt changes within runs',
    samples: [], grid: null, model: null, min_runs: 20, min_explained: 0.4 },
];

beforeEach(() => {
  global.fetch = jest.fn(() => Promise.resolve({ ok: true, json: () => Promise.resolve(SITES) }));
});

test('a modelled site answers how much data, how accurate, how settled, and moonlight', async () => {
  render(<SitesPanel />);
  const site = (await screen.findAllByTestId('site'))[0];
  expect(within(site).getByText('37.75° N, 122.42° W')).toBeTruthy();
  expect(within(site).getByText('10,157 frames over 996 runs')).toBeTruthy();
  expect(within(site).getByText('Predicts 74% of the glow\'s changes')).toBeTruthy();
  expect(within(site).getByText('Good')).toBeTruthy();
  expect(within(site).getByText('Settled')).toBeTruthy();
  expect(within(site).getByText('Corrected in H')).toBeTruthy();
  expect(within(site).getByText('1 of 2 filters')).toBeTruthy();
  expect(within(site).getAllByTestId('quality')).toHaveLength(4);
});

test('a site without a model says why, with its progress when the bar is a count of runs', async () => {
  render(<SitesPanel />);
  expect(await screen.findByText('Not enough data for a model')).toBeTruthy();
  expect(screen.getByText('15 of 20')).toBeTruthy();
  expect(screen.getByText('No model: the shape explains only 24% of the tilt changes within runs.')).toBeTruthy();
});

test('coverage weighs the sky by solid angle; places and accuracy read as words', () => {
  const low = coverage(grid);                         // the eight lowest rows: 15°–50°
  expect(low).toBeGreaterThan(0.6);                   // more sky than half the rows, as low rows are wider
  expect(low).toBeLessThan(0.75);
  expect(place(-34.54, 139.57)).toBe('34.54° S, 139.57° E');
  expect(accuracyWord(0.85, 0.4)[0]).toBe('Excellent');
  expect(accuracyWord(0.45, 0.4)[0]).toBe('Fair');
});
