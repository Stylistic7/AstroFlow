import { fireEvent, render, screen } from '@testing-library/react';
import DustCorrectionPanel, { MIN_BAR_W, THUMB_GAP, THUMB_W, axisTicks, layoutThumbs, thumbWidth } from './DustCorrectionPanel.jsx';

const RIG = { camera: 'ZWO ASI6200MM Pro', camera_id: '61e051a5', focal_length: 351, width: 9576, height: 6388 };
const model = (epoch, motes = 0, final = true) => ({ epoch, final, error: final ? null : 0.012, hash: epoch, run: 'r',
  motes: Array.from({ length: motes }, (_, i) => ({ x: 1000 + 500 * i, y: 800, depth: 0.02, extent: 40 })) });
const epoch = (from, to, runs, pointings, m) => ({ from: `${from}T06:00:00+00:00`, to: `${to}T12:00:00+00:00`, runs, pointings, model: m });
// H: a 10-day epoch then a 90-day one; O: a single night, then the same 90-day epoch.
const REPORTS = [
  { system: 'sysH', rig: RIG, filter: 'H', runs: 5, epochs: [
    epoch('2024-01-01', '2024-01-11', 2, 3, model('h1', 2)),
    epoch('2024-01-11', '2024-04-10', 3, 4, model('h2', 0, false))] },
  { system: 'sysO', rig: RIG, filter: 'O', runs: 4, epochs: [
    epoch('2024-01-01', '2024-01-01', 1, 1, model('o1', 5)),
    epoch('2024-01-11', '2024-04-10', 3, 3, model('o2', 1))] },
];

beforeEach(() => {
  global.fetch = jest.fn(() => Promise.resolve({ ok: true, json: () => Promise.resolve(REPORTS) }));
});

const num = (el, attr) => Number(el.getAttribute(attr));

test('epochs are as wide as the days they span, on one axis shared by the filter rows', async () => {
  render(<DustCorrectionPanel />);
  const epochs = await screen.findAllByTestId('epoch');
  expect(epochs).toHaveLength(4);
  const [h1, h2, o1, o2] = epochs.map((g) => g.querySelector('rect'));
  // 90 days against 10, within the half-day the epochs' hours add.
  expect(num(h2, 'width') / num(h1, 'width')).toBeGreaterThan(8.4);
  expect(num(h2, 'width') / num(h1, 'width')).toBeLessThan(9.6);
  // A single night is still a visible, hoverable bar.
  expect(num(o1, 'width')).toBe(MIN_BAR_W);
  // The same dates land at the same x in both rows: the rows share the axis.
  expect(num(o2, 'x')).toBeCloseTo(num(h2, 'x'), 6);
  expect(num(o2, 'width')).toBeCloseTo(num(h2, 'width'), 6);
  expect(num(h2, 'x')).toBeGreaterThan(num(h1, 'x'));
});

test('a dust-change boundary sits at its date in every row that has it', async () => {
  render(<DustCorrectionPanel />);
  const boundaries = await screen.findAllByTestId('boundary');
  expect(boundaries.map((b) => b.getAttribute('data-date'))).toEqual(['2024-01-11', '2024-01-11']);
  expect(num(boundaries[0], 'x1')).toBeCloseTo(num(boundaries[1], 'x1'), 6);
});

test('the axis is labelled in months across a season and in years across several', async () => {
  render(<DustCorrectionPanel />);
  await screen.findAllByTestId('epoch');
  expect(screen.getByText('Feb 24')).toBeTruthy();
  expect(screen.getByText('Apr 24')).toBeTruthy();
  const years = axisTicks(Date.UTC(2021, 5, 1), Date.UTC(2026, 11, 1)).map(([, l]) => l);
  expect(years).toEqual(['2022', '2023', '2024', '2025', '2026']);
  const days = axisTicks(Date.UTC(2024, 0, 1), Date.UTC(2024, 0, 15)).map(([, l]) => l);
  expect(days[0]).toBe('Jan 1');
  expect(days).toHaveLength(15);
});

test('clicking an epoch pins its sensor drawing and counts under the timeline', async () => {
  render(<DustCorrectionPanel />);
  const epochs = await screen.findAllByTestId('epoch');
  expect(screen.queryByTestId('pinned-epoch')).toBeNull();
  fireEvent.click(epochs[2]);
  const card = await screen.findByTestId('pinned-epoch');
  expect(card.textContent).toContain('O · 2024-01-01 → 2024-01-01 · 1 day');
  expect(card.textContent).toContain('1 run · 1 pointing · 5 motes');
  expect(card.querySelectorAll('circle')).toHaveLength(5);
  fireEvent.click(epochs[2]);
  expect(screen.queryByTestId('pinned-epoch')).toBeNull();
});


const box = (g) => {
  const [, tx, ty] = g.getAttribute('transform').match(/translate\(([-0-9.e]+),([-0-9.e]+)\)/).map(Number);
  const r = g.querySelector('rect');
  return { x: tx, y: ty, w: num(r, 'width'), h: num(r, 'height') };
};

test('every epoch with motes gets a mote map under its row, tied to its bar; an epoch without motes gets none', async () => {
  render(<DustCorrectionPanel />);
  const maps = await screen.findAllByTestId('mote-map');
  expect(maps.map((m) => m.querySelectorAll('circle').length)).toEqual([2, 5, 1]);   // h1, o1, o2; h2 has no motes
  expect(screen.getAllByTestId('connector')).toHaveLength(3);
  const bars = screen.getAllByTestId('epoch').map((g) => g.querySelector('rect'));
  // H's map sits below H's bars and above O's.
  expect(box(maps[0]).y).toBeGreaterThan(num(bars[0], 'y') + num(bars[0], 'height'));
  expect(box(maps[0]).y).toBeLessThan(num(bars[2], 'y'));
  // Each connector starts at its epoch's bar and ends at the top centre of its map.
  const [c0] = screen.getAllByTestId('connector');
  expect(num(c0, 'x1')).toBeCloseTo(num(bars[0], 'x') + num(bars[0], 'width') / 2, 6);
  expect(num(c0, 'x2')).toBeCloseTo(box(maps[0]).x + box(maps[0]).w / 2, 6);
  expect(num(c0, 'y2')).toBeCloseTo(box(maps[0]).y, 6);
});

test('a map sits centred under its epoch when there is room, and maps never overlap', () => {
  const placed = layoutThumbs([200, 600], 64, 44, 992);
  expect(placed).toEqual([{ line: 0, x: 168 }, { line: 0, x: 568 }]);
  // A burst of epochs at one date fans out in date order around it, inside the bounds.
  const burst = layoutThumbs([500, 501, 502, 503, 504], 64, 44, 992);
  const xs = burst.map((p) => p.x);
  xs.slice(1).forEach((x, i) => expect(x - xs[i]).toBeGreaterThanOrEqual(64 + THUMB_GAP - 1e-9));
  expect((xs[0] + xs[4] + 64) / 2).toBeCloseTo(502, 0);
  // Pressed against an edge, they stay inside it.
  const edge = layoutThumbs([990, 991, 992], 64, 44, 992).map((p) => p.x);
  expect(edge[2] + 64).toBeLessThanOrEqual(992);
});

test('a crowded row shrinks its maps, then wraps them onto further lines in date order', () => {
  expect(thumbWidth(3, 948)).toBe(THUMB_W);
  expect(thumbWidth(20, 948)).toBe(43);
  expect(thumbWidth(40, 948)).toBe(36);
  const placed = layoutThumbs(Array.from({ length: 40 }, (_, i) => 500 + i), 36, 44, 992);
  expect(new Set(placed.map((p) => p.line))).toEqual(new Set([0, 1]));
  expect(placed.filter((p) => p.line === 0)).toHaveLength(23);
});
