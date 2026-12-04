import { fireEvent, render, screen } from '@testing-library/react';
import SkyFlatsPanel from './SkyFlatsPanel.jsx';

const RIG = { key: 'r1', name: 'RedCat', ip: '10.0.0.5', focal_mm: 250, pixel_um: 3.76, sensor: [9576, 6388],
  fov_deg: [8.25, 5.5], filters: [{ filter: 'H', exposure_s: 300, frames_per_pane: 4, sky_flats: [] }] };
const PANES = [1, 2, 3, 4, 5].map((i) => ({ name: `SkyFlat H F12 ${i}`, ra_deg: 180 + 0.01 * i, dec_deg: -30.5 }));
const FIELD = { id: 'F12', ra_deg: 180, dec_deg: -30.5, fits: true, long_enough: true, window_h: 3,
  window_start_utc: '2026-12-05T04:00Z', window_end_utc: '2026-12-05T07:00Z', max_alt_deg: 70,
  stars_brighter_than_g11: 0, panes: PANES };

beforeEach(() => {
  global.fetch = jest.fn((url) => Promise.resolve({
    ok: true,
    json: () => Promise.resolve(String(url).startsWith('/api/sky_flats/fields')
      ? { rig: 'r1', date: '2026-12-04', plan_minutes: 120, fields: [FIELD] }
      : { rigs: [RIG] }),
  }));
});

test('opening the plan dialog fills in the Telescopius panes of the best field, with a copy button and no preview', async () => {
  render(<SkyFlatsPanel />);
  fireEvent.click(await screen.findByText('Plan…'));
  const panes = await screen.findByText(/SkyFlat H F12 1, 12hr 00' 02", -30º 30' 00", 0.0, 495.00, 330.00, 20%, 1, 1/);
  expect(panes.textContent.split('\n')).toHaveLength(6);                  // the header and five panes
  expect(global.fetch.mock.calls.some(([u]) => String(u).includes('filter=H'))).toBe(true);
  expect(screen.getByText('Copy')).toBeTruthy();
  expect(screen.queryByText('Preview')).toBeNull();
  expect(screen.getByRole('button', { name: 'Add to ASIAir' })).not.toBeDisabled();
});
