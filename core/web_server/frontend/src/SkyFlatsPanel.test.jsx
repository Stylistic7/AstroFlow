import { fireEvent, render, screen, within } from '@testing-library/react';
import SkyFlatsPanel from './SkyFlatsPanel.jsx';

const RIG = { key: 'aaaa1111@250', asiair: 'r1', camera: 'ZWO ASI6200MM Pro', camera_id: 'aaaa1111', name: 'RedCat', ip: '10.0.0.5', focal_mm: 250, pixel_um: 3.76, sensor: [9576, 6388],
  fov_deg: [8.25, 5.5], filters: [{ filter: 'H', exposure_s: 300, frames_per_pane: 4, sky_flats: [] }] };
const PANES = [1, 2, 3, 4, 5].map((i) => ({ name: `SkyFlat H F12 ${i}`, ra_deg: 180 + 0.01 * i, dec_deg: -30.5 }));
const FIELD = { id: 'F12', ra_deg: 180, dec_deg: -30.5, fits: true, long_enough: true, window_h: 3,
  window_start_utc: '2026-12-05T04:00Z', window_end_utc: '2026-12-05T07:00Z', max_alt_deg: 70,
  stars_brighter_than_g11: 0, panes: PANES };

const FLAT = { id: 'f1', built: true, good: true, frames: 20, newest_date: 'Sat, 05 Dec 2026 06:17:22 GMT', motes_cleaned: 2,
  ramp_pct: 2.5, ramp_angle_deg: 170, vignetting_pct: 0.73, structure_rms_pct: 0.202, structure_p2p_pct: 0.87,
  flat_range_pct: [-1.98, 0.8], structure_range_pct: 0.535 };
const withFlat = (rig) => ({ ...rig, filters: [{ ...rig.filters[0], sky_flats: [FLAT, { ...FLAT, id: 'f0', newest_date: 'Mon, 01 Jun 2026 06:00:00 GMT' }] },
  { filter: 'R', exposure_s: 120, frames_per_pane: 4, sky_flats: [] }] });

const serve = (rigs) => {
  global.fetch = jest.fn((url) => Promise.resolve({
    ok: true,
    json: () => Promise.resolve(String(url).startsWith('/api/sky_flats/fields')
      ? { rig: 'r1', date: '2026-12-04', plan_minutes: 120, fields: [FIELD] }
      : { rigs, sites: [{ key: '37.75,-122.42', lat: 37.75, lon: -122.42, frames: 10000 }] }),
  }));
};

beforeEach(() => serve([RIG]));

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


test('a built flat is drawn large with what was measured of it; a filter without one says so', async () => {
  serve([withFlat(RIG)]);
  render(<SkyFlatsPanel />);
  const [h, r] = await screen.findAllByTestId('flat-card');
  const img = within(h).getByRole('img');
  expect(img.getAttribute('src')).toBe('/api/sky_flats/f1/thumbnail.png?w=720&view=flat');
  expect(h.textContent).toContain('0.7%');                 // vignetting
  expect(h.textContent).toContain('0.87% p–p');            // the etalon
  expect(h.textContent).toContain('2.5%');                 // the ramp
  expect(h.textContent).toContain('2 motes cleaned');
  expect(h.textContent).toContain('+1 older');
  expect(within(h).getByTestId('legend').textContent).toBe('−1.98%level+0.80%');
  // The etalon view swaps the picture and the legend to the residual's symmetric range.
  fireEvent.click(within(h).getByRole('button', { name: 'Etalon' }));
  expect(within(h).getByRole('img').getAttribute('src')).toBe('/api/sky_flats/f1/thumbnail.png?w=720&view=structure');
  expect(within(h).getByTestId('legend').textContent).toBe('−0.54%0+0.54%');
  expect(r.textContent).toContain('No night-sky flat yet');
  // Exposure and frames per pane are the plan's business, not the page's.
  expect(screen.queryByRole('spinbutton')).toBeNull();
});

test('the plan dialog carries the exposure and frames per pane, and asks for the fields with them', async () => {
  render(<SkyFlatsPanel />);
  fireEvent.click(await screen.findByText('Plan…'));
  const exposure = await screen.findByLabelText('Exposure (s)');
  expect(exposure.value).toBe('300');
  fireEvent.change(exposure, { target: { value: '180' } });
  await screen.findByText(/SkyFlat H F12 1/);
  expect(global.fetch.mock.calls.some(([u]) => String(u).includes('exposure_s=180'))).toBe(true);
});

test('a rig with no ASIAir online still shows its flats', async () => {
  serve([withFlat({ ...RIG, asiair: null, name: null, ip: null })]);
  render(<SkyFlatsPanel />);
  expect(await screen.findByText('ZWO ASI6200MM Pro · 250 mm')).toBeTruthy();
  expect(screen.getByText(/camera aaaa1111 · field/)).toBeTruthy();
  expect(screen.queryByText('No night-sky flats yet', { exact: false })).toBeNull();
});

test('a plan is Telescopius panes for any rig: without an ASIAir it is copied, not sent', async () => {
  serve([{ ...RIG, asiair: null, name: null, ip: null }]);
  render(<SkyFlatsPanel />);
  fireEvent.click(await screen.findByText('Plan…'));
  expect(await screen.findByText(/SkyFlat H F12 1, /)).toBeTruthy();
  const asked = global.fetch.mock.calls.map(([u]) => String(u)).find((u) => u.startsWith('/api/sky_flats/fields'));
  expect(asked).toContain('rig=aaaa1111%40250');
  expect(asked).toContain('site=37.75%2C-122.42');
  expect(screen.getByText('Copy')).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'Add to ASIAir' })).toBeNull();
});
