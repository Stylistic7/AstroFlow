import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ParameterDialog from './ParameterDialog.jsx';

const PIPELINE = 'Siril + GraXpert + OSS Mosaic';
const GROUPS = [
  { group: 'extraction', title: 'Background extraction', parameters: [
    { name: 'background_extraction', default: true, help: 'Remove each master\'s background gradient with GraXpert.', low: null, high: null, choices: null }] },
  { group: 'nxt', title: 'NoiseXTerminator', parameters: [
    { name: 'nxt.iterations', default: 2, help: 'Passes of the denoiser.', low: 1, high: 5, choices: null },
    { name: 'nxt.denoise_intensity_hf', default: 0.85, help: 'Fine-scale brightness noise removed.', low: 0, high: 1, choices: null }] },
  { group: 'tiling', title: 'Joining panels', parameters: [
    { name: 'tiling.blend', default: 'hann', help: 'The feather between panels.', low: null, high: null, choices: ['hann', 'edt'] }] },
];

let refuse;
let groups;

beforeEach(() => {
  refuse = null;
  groups = GROUPS;
  global.fetch = jest.fn((url, options = {}) => {
    if (options.method === 'POST') {
      return Promise.resolve(refuse
        ? { ok: false, json: () => Promise.resolve({ error: refuse }) }
        : { ok: true });
    }
    return Promise.resolve({ ok: true, json: () => Promise.resolve({ groups }) });
  });
});

const open = (onClose = () => {}) => render(
  <ParameterDialog open onClose={onClose} objectType="mosaic" objectId="m1" pipeline={PIPELINE} />);
const posted = () => global.fetch.mock.calls.filter(([, o]) => o && o.method === 'POST');

test('shows the parameters this pipeline offers for this object, at their defaults', async () => {
  open();
  expect(await screen.findByLabelText('nxt.iterations')).toHaveValue('2');
  expect(global.fetch.mock.calls[0][0]).toBe(`/api/parameters/mosaic/m1/${encodeURIComponent(PIPELINE)}`);
  expect(screen.getByText(PIPELINE)).toBeTruthy();
  expect(screen.getByText('NoiseXTerminator')).toBeTruthy();
  expect(screen.getByLabelText('background_extraction')).toBeChecked();
  expect(screen.queryByText('BlurXTerminator')).toBeNull();                 // not a tool this pipeline reaches
  expect(screen.getByText('As the pipeline is written')).toBeTruthy();
});

test('adding with nothing changed carts the pipeline as it is', async () => {
  const onClose = jest.fn();
  open(onClose);
  await screen.findByLabelText('nxt.iterations');
  fireEvent.click(screen.getByRole('button', { name: 'Add to cart' }));
  await waitFor(() => expect(onClose).toHaveBeenCalled());
  const [url, options] = posted()[0];
  expect(url).toBe(`/api/shopping_cart/mosaic/m1/${encodeURIComponent(PIPELINE)}`);
  expect(JSON.parse(options.body)).toEqual({ parameters: {} });
});

test('only what was changed is sent, and the panel says a second build results', async () => {
  open();
  fireEvent.change(await screen.findByLabelText('nxt.iterations'), { target: { value: '1' } });
  fireEvent.change(screen.getByLabelText('nxt.denoise_intensity_hf'), { target: { value: '0.85' } });   // typed, but the default
  fireEvent.click(screen.getByLabelText('background_extraction'));
  expect(screen.getByText('was 2')).toBeTruthy();
  expect(screen.getByText('2 changed: builds beside the unchanged one')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Add to cart' }));
  await waitFor(() => expect(posted()).toHaveLength(1));
  expect(JSON.parse(posted()[0][1].body)).toEqual({ parameters: { 'nxt.iterations': 1, background_extraction: false } });
});

test('a value that is half-typed or outside its range cannot be sent', async () => {
  open();
  const iterations = await screen.findByLabelText('nxt.iterations');
  const add = screen.getByRole('button', { name: 'Add to cart' });
  fireEvent.change(iterations, { target: { value: '' } });
  expect(add).toBeDisabled();
  fireEvent.change(iterations, { target: { value: '9' } });                  // the range is 1 to 5
  expect(add).toBeDisabled();
  fireEvent.change(iterations, { target: { value: '3' } });
  expect(add).not.toBeDisabled();
});

test('the pipeline can be added while its parameters are still being found', async () => {
  global.fetch = jest.fn((url, options = {}) => (options.method === 'POST'
    ? Promise.resolve({ ok: true }) : new Promise(() => {})));
  open();
  expect(screen.getByText('Finding this pipeline’s parameters…')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Add to cart' })).not.toBeDisabled();
});

test('a pipeline with nothing to change says so', async () => {
  groups = [];
  open();
  expect(await screen.findByText('This pipeline has no parameters to change.')).toBeTruthy();
});

test('what the server refuses is shown in its own words and the panel stays open', async () => {
  refuse = 'nxt.iterations must be between 1 and 5, not 9';
  const onClose = jest.fn();
  open(onClose);
  await screen.findByLabelText('nxt.iterations');
  fireEvent.click(screen.getByRole('button', { name: 'Add to cart' }));
  expect(await screen.findByText(refuse)).toBeTruthy();
  expect(onClose).not.toHaveBeenCalled();
});
