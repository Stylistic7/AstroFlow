import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import AstroFlowContext from './AstroFlowContext.jsx';
import ShoppingCartMenu from './ShoppingCartMenu.jsx';

const A = 'Siril + GraXpert + OSS Mosaic';
const B = 'PixInsight Master';
const VARIANT = `${A} [3fa2c1]`;
const VARIANTS = { [VARIANT]: { pipeline: A, parameters: { 'nxt.iterations': 1, background_extraction: false } } };

beforeEach(() => {
  global.fetch = jest.fn((url) => Promise.resolve({
    ok: true,
    json: () => Promise.resolve(
      url === '/api/pipelines' ? { pipelines: [{ name: A }, { name: B }] }
        : url === '/api/presets' ? { variants: VARIANTS }
          : { groups: [] }),
  }));
});

const openMenu = async (cart) => {
  render(
    <AstroFlowContext.Provider value={{ shoppingCart: cart }}>
      <ShoppingCartMenu objectType="mosaic" objectId="m1" />
    </AstroFlowContext.Provider>);
  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith('/api/presets'));
  fireEvent.click(screen.getByRole('button'));
  const menu = await screen.findByRole('menu');
  await within(menu).findByText(B);                       // the pipelines have arrived
  await waitFor(() => expect(global.fetch.mock.results.length).toBeGreaterThan(1));
  return menu;
};
const deleted = () => global.fetch.mock.calls.filter(([, o]) => o && o.method === 'DELETE').map(([u]) => u);

test('lists the pipelines, never a variant by its name', async () => {
  const menu = await openMenu([]);
  expect(within(menu).getAllByRole('menuitem').map((i) => i.textContent)).toEqual([A, B]);
});

test('choosing a pipeline opens its parameters for this object', async () => {
  const menu = await openMenu([]);
  fireEvent.click(within(menu).getByText(A));
  expect(await screen.findByRole('button', { name: 'Add to cart' })).toBeTruthy();
  expect(global.fetch.mock.calls.some(([u]) => u === `/api/parameters/mosaic/m1/${encodeURIComponent(A)}`)).toBe(true);
});

test('an entry with changed parameters sits under its pipeline with the changes in words', async () => {
  const menu = await openMenu([['mosaic', 'm1', A], ['mosaic', 'm1', VARIANT], ['mosaic', 'other', B]]);
  const variant = within(menu).getByTestId('variant');
  expect(variant.textContent).toBe(`${A}nxt iterations 1, background extraction off`);
  expect(within(menu).queryByText(VARIANT)).toBeNull();
  expect(within(menu).getByText('with other parameters…')).toBeTruthy();     // the same pipeline can be carted again
  const boxes = within(menu).getAllByRole('checkbox').map((c) => c.checked);
  expect(boxes).toEqual([true, true, false]);                               // A, its variant; B is another object's
});

test('clicking a carted entry removes that entry, variant or not', async () => {
  const menu = await openMenu([['mosaic', 'm1', A], ['mosaic', 'm1', VARIANT]]);
  fireEvent.click(within(menu).getByTestId('variant'));
  await waitFor(() => expect(deleted()).toEqual([`/api/shopping_cart/mosaic/m1/${encodeURIComponent(VARIANT)}`]));
});

test('a sharing folder is a row of its own: carting into it asks no parameters', async () => {
  const folder = {
    path: '/Users/ana/Dropbox/Our mosaic', owner: 'ana@example.org', refusal: [], clusters: [], cart: [],
    recipe: { pipeline: A, parameters: { 'nxt.iterations': 1 } }, carted_as: VARIANT,
  };
  const unusable = { ...folder, path: '/elsewhere/Old', refusal: ['AstroFlow 0.6 here, 0.5 in the folder'] };
  const pipelinesAnd = global.fetch;
  global.fetch = jest.fn((url, opts) => (url.startsWith('/api/sharing')
    ? Promise.resolve({ ok: true, json: () => Promise.resolve({ folders: [opts ? { ...folder, cart: [['mosaic', 'm1']] } : folder, unusable] }) })
    : pipelinesAnd(url, opts)));
  const menu = await openMenu([]);
  const row = await within(menu).findByTestId('folder');
  expect(row.textContent).toBe(`Our mosaic${A}, nxt iterations 1`);
  expect(within(menu).queryByText('Old')).toBeNull();
  fireEvent.click(row);
  await waitFor(() => expect(within(within(menu).getByTestId('folder')).getByRole('checkbox').checked).toBe(true));
  const [, sentOpts] = global.fetch.mock.calls.find(([u, o]) => u === '/api/sharing/cart' && o);
  expect(sentOpts.method).toBe('POST');
  expect(JSON.parse(sentOpts.body)).toEqual({ path: folder.path, type: 'mosaic', id: 'm1' });
  expect(screen.queryByRole('button', { name: 'Add to cart' })).toBeNull();
});
