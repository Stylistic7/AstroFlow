import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { SharingFolders } from './StoragePanel.jsx';

const A = 'Siril + GraXpert + OSS Mosaic';
const VARIANT = `${A} [3fa2c1]`;
const FOLDER = {
    path: '/Users/ana/Dropbox/Our mosaic', by: 'ana@example.org', made: 1798300000, digest: 'd1', accepted: true, choices: 0,
    refusal: [], clusters: ['a'], cart: [['mosaic', 'm1']],
    recipe: { pipeline: A, parameters: { 'nxt.iterations': 1 }, finishes: ['Hubble'] }, carted_as: VARIANT,
};
const READ = {
    path: FOLDER.path, digest: 'd1', by: 'ana@example.org', made: 1798300000, astroflow: '0.5', tools: { siril: '1.4.5' },
    pipeline: "Ana's pipeline", parameters: {}, finishes: [], differs_here: [], accepted: false,
    files: [{ kind: 'pipeline', name: "Ana's pipeline", filename: 'anas_pipeline.py', source: 'import subprocess\n',
        reaches: ['runs other programs (subprocess)'], parse_error: null, yours: 'differs' }],
};
// `recipe`: what `GET /api/sharing/recipe` says of a folder.
const serve = (sharing, recipe = { path: FOLDER.path, new: true }) => {
    global.fetch = jest.fn((url, opts) => Promise.resolve({
        ok: true,
        json: () => Promise.resolve(
            url === '/api/pipelines' ? { pipelines: [{ name: A }] }
                : url === '/api/presets' ? { variants: { [VARIANT]: { pipeline: A, parameters: { 'nxt.iterations': 1 } } } }
                    : url === '/api/registry/finishes' ? { finishes: [{ name: 'Hubble', loaded: true }, { name: 'Held back', loaded: false }] }
                        : url.startsWith('/api/sharing/recipe?') ? recipe
                            : opts ? { email: 'ana@example.org', folders: [FOLDER] } : sharing),
    }));
};
const sent = () => global.fetch.mock.calls.filter(([, o]) => o).map(([u, o]) => [u, o.method, JSON.parse(o.body)]);
const SET_BY = `set by ana@example.org on ${new Date(1798300000 * 1000).toLocaleDateString()}`;

test('a new sharing folder is made with an email address, a place, a recipe and the finishes to publish', async () => {
    serve({ email: '', folders: [] });
    render(<SharingFolders enabled />);
    const add = await screen.findByText('Add');
    expect(screen.getByText('none')).toBeTruthy();
    expect(add.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText('Your email address'), { target: { value: 'ana@example.org' } });
    fireEvent.change(screen.getByLabelText('Folder to join, or a new one to make'), { target: { value: FOLDER.path } });
    await screen.findByText(`${A} (nxt iterations 1)`);         // a variant in the cart is offered in words
    fireEvent.change(screen.getByLabelText('Recipe, for a new folder'), { target: { value: VARIANT } });
    fireEvent.click(await screen.findByLabelText('Hubble'));
    expect(screen.queryByLabelText('Held back')).toBeNull();
    fireEvent.click(add);
    expect(await screen.findByText(`${A}; nxt iterations 1; shown with Hubble; ${SET_BY}; 1 carted into it`)).toBeTruthy();
    expect(sent()).toEqual([['/api/sharing', 'POST',
        { path: FOLDER.path, email: 'ana@example.org', pipeline: VARIANT, finishes: ['Hubble'] }]]);
});

test('a folder that has a recipe is joined by reading its code and accepting it', async () => {
    serve({ email: '', folders: [] }, READ);
    render(<SharingFolders enabled />);
    fireEvent.change(await screen.findByLabelText('Your email address'), { target: { value: 'ben@example.org' } });
    fireEvent.change(screen.getByLabelText('Folder to join, or a new one to make'), { target: { value: FOLDER.path } });
    fireEvent.click(screen.getByText('Add'));
    const recipe = within(await screen.findByTestId('recipe'));
    expect(sent()).toEqual([]);                                 // nothing is joined by asking to see it
    expect(recipe.getByText(/set by ana@example.org .*, with AstroFlow 0.5, siril 1.4.5/)).toBeTruthy();
    expect(recipe.getByText("The pipeline Ana's pipeline (anas_pipeline.py)")).toBeTruthy();
    expect(recipe.getByText(/reaches beyond AstroFlow: runs other programs \(subprocess\)/)).toBeTruthy();
    expect(recipe.getByText(/Accepting replaces your own anas_pipeline.py/)).toBeTruthy();
    expect(recipe.getByTestId('code').textContent).toContain('import subprocess');
    fireEvent.click(screen.getByText('Accept and join'));
    await screen.findByTestId('sharing-folder');
    expect(sent()).toEqual([['/api/sharing', 'POST', { path: FOLDER.path, email: 'ben@example.org', accept: 'd1' }]]);
});

test('a recipe somebody else set is read and accepted before the folder is used again', async () => {
    const reason = 'ben@example.org set a new recipe for it: look at it and accept it';
    serve({ email: 'ana@example.org', folders: [{ ...FOLDER, by: 'ben@example.org', accepted: false, refusal: [reason] }] },
        { ...READ, by: 'ben@example.org' });
    render(<SharingFolders enabled />);
    expect(await screen.findByText(new RegExp(`not used while this holds: ${reason}`))).toBeTruthy();
    fireEvent.click(screen.getByText('Look at it'));
    await screen.findByTestId('recipe');
    fireEvent.click(screen.getByText('Accept'));
    await screen.findByText(new RegExp(SET_BY));
    expect(sent()).toEqual([['/api/sharing/accept', 'POST', { path: FOLDER.path, digest: 'd1' }]]);
});

test('anyone in a folder sets its next recipe, and is told what that does', async () => {
    serve({ email: 'ben@example.org', folders: [FOLDER] });
    render(<SharingFolders enabled />);
    fireEvent.click(await screen.findByText('Change recipe'));
    expect(screen.getByText(/everything in the folder that the new recipe does not make is removed from it/)).toBeTruthy();
    expect(screen.getByLabelText('Hubble').checked).toBe(true);    // the finishes it has now, to keep or drop
    expect(screen.getByText('Set recipe').disabled).toBe(true);
    await screen.findByText(`${A} (nxt iterations 1)`);
    fireEvent.change(screen.getByLabelText('The new recipe'), { target: { value: A } });
    fireEvent.click(screen.getByText('Set recipe'));
    await screen.findByText('Change recipe');
    expect(sent()).toEqual([['/api/sharing/recipe', 'POST', { path: FOLDER.path, pipeline: A, finishes: ['Hubble'] }]]);
});

test('two recipes set at the same time wait for someone to keep one', async () => {
    serve({ email: 'ana@example.org', folders: [{ ...FOLDER, recipe: null, digest: null, by: null, choices: 2, accepted: false,
        refusal: ['two manifests: one set by ana@example.org and one set by ben@example.org'] }] },
    { path: FOLDER.path, choices: [{ ...READ, files: [] }, { ...READ, files: [], digest: 'd2', by: 'ben@example.org' }] });
    render(<SharingFolders enabled />);
    expect(await screen.findByText(/2 recipes were set at the same time: choose the one to keep\./)).toBeTruthy();
    fireEvent.click(screen.getByText('Recipe'));
    const keep = await screen.findAllByText('Keep this one');
    expect(keep.length).toBe(2);
    fireEvent.click(keep[1]);
    await screen.findByText(new RegExp(SET_BY));
    expect(sent()).toEqual([['/api/sharing/recipe', 'POST', { path: FOLDER.path, keep: 'd2' }]]);
});

test('a folder this install cannot use says why, can be brought to its versions, and can be left', async () => {
    serve({ email: 'ben@example.org', folders: [{ ...FOLDER, refusal: ['AstroFlow 0.6 here, 0.5 in the folder'], clusters: ['a', 'b'] }] });
    render(<SharingFolders enabled />);
    expect(await screen.findByText(/This folder is not used while this holds: AstroFlow 0.6 here/)).toBeTruthy();
    expect(screen.getByText(/2 AstroFlow installs have worked in it/)).toBeTruthy();
    expect(screen.queryByText('Look at it')).toBeNull();         // its recipe was accepted; the versions differ
    fireEvent.click(screen.getByText('Update to this AstroFlow'));
    await waitFor(() => expect(screen.queryByText(/not used while this holds/)).toBeNull());
    fireEvent.click(screen.getByText('Leave'));
    await waitFor(() => expect(sent().length).toBe(2));
    expect(sent()).toEqual([['/api/sharing/recipe', 'POST', { path: FOLDER.path }], ['/api/sharing', 'DELETE', { path: FOLDER.path }]]);
});

test.each([
    ['Lend it anyway', { stack: 's1', lend: true }],
    ['Hold it back', { stack: 's2', lend: false }],
    ['Lend them all anyway', { path: FOLDER.path, lend: true }],
])('a folder says which carted masters the share check holds back, and "%s" is one click', async (button, body) => {
    const held = [
        { stack: 's1', name: 'Rosette', filter: 'H', reasons: ['Stacked without a flat'], lent_anyway: false },
        { stack: 's2', name: 'Rosette', filter: 'O', reasons: ['Stacked without a flat'], lent_anyway: true },
    ];
    serve({ email: 'ana@example.org', folders: [{ ...FOLDER, lend_anyway: false, held_back: held }] });
    render(<SharingFolders enabled />);
    const alert = within(await screen.findByTestId('held-back'));
    expect(alert.getByText('The share check holds back 1 master carted into this folder, so nobody else in it sees it.')).toBeTruthy();
    expect(alert.getByText('Rosette, H: Stacked without a flat')).toBeTruthy();
    expect(alert.getByText('Rosette, O: Stacked without a flat (lent anyway)')).toBeTruthy();
    fireEvent.click(alert.getByText(button));
    await waitFor(() => expect(sent()).toEqual([['/api/sharing/lend_anyway', 'POST', body]]));
});

test('a folder whose person lends everything says so and offers the share check back', async () => {
    const held = [{ stack: 's1', name: 'Rosette', filter: 'H', reasons: ['Stacked without a flat'], lent_anyway: false }];
    serve({ email: 'ana@example.org', folders: [{ ...FOLDER, lend_anyway: true, held_back: held }] });
    render(<SharingFolders enabled />);
    const alert = within(await screen.findByTestId('held-back'));
    expect(alert.getByText(/Everything carted into this folder is lent, whatever the share check says\s+\(1 master it would hold back\)\./)).toBeTruthy();
    fireEvent.click(alert.getByText('Apply the share check again'));
    await waitFor(() => expect(sent()).toEqual([['/api/sharing/lend_anyway', 'POST', { path: FOLDER.path, lend: false }]]));
});

test('the folders are read again when the app says its objects changed', async () => {
    serve({ email: 'ana@example.org', folders: [] });
    render(<SharingFolders enabled />);
    await screen.findByText('Sharing folders');
    expect(screen.queryByText(FOLDER.path)).toBeNull();
    serve({ email: 'ana@example.org', folders: [FOLDER] });
    window.dispatchEvent(new Event('astroflow:reload'));
    expect(await screen.findByText(FOLDER.path)).toBeTruthy();
});
