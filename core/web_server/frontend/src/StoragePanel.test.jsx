import { fireEvent, render, screen } from '@testing-library/react';
import { SharingFolders } from './StoragePanel.jsx';

const A = 'Siril + GraXpert + OSS Mosaic';
const VARIANT = `${A} [3fa2c1]`;
const FOLDER = {
    path: '/Users/ana/Dropbox/Our mosaic', owner: 'ana@example.org', refusal: [], clusters: ['a'], cart: [['mosaic', 'm1']],
    recipe: { pipeline: A, parameters: { 'nxt.iterations': 1 } }, carted_as: VARIANT,
};
const serve = (sharing) => {
    global.fetch = jest.fn((url, opts) => Promise.resolve({
        ok: true,
        json: () => Promise.resolve(
            url === '/api/pipelines' ? { pipelines: [{ name: A }] }
                : url === '/api/presets' ? { variants: { [VARIANT]: { pipeline: A, parameters: { 'nxt.iterations': 1 } } } }
                    : opts ? { email: 'ana@example.org', folders: [FOLDER] } : sharing),
    }));
};
const sent = () => global.fetch.mock.calls.filter(([, o]) => o).map(([u, o]) => [u, o.method, JSON.parse(o.body)]);

test('a new sharing folder is made with an email address, a place and a recipe', async () => {
    serve({ email: '', folders: [] });
    render(<SharingFolders enabled />);
    const add = await screen.findByText('Add');
    expect(screen.getByText('none')).toBeTruthy();
    expect(add.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText('Your email address'), { target: { value: 'ana@example.org' } });
    fireEvent.change(screen.getByLabelText('Folder to join, or a new one to make'), { target: { value: FOLDER.path } });
    await screen.findByText(`${A} (nxt iterations 1)`);         // a variant in the cart is offered in words
    fireEvent.change(screen.getByLabelText('Recipe, for a new folder'), { target: { value: VARIANT } });
    fireEvent.click(add);
    expect(await screen.findByText(`${A}, nxt iterations 1; owned by ana@example.org; 1 carted into it`)).toBeTruthy();
    expect(sent()).toEqual([['/api/sharing', 'POST', { path: FOLDER.path, email: 'ana@example.org', pipeline: VARIANT }]]);
});

test('a folder this install cannot use says why, and any folder can be left', async () => {
    serve({ email: 'ben@example.org', folders: [{ ...FOLDER, refusal: ['AstroFlow 0.6 here, 0.5 in the folder'], clusters: ['a', 'b'] }] });
    render(<SharingFolders enabled />);
    expect(await screen.findByText(/This folder is not used while this holds: AstroFlow 0.6 here/)).toBeTruthy();
    expect(screen.getByText(/2 AstroFlow installs have worked in it/)).toBeTruthy();
    expect(screen.queryByText('Update to this AstroFlow')).toBeNull();     // only its owner brings a folder up to date
    fireEvent.click(screen.getByText('Leave'));
    await screen.findByText('Add');
    expect(sent()).toEqual([['/api/sharing', 'DELETE', { path: FOLDER.path }]]);
});
