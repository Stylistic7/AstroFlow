import { fireEvent, render, screen } from '@testing-library/react';
import { OutputSharing } from './StoragePanel.jsx';

const reply = (body) => Promise.resolve({ ok: true, json: () => Promise.resolve(body) });
const NOT_SHARED = { email: '', shared: false, owner: null, refusal: [], clusters: [] };

test('an unshared folder offers to share it under an email address', async () => {
    global.fetch = jest.fn((url, opts) => reply(opts
        ? { email: 'ana@example.org', shared: true, owner: 'ana@example.org', refusal: [], clusters: ['a'] }
        : NOT_SHARED));
    render(<OutputSharing enabled />);
    const button = await screen.findByText('Share this output folder');
    expect(screen.getByText('not shared')).toBeTruthy();
    expect(button.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText('Your email address'), { target: { value: 'ana@example.org' } });
    fireEvent.click(button);
    expect(await screen.findByText('shared, owned by ana@example.org')).toBeTruthy();
    expect(JSON.parse(global.fetch.mock.calls[1][1].body)).toEqual({ email: 'ana@example.org' });
    expect(screen.getByText('Update the folder to this AstroFlow')).toBeTruthy();
});

test('someone else\'s folder says why nothing is built, and offers to join', async () => {
    global.fetch = jest.fn(() => reply({
        email: '', shared: true, owner: 'ana@example.org',
        refusal: ['this output folder is shared: give your email address to join it'], clusters: ['a', 'b'],
    }));
    render(<OutputSharing enabled />);
    expect(await screen.findByText('Join with this address')).toBeTruthy();
    expect(screen.getByText(/Nothing is built while this holds: this output folder is shared/)).toBeTruthy();
    expect(screen.getByText('2 AstroFlow installs have worked in this folder.')).toBeTruthy();
});
