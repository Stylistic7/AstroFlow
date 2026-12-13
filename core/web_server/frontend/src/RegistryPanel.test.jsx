import { fireEvent, render, screen, within } from '@testing-library/react';
import RegistryPanel from './RegistryPanel.jsx';

const ROWS = [
    { name: 'Emission Hues', author: 'AstroFlow', version: '0.1 (abc1234)', description: 'Each line its own colour.',
      origin: 'built-in', location: '/x/core/finishes/stock.py:150', role: null, reads: ['Linear SHO'] },
    { name: 'Glow', author: null, version: '0.3', description: null,
      origin: 'installed', location: '/home/u/AstroFlow/finishes/glow.py:2', role: null, reads: ['Linear RGB Starless'] },
    { name: 'H', author: 'AstroFlow', version: '0.1', description: 'The H channel alone.',
      origin: 'built-in', location: '/x/core/finishes/stock.py:200', role: 'H', reads: ['Master'] },
];

const SOURCE = [
    '"""Finishes."""', '@finish("Glow")', 'def glow(rgb, *, gain=1.5):', '    # brighter', '    return rgb * gain',
    '', 'X = 1', '',
].join('\n');

const reply = (body) => Promise.resolve({ ok: true, json: () => Promise.resolve(body) });

beforeEach(() => {
    global.fetch = jest.fn((url) => reply(url.includes('/source')
        ? { source: SOURCE, reaches: [], builtin: false, hash: 'h' }
        : { finishes: ROWS }));
});

test('lists every finish as a card, palettes apart from single channels', async () => {
    render(<RegistryPanel kind="finishes" />);
    expect(await screen.findByText('Emission Hues')).toBeTruthy();
    expect(global.fetch.mock.calls[0][0]).toBe('/api/registry/finishes');
    expect(screen.getByText('3 present: 2 built-in, 1 installed.', { exact: false })).toBeTruthy();
    expect(screen.getAllByTestId('registry-card')).toHaveLength(3);
    expect(screen.getByText('Palettes')).toBeTruthy();
    expect(screen.getByText('Single channels')).toBeTruthy();
    const glow = screen.getAllByTestId('registry-card')[1];
    expect(within(glow).getByText('installed')).toBeTruthy();
    expect(within(glow).getByText('glow.py:2')).toBeTruthy();       // the file's name; the path on hover
    expect(within(glow).getAllByText('—')).toHaveLength(2);          // its missing author and description
});

test('a card opens its file highlighted, with its definition marked', async () => {
    render(<RegistryPanel kind="finishes" />);
    fireEvent.click((await screen.findAllByTestId('registry-card'))[1]);
    const code = await screen.findByTestId('code');
    expect(within(code).getByText('def').className).toBe('py-keyword');
    expect(within(code).getByText('glow').className).toBe('py-definition');
    expect(within(code).getByText('@finish').className).toBe('py-decorator');
    expect(within(code).getByText('# brighter').className).toBe('py-comment');
    // glow.py:2 names line 2; the definition runs from there to the end of its body (line 5).
    const marked = [...code.querySelectorAll('[data-focus]')].map((l) => l.firstChild.textContent);
    expect(marked).toEqual(['2', '3', '4', '5']);
});

test('a pipeline card shows what it builds', async () => {
    global.fetch = jest.fn(() => reply({ pipelines: [
        { name: 'Siril', origin: 'built-in', location: '/x/p.py:1', processes: ['Stack', 'Target'], listed: true },
        { name: 'Subframe', origin: 'built-in', location: '/x/s.py:1', processes: ['Stack'], listed: false },
    ] }));
    render(<RegistryPanel kind="pipelines" />);
    expect(await screen.findByText('Internal')).toBeTruthy();
    const strip = screen.getAllByTestId('builds')[0];
    expect([...strip.querySelectorAll('[data-built]')].map((e) => e.textContent)).toEqual(['Stack', 'Target']);
});

test('closing the code view leaves the page standing', async () => {
    render(<RegistryPanel kind="finishes" />);
    fireEvent.click((await screen.findAllByTestId('registry-card'))[1]);
    await screen.findByTestId('code');
    // The dialog fades out after its row is cleared; the code it still shows must not read that row.
    fireEvent.click(screen.getByText('Close'));
    expect(await screen.findByText('Emission Hues')).toBeTruthy();
});
