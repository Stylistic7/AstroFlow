/**
 * Where `/sky` lands: the first published sky, else the first carted one,
 * else nowhere (the page explains the cart button on the Starmap).
 */
import { firstSky, skyPath } from './AllSkyPage.jsx';

const pipeline = (name, filters) => ({ name, filters: filters.map(([filter, carted, published]) => ({ filter, carted, published })) });

test('a published sky wins over a carted one, whatever the pipeline order', () => {
    const pipelines = [
        pipeline('Siril + GraXpert + OSS Mosaic', [['H', true, false], ['O', true, false]]),
        pipeline('Siril + OSS Mosaic (no per-panel GraXpert)', [['H', true, false], ['O', true, true]]),
    ];
    expect(firstSky(pipelines)).toEqual({ pipeline: 'Siril + OSS Mosaic (no per-panel GraXpert)', filter: 'O' });
});

test('with nothing published the first carted filter is the landing, and nothing carted lands nowhere', () => {
    expect(firstSky([pipeline('P', [['H', false, false], ['S', true, false]])])).toEqual({ pipeline: 'P', filter: 'S' });
    expect(firstSky([pipeline('P', [['H', false, false]])])).toBeNull();
    expect(firstSky([])).toBeNull();
});

test('the sky URL carries the pipeline and the filter', () => {
    expect(skyPath('Siril + OSS Mosaic (no per-panel GraXpert)', 'H'))
        .toBe('/sky/Siril%20%2B%20OSS%20Mosaic%20(no%20per-panel%20GraXpert)/H');
});
