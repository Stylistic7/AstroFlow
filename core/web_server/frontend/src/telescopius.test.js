import { HEADER, paneLine, paneText } from './telescopius.js';

test('a pane line is one Telescopius CSV row: J2000 sexagesimal, the frame in arcminutes', () => {
  expect(paneLine('SkyFlat H F12 1', 180.0, -30.5, 0, 240, 160))
    .toBe('SkyFlat H F12 1, 12hr 00\' 00", -30º 30\' 00", 0.0, 240.00, 160.00, 20%, 1, 1');
  expect(paneText(['a', 'b']).split('\n')).toEqual([HEADER, 'a', 'b']);
});
