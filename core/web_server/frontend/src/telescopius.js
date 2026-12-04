// The Telescopius mosaic planner's pane list: the CSV its "import panes"
// reads and its ASIAir export writes. One line per pane, J2000 sexagesimal,
// the frame in arcminutes. Shared by the mosaic / stack dialog and the
// night-sky flat plan, so the two never drift apart.
import { ra_to_hms, dec_to_dms } from './units.js';

export const HEADER = 'Pane, RA, DEC, Position Angle (East), Pane width (arcmins), Pane height (arcmins), Overlap, Row, Column';

export function paneLine(name, raDeg, decDeg, positionAngleDeg, widthArcmin, heightArcmin) {
  return `${name}, ${ra_to_hms(raDeg)}, ${dec_to_dms(decDeg)}, ${positionAngleDeg.toFixed(1)}, ${widthArcmin.toFixed(2)}, ${heightArcmin.toFixed(2)}, 20%, 1, 1`;
}

export const paneText = (lines) => [HEADER, ...lines].join('\n');
