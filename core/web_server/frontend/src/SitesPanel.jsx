// Observing Sites: every site the library's frames state (`GET /api/sites`,
// light_pollution). A site with a sky-glow model shows it large, as the dome
// seen from below (percent brighter than the zenith by altitude and azimuth:
// the city light domes) with the frames that measured it as dots, beside how
// good the model is: how much data, how well it predicts, whether it has
// settled, and which filters it corrects for moonlight. The fit's own numbers
// sit under Details. A site without a model says why, in a compact card.
import React, { useEffect, useState } from 'react';
import { Accordion, AccordionDetails, AccordionSummary, Box, Chip, LinearProgress, Paper, Stack, Table, TableBody,
  TableCell, TableRow, Tooltip, Typography } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { PanelPage, PanelSection, PanelStatus } from './PanelPage.jsx';

const ALTS = [...Array(16)].map((_, i) => 15 + 5 * i);     // the grid's rows
const AZS = [...Array(36)].map((_, j) => 10 * j);          // and columns
const STOPS = [[0, [20, 11, 46]], [0.5, [192, 57, 43]], [1, [255, 224, 102]]];

function ramp(value, vmax) {
  const t = Math.max(0, Math.min(1, value / vmax));
  const k = STOPS.findIndex(([at]) => at >= t);
  const [t0, c0] = STOPS[Math.max(0, k - 1)];
  const [t1, c1] = STOPS[Math.max(0, k)];
  const f = t1 === t0 ? 0 : (t - t0) / (t1 - t0);
  return `rgb(${c0.map((v, i) => Math.round(v + f * (c1[i] - v))).join(',')})`;
}

// Looking up: north at the top, east on the LEFT. Altitude a sits at radius R·(90−a)/75.
function point(c, R, alt, az) {
  const r = R * (90 - Math.min(90, alt)) / 75;
  const a = (az * Math.PI) / 180;
  return [c - r * Math.sin(a), c - r * Math.cos(a)];
}

function wedge(c, R, alt, az) {
  const [x0, y0] = point(c, R, alt - 2.5, az - 5);
  const [x1, y1] = point(c, R, alt - 2.5, az + 5);
  const [x2, y2] = point(c, R, alt + 2.5, az + 5);
  const [x3, y3] = point(c, R, alt + 2.5, az - 5);
  const ro = R * (90 - (alt - 2.5)) / 75;
  const ri = R * (90 - Math.min(90, alt + 2.5)) / 75;
  return `M${x0},${y0} A${ro},${ro} 0 0 0 ${x1},${y1} L${x2},${y2} A${ri},${ri} 0 0 1 ${x3},${y3} Z`;
}

function DomeMap({ grid, sigma, samples, size = 520 }) {
  const theme = useTheme();
  const c = size / 2;
  const R = c - 18;
  const values = grid.flat().filter((v) => v > 0).sort((a, b) => a - b);
  const vmax = Math.max(10, values[Math.floor(values.length * 0.95)] || 0);
  const ink = theme.palette.text.secondary;
  // The fit's own spread (bootstrap) in a direction; unsure when it is more than half the value there.
  const spread = (i, j) => (sigma && grid[i][j] !== null && sigma[i][j] !== null ? sigma[i][j] : null);
  const unsure = (i, j) => spread(i, j) !== null && spread(i, j) > Math.max(2.5, Math.abs(grid[i][j]) / 2);
  return (
    <Box>
      <svg viewBox={`0 0 ${size} ${size}`} style={{ display: 'block', width: '100%', maxWidth: size, height: 'auto' }}
           role="img" aria-label="Sky glow seen from below">
        <defs>
          <pattern id="unsure" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="4" stroke={theme.palette.background.paper} strokeWidth="1.2" />
          </pattern>
        </defs>
        {ALTS.map((alt, i) => AZS.map((az, j) => {
          const v = grid[i][j];                       // null: outside the model's coverage — no frames were shot there
          const s = spread(i, j);
          const title = v === null ? 'no frames here' : `${v >= 0 ? '+' : ''}${v.toFixed(0)}% vs the zenith${s === null ? '' : ` ± ${s.toFixed(0)}`}`;
          return (
            <Tooltip key={`${i}-${j}`} title={`alt ${alt}° az ${az}°: ${title}`}>
              <path d={wedge(c, R, alt, az)} fill={v === null ? theme.palette.action.disabledBackground : ramp(v, vmax)} stroke="none" />
            </Tooltip>
          );
        }))}
        {ALTS.map((alt, i) => AZS.map((az, j) => unsure(i, j) && (
          <path key={`u${i}-${j}`} d={wedge(c, R, alt, az)} fill="url(#unsure)" stroke="none" pointerEvents="none" />
        )))}
        {[30, 60].map((alt) => (
          <circle key={alt} cx={c} cy={c} r={R * (90 - alt) / 75} fill="none" stroke={ink} strokeOpacity={0.5} strokeDasharray="3 3" />
        ))}
        <circle cx={c} cy={c} r={R} fill="none" stroke={ink} />
        {(samples || []).map(([alt, az, moonless], k) => {
          const [x, y] = point(c, R, alt, az);
          return <circle key={k} cx={x} cy={y} r={1.6} fill={moonless ? '#9be7ff' : 'none'} stroke="#9be7ff" strokeWidth={0.8} opacity={0.7} />;
        })}
        {[['N', 0], ['E', 90], ['S', 180], ['W', 270]].map(([label, az]) => {
          const [x, y] = point(c, R + 11, 15, az);
          return <text key={label} x={x} y={y + 4} fontSize={15} fontWeight={600} textAnchor="middle" fill={theme.palette.text.primary}>{label}</text>;
        })}
        {[30, 60].map((alt) => <text key={alt} x={c + 3} y={c - R * (90 - alt) / 75 - 2} fontSize={11} fill={ink}>{alt}°</text>)}
      </svg>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mt: 0.5 }}>
        <Box sx={{ width: 120, height: 10, borderRadius: 1, background: `linear-gradient(90deg, ${ramp(0, 1)}, ${ramp(0.5, 1)}, ${ramp(1, 1)})` }} />
        <Typography variant="caption" color="text.secondary">0 → {vmax.toFixed(0)}% brighter than the zenith</Typography>
      </Box>
      <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 0.5, lineHeight: 1.5 }}>
        Seen from below, as you look up: north at the top, east on the left. Grey: no frames there.
        Hatched: unsure, the fit's spread is over half the value. Dots: frames (hollow: Moon up).
      </Typography>
    </Box>
  );
}

// A latitude and longitude as people write them.
export const place = (lat, lon) =>
  `${Math.abs(lat).toFixed(2)}° ${lat >= 0 ? 'N' : 'S'}, ${Math.abs(lon).toFixed(2)}° ${lon >= 0 ? 'E' : 'W'}`;

const day = (iso) => (iso ? new Date(iso).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }) : '—');
const count = (n) => Number(n).toLocaleString();

// The share of the sky above 15° the frames reached, by solid angle.
export function coverage(grid) {
  let seen = 0;
  let all = 0;
  grid.forEach((row, i) => row.forEach((v) => {
    const w = Math.cos((ALTS[i] * Math.PI) / 180);
    all += w;
    if (v !== null) seen += w;
  }));
  return all ? seen / all : 0;
}

// How well the shape predicts the glow's changes, in words; `floor` is the least a model is allowed.
export function accuracyWord(explained, floor) {
  if (explained >= 0.8) return ['Excellent', 'success'];
  if (explained >= 0.6) return ['Good', 'success'];
  if (explained >= floor) return ['Fair', 'warning'];
  return ['Too weak', 'error'];
}

const FILTER_ORDER = ['L', 'R', 'G', 'B', 'H', 'O', 'S'];
const byFilterOrder = ([a], [b]) => (FILTER_ORDER.indexOf(a) + 99 * (FILTER_ORDER.indexOf(a) < 0)) - (FILTER_ORDER.indexOf(b) + 99 * (FILTER_ORDER.indexOf(b) < 0));

function Verdict({ label, tone }) {
  return <Chip size="small" label={label} color={tone} variant="outlined" sx={{ fontWeight: 600, height: 22 }} />;
}

// One question about the model: its title, its answer in a line, and the evidence under it.
function Quality({ title, verdict, headline, children }) {
  return (
    <Box data-testid="quality" sx={{ py: 1.75, borderTop: 1, borderColor: 'divider', '&:first-of-type': { borderTop: 0, pt: 0 } }}>
      <Stack direction="row" alignItems="center" spacing={1} sx={{ mb: 0.5 }}>
        <Typography variant="overline" color="text.secondary" sx={{ lineHeight: 1.6, letterSpacing: 0.8 }}>{title}</Typography>
        {verdict}
      </Stack>
      <Typography variant="h6" sx={{ fontWeight: 600, lineHeight: 1.3, fontVariantNumeric: 'tabular-nums' }}>{headline}</Typography>
      <Box sx={{ mt: 0.5, color: 'text.secondary', typography: 'body2', lineHeight: 1.55 }}>{children}</Box>
    </Box>
  );
}

// How well the shape predicts each filter's changes, as one bar per filter.
function FilterBars({ byFilter }) {
  const rows = Object.entries(byFilter || {}).filter(([f]) => f !== 'none').sort(byFilterOrder);
  if (!rows.length) return null;
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: 'auto 1fr auto', alignItems: 'center', columnGap: 1.25, rowGap: 0.5, mt: 1.25, maxWidth: 360 }}>
      {rows.map(([f, v]) => (
        <React.Fragment key={f}>
          <Typography variant="body2" sx={{ fontWeight: 600, color: 'text.primary', minWidth: 18 }}>{f}</Typography>
          <LinearProgress variant="determinate" value={Math.max(0, Math.min(1, v)) * 100}
                          color={v >= 0.6 ? 'success' : v >= 0.4 ? 'warning' : 'error'} sx={{ height: 6, borderRadius: 3 }} />
          <Typography variant="body2" sx={{ fontVariantNumeric: 'tabular-nums', textAlign: 'right', minWidth: 36 }}>
            {v > 0 ? `${(100 * v).toFixed(0)}%` : 'none'}
          </Typography>
        </React.Fragment>
      ))}
    </Box>
  );
}

function ModelQuality({ site }) {
  const m = site.model;
  const g = site.gate;
  const floor = site.min_explained ?? 0.4;
  const [word, tone] = accuracyWord(m.explained, floor);
  const amps = Object.entries(m.amplitudes || {}).filter(([f]) => f !== 'none').sort(byFilterOrder);
  const moonFixed = amps.filter(([, a]) => a.moon > 0).map(([f]) => f);
  const moonNot = amps.filter(([, a]) => a.moon === 0).map(([f]) => f);
  const settled = g && g.previous !== null && g.kept;
  return (
    <Box>
      <Quality title="Data" headline={`${count(site.frames)} frames over ${count(site.runs)} runs`}>
        The model is fitted on the {count(m.runs)} runs shot with the Moon down ({count(m.frames)} frames),
        which reach {(100 * coverage(site.grid)).toFixed(0)}% of the sky above 15°. Newest: {day(site.newest_run)}.
      </Quality>
      <Quality title="Accuracy" verdict={<Verdict label={word} tone={tone} />}
               headline={`Predicts ${(100 * m.explained).toFixed(0)}% of the glow's changes`}>
        As a frame's direction changes during a night, the sky glow's gradient across it changes too; this is how
        much of that change the model foresees. A site needs {(100 * floor).toFixed(0)}% for a model at all.
        <FilterBars byFilter={site.explained_by_filter} />
      </Quality>
      <Quality title="Stability" verdict={g && <Verdict label={settled ? 'Settled' : 'Still learning'} tone={settled ? 'success' : 'info'} />}
               headline={!g ? '—' : g.previous === null ? 'First model' : settled ? 'New data no longer moves it' : 'The last refit changed it'}>
        {g && g.previous !== null
          ? <>The last refit moved the shape by {g.change.toFixed(2)} %/°, against its own uncertainty
              of {g.noise.toFixed(2)} %/°{settled ? ', so the model was kept.' : ', so it was replaced.'}</>
          : g && <>Its own uncertainty is {g.noise.toFixed(2)} %/°; the next refits will say whether it holds.</>}
      </Quality>
      <Quality title="Moonlight"
               verdict={<Verdict label={moonNot.length ? `${moonFixed.length} of ${amps.length} filters` : 'All filters'}
                                 tone={moonFixed.length ? (moonNot.length ? 'warning' : 'success') : 'error'} />}
               headline={moonFixed.length ? `Corrected in ${moonFixed.join(', ')}` : 'Not corrected yet'}>
        {moonNot.length > 0 && <>{moonNot.join(', ')}: too few nights with the Moon up to learn how it scatters. </>}
        With the Moon up it predicts {(100 * m.explained_moonlit).toFixed(0)}% of the glow's changes.
      </Quality>
    </Box>
  );
}

function Details({ site }) {
  const m = site.model;
  const rows = [
    ['Model', m.hash],
    ['Frames', `${count(site.frames)} in ${count(site.runs)} runs · ${count(site.usable_frames)} in astronomical night · ${count(site.moonlit_frames)} with the Moon up`],
  ];
  const g = site.gate;
  if (g && g.previous !== null) {
    rows.push(['Last refit', `${g.kept ? 'kept' : 'replaced'} ${g.previous.slice(0, 8)} · change ${g.change.toFixed(2)} vs spread ${g.noise.toFixed(2)} %/° · largest ${g.local.toFixed(1)} %/° at ${g.local_significance.toFixed(0)}σ${g.amplitudes_changed ? ' · amplitudes changed' : ''}`]);
  }
  for (const [filt, a] of Object.entries(m.amplitudes || {}).filter(([f]) => f !== 'none').sort(byFilterOrder)) {
    rows.push([`${filt} amplitudes`, `city ${a.city.toFixed(3)} · moonlight ${a.moon.toFixed(3)} counts/s${a.moon === 0 ? '' : ` · ${a.nights} nights with their own`}`]);
  }
  return (
    <Accordion disableGutters elevation={0} sx={{ bgcolor: 'transparent', '&:before': { display: 'none' }, borderTop: 1, borderColor: 'divider' }}>
      <AccordionSummary sx={{ px: 0, minHeight: 40, '& .MuiAccordionSummary-content': { my: 0.5 } }}>
        <Typography variant="body2" color="text.secondary">Details ›</Typography>
      </AccordionSummary>
      <AccordionDetails sx={{ px: 0 }}>
        <Table size="small">
          <TableBody>
            {rows.map(([k, v]) => (
              <TableRow key={k}>
                <TableCell sx={{ whiteSpace: 'nowrap', color: 'text.secondary', pl: 0 }}>{k}</TableCell>
                <TableCell sx={{ fontVariantNumeric: 'tabular-nums' }}>{v}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </AccordionDetails>
    </Accordion>
  );
}

function ModelledSite({ site }) {
  return (
    <Paper variant="outlined" data-testid="site" sx={{ p: { xs: 2, md: 2.5 } }}>
      <Stack direction="row" alignItems="baseline" spacing={1.5} sx={{ mb: 2, flexWrap: 'wrap' }}>
        <Typography variant="h5" sx={{ fontWeight: 600 }}>{place(site.lat, site.lon)}</Typography>
        <Typography variant="body2" color="text.secondary">sky-glow model {site.model.hash.slice(0, 8)}</Typography>
      </Stack>
      <Box sx={{ display: 'grid', gap: { xs: 2, md: 4 }, alignItems: 'start',
                 gridTemplateColumns: { xs: '1fr', md: 'minmax(320px, 520px) minmax(300px, 1fr)' } }}>
        <DomeMap grid={site.grid} sigma={site.sigma} samples={site.samples} />
        <Box>
          <ModelQuality site={site} />
          <Details site={site} />
        </Box>
      </Box>
    </Paper>
  );
}

// Why a site has no model, in a line, with how far it has come when the bar is a count of runs.
function UnmodelledSite({ site }) {
  const runs = /has (\d+)$/.exec(site.reason || '');
  const have = runs ? Number(runs[1]) : null;
  const need = site.min_runs ?? 20;
  return (
    <Paper variant="outlined" data-testid="site" sx={{ p: 1.75, display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Typography variant="subtitle1" sx={{ fontWeight: 600 }}>{place(site.lat, site.lon)}</Typography>
      <Typography variant="body2" color="text.secondary" sx={{ fontVariantNumeric: 'tabular-nums' }}>
        {count(site.frames)} frames · {count(site.runs)} runs · newest {day(site.newest_run)}
      </Typography>
      {have !== null ? (
        <Box>
          <Stack direction="row" justifyContent="space-between">
            <Typography variant="body2">Moonless dark runs</Typography>
            <Typography variant="body2" sx={{ fontVariantNumeric: 'tabular-nums' }}>{have} of {need}</Typography>
          </Stack>
          <LinearProgress variant="determinate" value={Math.min(100, (100 * have) / need)} sx={{ height: 6, borderRadius: 3, mt: 0.5 }} />
        </Box>
      ) : (
        <Typography variant="body2">No model: {site.reason || 'not enough data'}.</Typography>
      )}
    </Paper>
  );
}

export default function SitesPanel() {
  const [sites, setSites] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const r = await fetch('/api/sites');
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        const data = await r.json();
        if (alive) { setSites(data); setError(null); }
      } catch (e) {
        if (alive) setError(String(e));
      }
    };
    load();
    const t = setInterval(load, 60000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  if (error) return <PanelStatus title="Observing Sites" error={`Observing sites unavailable: ${error}`} />;
  if (sites === null) return <PanelStatus title="Observing Sites">Loading sites…</PanelStatus>;
  const modelled = sites.filter((s) => s.model && s.grid);
  const others = sites.filter((s) => !(s.model && s.grid));

  return (
    <PanelPage title="Observing Sites" intro={<>
        Every place the library's frames say they were shot from, and the sky glow its own subframes reveal
        there: the city light domes, and how moonlight scatters into each filter. The "Siril + Site Model + OSS
        Mosaic" pipeline subtracts each subframe's predicted glow before stacking. Frames that do not state a
        position belong to no site and are never corrected.
      </>}>
      {sites.length === 0 && (
        <Typography color="text.secondary">No sites yet — the fold runs once the library's runs are measured.</Typography>
      )}
      {modelled.map((site) => <ModelledSite key={site.key} site={site} />)}
      {others.length > 0 && (
        <PanelSection title="Not enough data for a model" meta={`${others.length} site${others.length > 1 ? 's' : ''}`}>
          <Box sx={{ display: 'grid', gap: 1.5, gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))' }}>
            {others.map((site) => <UnmodelledSite key={site.key} site={site} />)}
          </Box>
        </PanelSection>
      )}
    </PanelPage>
  );
}
