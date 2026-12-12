// Dust Correction: every known camera at every known focal length, and for each the
// dust-mote epochs the lights themselves show (`GET /api/dust/epochs`,
// stacks/dust_runs.py). One timeline per rig on a single time axis shared by its
// filter rows, so an epoch's width is its span in days and a boundary — a night
// the dust changed — sits at its date in every row. Under each row, a strip of
// the epochs' mote maps in date order, each as close under its epoch as its
// neighbours allow and tied to it by a connector; counts and a full-size map are
// in the tooltip, and pinned under the timeline on a click.
import React, { useEffect, useState } from 'react';
import { Box, Chip, Paper, Tooltip, Typography } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { PanelPage, PanelSection, PanelStatus } from './PanelPage.jsx';

const FILTER_ORDER = ['L', 'R', 'G', 'B', 'H', 'S', 'O'];
const filterRank = (f) => { const i = FILTER_ORDER.indexOf(f); return i < 0 ? 99 : i; };
const day = (iso) => (iso ? iso.slice(0, 10) : '—');
const pct = (v) => `${(100 * v).toFixed(v >= 0.1 ? 0 : 1)}%`;
const DAY_MS = 86400000;
const MONTH = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

// The drawing's coordinates: a 1000-unit-wide viewBox scaled to the section's width.
export const W = 1000, LEFT = 44, RIGHT = 8, AXIS_H = 20, ROW_H = 30, BAR_H = 20;
// A one-night epoch still has to be seen and hovered: never thinner than this.
export const MIN_BAR_W = 5;
// The mote-map strip under a row: thumbnails THUMB_W wide with THUMB_GAP between,
// shrunk to MIN_THUMB_W when a row has more epochs than fit, wrapped onto further
// lines past that; CONNECT_H of room above the first line for the connectors.
export const THUMB_W = 64, MIN_THUMB_W = 36, THUMB_GAP = 4, CONNECT_H = 14, LINE_GAP = 6;

// Where each thumbnail goes: `anchors` (the epochs' x, in date order) become
// left edges no two of which overlap, each as close to centred under its anchor
// as the others allow, all inside [lo, hi]. One line per `perLine` anchors.
// Returns `[{line, x}]` aligned with `anchors`.
export function layoutThumbs(anchors, w, lo, hi, gap = THUMB_GAP) {
  const perLine = Math.max(1, Math.floor((hi - lo + gap) / (w + gap)));
  const out = [];
  for (let start = 0, line = 0; start < anchors.length; start += perLine, line += 1) {
    // Clusters of neighbours that would overlap, each laid out edge to edge and
    // centred on the mean of its anchors, merged until none overlap.
    const step = w + gap;
    const place = (c) => {
      const width = c.n * step - gap;
      c.left = Math.min(Math.max(c.sum / c.n - width / 2, lo), hi - width);
      return c;
    };
    let clusters = anchors.slice(start, start + perLine).map((a) => place({ n: 1, sum: a }));
    for (let merged = true; merged;) {
      merged = false;
      const next = [];
      for (const c of clusters) {
        const prev = next[next.length - 1];
        if (prev && prev.left + prev.n * step > c.left) {
          next[next.length - 1] = place({ n: prev.n + c.n, sum: prev.sum + c.sum });
          merged = true;
        } else next.push(c);
      }
      clusters = next;
    }
    clusters.forEach((c) => { for (let k = 0; k < c.n; k += 1) out.push({ line, x: c.left + k * step }); });
  }
  return out;
}

// The thumbnail width for a row of `n` maps: THUMB_W when they fit on one line,
// narrower down to MIN_THUMB_W, then wrapping.
export const thumbWidth = (n, span) => Math.max(MIN_THUMB_W, Math.min(THUMB_W, Math.floor((span + THUMB_GAP) / Math.max(1, n)) - THUMB_GAP));

function SensorMotes({ rig, motes, width = 168 }) {
  const theme = useTheme();
  const height = Math.round(width * rig.height / rig.width);
  const sx = width / rig.width;
  return (
    <svg width={width} height={height} style={{ display: 'block', borderRadius: 3,
      background: theme.palette.mode === 'dark' ? '#2a2a2a' : '#e9e9e9',
      border: `1px solid ${theme.palette.divider}` }}>
      {motes.map((m, i) => (
        <Tooltip key={i} title={`(${Math.round(m.x)}, ${Math.round(m.y)}) · ${pct(m.depth)} deep · ${Math.round(m.extent)} px`}>
          <circle cx={m.x * sx} cy={m.y * sx} r={Math.max(2.5, m.extent * sx)}
            fill={theme.palette.mode === 'dark' ? '#000' : '#333'} fillOpacity={Math.min(1, 0.25 + 4 * m.depth)} />
        </Tooltip>
      ))}
    </svg>
  );
}

function StateChip({ model }) {
  return model.final
    ? <Chip size="small" color="success" label="final" />
    : <Chip size="small" color="warning" label={model.error == null ? 'provisional' : `provisional ±${pct(model.error)}`} />;
}

function EpochDetails({ rig, filter, epoch }) {
  const { model } = epoch;
  const days = Math.max(1, Math.round((Date.parse(epoch.to) - Date.parse(epoch.from)) / DAY_MS) + 1);
  return (
    <>
      <SensorMotes rig={rig} motes={model.motes} />
      <Typography variant="caption" sx={{ display: 'block', mt: 0.5, fontVariantNumeric: 'tabular-nums' }}>
        {filter} · {day(epoch.from)} → {day(epoch.to)} · {days} day{days === 1 ? '' : 's'}
      </Typography>
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
        {epoch.runs} run{epoch.runs === 1 ? '' : 's'} · {epoch.pointings} pointing{epoch.pointings === 1 ? '' : 's'} ·{' '}
        {model.motes.length === 0 ? 'no motes' : `${model.motes.length} mote${model.motes.length === 1 ? '' : 's'}: ${model.motes.map((m) => pct(m.depth)).join(', ')}`}
      </Typography>
      <Box sx={{ mt: 0.5 }}><StateChip model={model} /></Box>
    </>
  );
}

// The axis ticks for a span: years when it covers several, months inside a few
// years, days inside a season. `[time, label]` pairs, the first of each unit.
export function axisTicks(start, end) {
  const spanDays = (end - start) / DAY_MS;
  const first = new Date(start), ticks = [];
  if (spanDays > 3 * 365) {
    for (let y = first.getUTCFullYear(); ; y += 1) {
      const t = Date.UTC(y, 0, 1);
      if (t > end) break;
      if (t >= start) ticks.push([t, String(y)]);
    }
  } else if (spanDays > 90) {
    const step = spanDays > 540 ? 3 : spanDays > 270 ? 2 : 1;
    for (let y = first.getUTCFullYear(), m = first.getUTCMonth(); ; m += 1) {
      const t = Date.UTC(y, m, 1);
      if (t > end) break;
      if (t >= start && ((y * 12 + m) % step === 0)) ticks.push([t, `${MONTH[new Date(t).getUTCMonth()]} ${String(new Date(t).getUTCFullYear()).slice(2)}`]);
    }
  } else {
    const step = spanDays > 21 ? 7 : 1;
    for (let t = Date.UTC(first.getUTCFullYear(), first.getUTCMonth(), first.getUTCDate()); t <= end; t += step * DAY_MS) {
      if (t >= start) { const d = new Date(t); ticks.push([t, `${MONTH[d.getUTCMonth()]} ${d.getUTCDate()}`]); }
    }
  }
  return ticks;
}

// One rig: its filter rows on one time axis from the first run of any row to the
// last, padded a little, so a day is the same width in every row.
function RigTimeline({ rig, rows, pinned, onPin }) {
  const theme = useTheme();
  const epochs = rows.flatMap((r) => r.epochs);
  const t0 = Math.min(...epochs.map((e) => Date.parse(e.from)));
  const t1 = Math.max(...epochs.map((e) => Date.parse(e.to)));
  const span = Math.max(t1 - t0, DAY_MS);
  const start = t0 - 0.015 * span, end = t1 + 0.015 * span;
  const x = (t) => LEFT + ((W - LEFT - RIGHT) * (t - start)) / (end - start);
  const aspect = rig.height / rig.width;
  // Per row: its bars' geometry, then its strip of mote maps (epochs with motes
  // only: a map without motes is an empty rectangle), and the row's height.
  let top = AXIS_H;
  const layout = rows.map((rep) => {
    const bars = rep.epochs.map((e) => {
      const x0 = x(Date.parse(e.from));
      const w = Math.max(MIN_BAR_W, x(Date.parse(e.to)) - x0);
      return { x0, w, anchor: x0 + w / 2 };
    });
    const withMotes = rep.epochs.map((e, i) => i).filter((i) => rep.epochs[i].model.motes.length > 0);
    const tw = thumbWidth(withMotes.length, W - LEFT - RIGHT);
    const th = tw * aspect;
    const placed = layoutThumbs(withMotes.map((i) => bars[i].anchor), tw, LEFT, W - RIGHT);
    const lines = placed.length ? placed[placed.length - 1].line + 1 : 0;
    const row = { rep, top, bars, tw, th,
      thumbs: withMotes.map((i, k) => ({ index: i, ...placed[k] })),
      height: ROW_H + (lines ? CONNECT_H + lines * (th + LINE_GAP) : 0) };
    top += row.height;
    return row;
  });
  const H = top + 4;
  const muted = theme.palette.text.secondary, grid = theme.palette.divider;
  const label = { fontFamily: 'ui-monospace, monospace', fontSize: 10, fill: muted };
  const fillOf = (model) => (model.final ? theme.palette.success.main : theme.palette.warning.main);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
      role="img" aria-label={`${rig.camera} at ${rig.focal_length} mm: dust epochs by filter over time`}>
      {axisTicks(start, end).map(([t, text]) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={AXIS_H - 4} y2={H} stroke={grid} />
          <text x={x(t) + 3} y={AXIS_H - 7} style={label}>{text}</text>
        </g>
      ))}
      {layout.map(({ rep, top, bars, tw, th, thumbs }, ri) => {
        const y = top + (ROW_H - BAR_H) / 2;
        const stripTop = top + ROW_H + CONNECT_H;
        const pin = (i) => pinned && pinned.system === rep.system && pinned.index === i;
        const toggle = (i) => () => onPin(pin(i) ? null : { system: rep.system, index: i });
        return (
          <g key={rep.system} data-testid="filter-row" data-filter={rep.filter}>
            {ri > 0 && <line x1={0} x2={W} y1={top} y2={top} stroke={grid} strokeDasharray="2 3" />}
            <text x={4} y={top + ROW_H / 2 + 4} style={{ ...label, fontSize: 12, fontWeight: 600, fill: theme.palette.text.primary }}>{rep.filter || '—'}</text>
            {thumbs.map(({ index, line, x: tx }) => {
              const ty = stripTop + line * (th + LINE_GAP);
              const e = rep.epochs[index];
              const s = tw / rig.width;
              return (
                <g key={`t${index}`}>
                  <line data-testid="connector" x1={bars[index].anchor} y1={y + BAR_H} x2={tx + tw / 2} y2={ty}
                    stroke={muted} strokeWidth={0.8} opacity={0.7} />
                  <Tooltip title={<EpochDetails rig={rig} filter={rep.filter} epoch={e} />} placement="top" arrow>
                    <g data-testid="mote-map" data-epoch={index} transform={`translate(${tx},${ty})`} style={{ cursor: 'pointer' }} onClick={toggle(index)}>
                      <rect width={tw} height={th} rx={2} fill={theme.palette.mode === 'dark' ? '#2a2a2a' : '#e9e9e9'}
                        stroke={pin(index) ? theme.palette.text.primary : grid} strokeWidth={pin(index) ? 1.5 : 1} />
                      {e.model.motes.map((m, k) => (
                        <circle key={k} cx={m.x * s} cy={m.y * s} r={Math.max(2.4, m.extent * s)}
                          fill={theme.palette.mode === 'dark' ? '#000' : '#222'} fillOpacity={Math.min(1, 0.5 + 10 * m.depth)} />
                      ))}
                    </g>
                  </Tooltip>
                </g>
              );
            })}
            {rep.epochs.map((e, i) => {
              const { x0, w } = bars[i];
              const isPinned = pin(i);
              return (
                <Tooltip key={e.model.epoch || i} title={<EpochDetails rig={rig} filter={rep.filter} epoch={e} />} placement="top" arrow>
                  <g data-testid="epoch" data-from={day(e.from)} data-to={day(e.to)} style={{ cursor: 'pointer' }}
                    onClick={toggle(i)}>
                    <rect x={x0} y={y} width={w} height={BAR_H} rx={3} fill={fillOf(e.model)} opacity={isPinned ? 1 : 0.8}
                      stroke={isPinned ? theme.palette.text.primary : 'none'} strokeWidth={1.5} />
                    {w > 26 && e.model.motes.length > 0 && (
                      <text x={x0 + w / 2} y={y + BAR_H / 2 + 4} textAnchor="middle" style={{ fontSize: 11, fontWeight: 600, fill: '#fff' }}>
                        {e.model.motes.length}
                      </text>
                    )}
                  </g>
                </Tooltip>
              );
            })}
            {rep.epochs.slice(1).map((e, k) => (
              <Tooltip key={`b${e.model.epoch || e.from}`} title={`dust changed ${day(e.from)}`}>
                <line data-testid="boundary" data-date={day(e.from)} x1={bars[k + 1].x0} x2={bars[k + 1].x0}
                  y1={top + 1} y2={top + ROW_H - 1} stroke={theme.palette.error.main} strokeWidth={2} />
              </Tooltip>
            ))}
          </g>
        );
      })}
    </svg>
  );
}

export default function DustCorrectionPanel() {
  const [reports, setReports] = useState(null);
  const [error, setError] = useState(null);
  const [pinned, setPinned] = useState(null);
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const r = await fetch('/api/dust/epochs');
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        const data = await r.json();
        if (alive) { setReports(data); setError(null); }
      } catch (e) {
        if (alive) setError(String(e));
      }
    };
    load();
    const t = setInterval(load, 60000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  if (error) return <PanelStatus title="Dust Correction" error={`Dust correction unavailable: ${error}`} />;
  if (reports === null) return <PanelStatus title="Dust Correction">Loading dust epochs…</PanelStatus>;

  const rigs = new Map();
  for (const rep of reports) {
    const key = `${rep.rig.camera_id}@${rep.rig.focal_length}`;
    if (!rigs.has(key)) rigs.set(key, { rig: rep.rig, rows: [] });
    rigs.get(key).rows.push(rep);
  }
  const ordered = [...rigs.values()].sort((a, b) => (b.rows.reduce((n, r) => n + r.runs, 0) - a.rows.reduce((n, r) => n + r.runs, 0)));

  return (
    <PanelPage title="Dust Correction" intro={<>
        Every camera at every focal length, with the dust-mote epochs its own lights show, per filter, on one
        time axis per rig: an epoch is as wide as the days it spans, green once final (its motes agree between
        halves of its pointings to within half a percent of sky, never to change again), amber while provisional,
        the number on it its mote count (none when it has no motes). A red line is a night the dust decidedly changed.
        Under each row are the motes on the sensor of every epoch that has any, in date order, each tied to its
        epoch by a line. Hover a bar or a map for the details; click to keep them below the timeline.
      </>}>
      {ordered.length === 0 && (
        <Typography color="text.secondary">No dust epochs yet — the fold runs once a rig's runs are measured.</Typography>
      )}
        {ordered.map(({ rig, rows }) => {
          const sorted = rows.sort((a, b) => filterRank(a.filter) - filterRank(b.filter));
          const pin = pinned && sorted.find((r) => r.system === pinned.system);
          const epoch = pin && pin.epochs[pinned.index];
          return (
            <PanelSection key={`${rig.camera_id}@${rig.focal_length}`} title={`${rig.camera} · ${rig.focal_length} mm`}
              meta={`camera ${rig.camera_id} · ${rig.width} × ${rig.height} px · ${rows.reduce((n, r) => n + r.runs, 0)} runs`}>
              <RigTimeline rig={rig} rows={sorted} pinned={pinned} onPin={setPinned} />
              {epoch && (
                <Paper variant="outlined" data-testid="pinned-epoch" sx={{ p: 1, mt: 1.5, display: 'inline-block' }}>
                  <EpochDetails rig={rig} filter={pin.filter} epoch={epoch} />
                </Paper>
              )}
            </PanelSection>
          );
        })}
    </PanelPage>
  );
}
