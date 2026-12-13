// Night-Sky Flats: the "eternal" cleaned night-sky flats each rig has, one card
// per filter (`GET /api/sky_flats`): the newest flat drawn large, as itself or
// as the fine structure the vignetting and ramp leave (the etalon), with what
// was measured of it; and a plan dialog. A plan is five
// "SkyFlat <filter> <field> <n>" panes around a blank field chosen for the
// night (`GET /api/sky_flats/fields`, core/stacks/sky_flat_plans.py); the
// dialog shows the picked field's panes as Telescopius pane lines to copy,
// for any rig at any observing site the library knows; when the rig's ASIAir
// is online it can also write the plan into it (`POST /api/sky_flats/plan`).
// Frames shot under those names become a night-sky flat without anyone
// promoting them.
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Alert, Box, Button, Chip, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle, Paper,
  Radio, Snackbar, Stack, Table, TableBody, TableCell, TableHead, TableRow, TextField, ToggleButton,
  ToggleButtonGroup, Tooltip, Typography, MenuItem,
} from '@mui/material';
import ContentCopyIcon from '@mui/icons-material/ContentCopy';
import { CopyToClipboard } from 'react-copy-to-clipboard';
import { PanelPage, PanelSection, PanelStatus, rigName } from './PanelPage.jsx';
import { paneLine, paneText } from './telescopius.js';

const FILTER_NAMES = { H: 'Hα', S: 'SII', O: 'OIII', L: 'L', R: 'R', G: 'G', B: 'B' };
const day = (s) => (s ? new Date(s).toISOString().slice(0, 10) : '—');
const localTime = (iso) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const todayLocal = () => {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
};

// A ramp at or above this (peak-to-peak across the frame) is worth a look.
const RAMP_NOTICE_PCT = 1.0;
const NARROWBAND = new Set(['H', 'S', 'O']);
// The structure view's colour stops, as the thumbnail route draws them
// (web_server/backend/sky_flats.py `_DIVERGING`), for its legend.
const DIVERGING_CSS = 'linear-gradient(90deg, rgb(56,152,230), rgb(40,88,150), rgb(28,28,30), rgb(170,80,40), rgb(245,150,60))';
const signed = (v, digits = 2) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)}%`;
const ageDays = (s) => Math.max(0, Math.round((Date.now() - new Date(s).getTime()) / 86400000));

// One measured property of a flat: a label, its value, an explanation on hover.
function Metric({ label, value, help, tone }) {
  return (
    <Tooltip title={help} placement="top">
      <Box sx={{ minWidth: 0 }}>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', textTransform: 'uppercase', letterSpacing: 0.4, fontSize: 10.5 }}>
          {label}
        </Typography>
        <Typography variant="body2" sx={{ fontVariantNumeric: 'tabular-nums', fontWeight: 500 }} color={tone || 'text.primary'}>
          {value}
        </Typography>
      </Box>
    </Tooltip>
  );
}

function Legend({ view, flat }) {
  const [lo, hi] = flat.flat_range_pct || [null, null];
  const span = flat.structure_range_pct;
  const labels = view === 'structure'
    ? (span != null ? [signed(-span), '0', signed(span)] : [])
    : (lo != null ? [signed(lo), 'level', signed(hi)] : []);
  if (!labels.length) return null;
  return (
    <Box sx={{ mt: 0.75 }} data-testid="legend">
      <Box sx={{ height: 6, borderRadius: 3, background: view === 'structure' ? DIVERGING_CSS : 'linear-gradient(90deg, #000, #fff)',
        border: 1, borderColor: 'divider' }} />
      <Stack direction="row" justifyContent="space-between" sx={{ mt: 0.25 }}>
        {labels.map((l) => <Typography key={l} variant="caption" color="text.secondary" sx={{ fontVariantNumeric: 'tabular-nums', fontSize: 10.5 }}>{l}</Typography>)}
      </Stack>
    </Box>
  );
}

/** A rig as the Dust Correction page names it: its camera at its focal length. */
const rigTitle = (rig) => `${rig.camera || rigName(rig.name)} · ${Math.round(rig.focal_mm)} mm`;

function FlatCard({ rig, row, onPlan }) {
  const [view, setView] = useState('flat');
  const flats = row.sky_flats;
  const f = flats[0];
  const name = FILTER_NAMES[row.filter] || row.filter;
  const structureName = NARROWBAND.has(row.filter) ? 'Etalon' : 'Fine structure';
  const plan = (
    <Button size="small" variant="outlined" onClick={() => onPlan(row)}>Plan…</Button>
  );
  if (!f) {
    return (
      <Paper variant="outlined" data-testid="flat-card" sx={{ p: 1.5, borderStyle: 'dashed', display: 'flex', flexDirection: 'column', gap: 1, justifyContent: 'space-between', minHeight: 120 }}>
        <Typography variant="h6" sx={{ fontWeight: 600, lineHeight: 1.2 }}>{name}</Typography>
        <Typography variant="body2" color="text.secondary">No night-sky flat yet.</Typography>
        <Box>{plan}</Box>
      </Paper>
    );
  }
  const src = (w) => `/api/sky_flats/${f.id}/thumbnail.png?w=${w}&view=${view}`;
  const ramp = f.ramp_pct;
  const rampNotable = ramp != null && ramp >= RAMP_NOTICE_PCT;
  const age = ageDays(f.newest_date);
  return (
    <Paper variant="outlined" data-testid="flat-card" sx={{ p: 1.5, display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Stack direction="row" alignItems="baseline" spacing={1} sx={{ flexWrap: 'wrap' }}>
        <Typography variant="h6" sx={{ fontWeight: 600, lineHeight: 1.2 }}>{name}</Typography>
        <Typography variant="body2" color="text.secondary" sx={{ fontVariantNumeric: 'tabular-nums' }}>
          {day(f.newest_date)} · {age === 0 ? 'today' : `${age} day${age === 1 ? '' : 's'} ago`}
        </Typography>
        <Box sx={{ flex: 1 }} />
        {!f.built && <Chip size="small" label="building" />}
        {f.built && f.good === true && <Chip size="small" color="success" label="good" />}
        {f.built && f.good === false && <Tooltip title={f.reason || 'This flat was built without a usable pattern'}><Chip size="small" color="warning" label="check" /></Tooltip>}
      </Stack>
      {f.built && (
        <>
          <Box sx={{ position: 'relative' }}>
            <Box component="a" href={src(1200)} target="_blank" rel="noreferrer" sx={{ display: 'block', lineHeight: 0 }}>
              <Box component="img" src={src(720)} alt={`${name} night-sky flat, ${view === 'structure' ? structureName.toLowerCase() : 'as built'}`} loading="lazy"
                sx={{ width: '100%', aspectRatio: `${rig.sensor[0]} / ${rig.sensor[1]}`, objectFit: 'cover', borderRadius: 1, border: 1, borderColor: 'divider', display: 'block', bgcolor: 'action.hover' }} />
            </Box>
            <ToggleButtonGroup size="small" exclusive value={view} onChange={(_, v) => v && setView(v)}
              sx={{ position: 'absolute', top: 8, left: 8, bgcolor: 'background.paper', opacity: 0.92,
                '& .MuiToggleButton-root': { py: 0.25, px: 1, fontSize: 11, textTransform: 'none' } }}>
              <ToggleButton value="flat">Flat</ToggleButton>
              <ToggleButton value="structure">{structureName}</ToggleButton>
            </ToggleButtonGroup>
          </Box>
          <Legend view={view} flat={f} />
          <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(96px, 1fr))', gap: 1.25, mt: 0.5 }}>
            {f.vignetting_pct != null && (
              <Metric label="Vignetting" value={f.vignetting_pct >= 0 ? `${f.vignetting_pct.toFixed(1)}%` : `corners ${signed(-f.vignetting_pct, 1)}`}
                help="How much darker the corners are than the centre, from the radial part of a fit to the flat. Negative means the corners are brighter." />
            )}
            {f.structure_p2p_pct != null && (
              <Metric label={structureName} value={`${f.structure_p2p_pct.toFixed(2)}% p–p`}
                help={`What the vignetting and the ramp leave: ${NARROWBAND.has(row.filter) ? "mostly the sensor's etalon cells, which this flat exists to capture" : 'fine sensor structure and residual dust'}. The spread between its 1st and 99th percentiles; rms ${f.structure_rms_pct.toFixed(3)}%.`} />
            )}
            {ramp != null && (
              <Metric label="Ramp" tone={rampNotable ? 'warning.main' : undefined}
                value={<Box component="span" sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.5 }}>
                  {ramp.toFixed(ramp < 1 ? 2 : 1)}%
                  <Box component="span" sx={{ display: 'inline-block', transform: `rotate(${f.ramp_angle_deg}deg)`, lineHeight: 1 }}>→</Box>
                </Box>}
                help={`A linear gradient of ${ramp.toFixed(2)}% across the frame, rising toward the arrow (as the flat is shown). It might be light pollution baked into the flat, or a real optical term (an off-centre axis, a tilted sensor); it is shown, never removed.`} />
            )}
            <Metric label="Dust" value={f.motes_cleaned ? `${f.motes_cleaned} mote${f.motes_cleaned === 1 ? '' : 's'} cleaned` : 'clean'}
              help="Dust motes found in the flat and divided out, so the flat stays valid as the dust changes; each epoch's dust is corrected separately (Dust Correction)." />
            <Metric label="Frames" value={f.frames ?? '—'} help="Blank-sky frames combined into this flat, across five dithered pointings." />
          </Box>
        </>
      )}
      <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mt: 'auto', pt: 0.5 }}>
        {flats.length > 1
          ? <Tooltip title={flats.slice(1).map((o) => day(o.newest_date)).join(', ')}><Typography variant="caption" color="text.secondary">+{flats.length - 1} older</Typography></Tooltip>
          : <span />}
        {plan}
      </Stack>
    </Paper>
  );
}

function PlanDialog({ open, onClose, rig, sites, row: initial }) {
  const [row, setRow] = useState(initial);
  const [site, setSite] = useState(sites[0]?.key ?? '');
  const [date, setDate] = useState(todayLocal());
  const [ranking, setRanking] = useState(null);
  const [fieldId, setFieldId] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!open) return;
    setRanking(null); setResult(null); setError(null);
    const q = new URLSearchParams({ rig: rig.key, site, filter: row.filter, exposure_s: row.exposure_s,
      frames_per_pane: row.frames_per_pane, date });
    fetch(`/api/sky_flats/fields?${q}`)
      .then((r) => (r.ok ? r.json() : r.text().then((t) => Promise.reject(t))))
      .then((d) => { setRanking(d); setFieldId(d.fields[0]?.id ?? null); })
      .catch((e) => setError(String(e)));
  }, [open, rig.key, site, row.filter, row.exposure_s, row.frames_per_pane, date]);

  // The plan as Telescopius pane lines for the field picked, filled as soon
  // as the ranking lands and again whenever the field or the night changes.
  // A sky flat has no framing to keep, so the position angle is 0.
  const field = ranking?.fields.find((f) => f.id === fieldId);
  const text = useMemo(() => field && paneText(field.panes.map((p) =>
    paneLine(p.name, p.ra_deg, p.dec_deg, 0, 60 * rig.fov_deg[0], 60 * rig.fov_deg[1]))), [field, rig.fov_deg]);

  const send = async () => {
    setBusy(true); setError(null);
    try {
      const r = await fetch('/api/sky_flats/plan', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rig: rig.key, site, filter: row.filter, exposure_s: row.exposure_s,
          frames_per_pane: row.frames_per_pane, field_id: fieldId, date }),
      });
      const d = await r.json().catch(async () => ({ description: await r.text() }));
      if (!r.ok) throw new Error(d.description || `${r.status}`);
      setResult(d);
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onClose={onClose} maxWidth="md" fullWidth>
      <DialogTitle>
        Night-sky flat plan · {rigTitle(rig)} · {FILTER_NAMES[row.filter] || row.filter}
      </DialogTitle>
      <DialogContent>
        <Stack direction="row" spacing={2} alignItems="center" sx={{ mb: 2, mt: 1 }}>
          {sites.length > 1 && (
            <TextField select size="small" label="Site" value={site} onChange={(e) => setSite(e.target.value)} sx={{ minWidth: 150 }}>
              {sites.map((s) => <MenuItem key={s.key} value={s.key}>{s.lat}°, {s.lon}°</MenuItem>)}
            </TextField>
          )}
          <TextField size="small" type="date" label="Night of" value={date}
            onChange={(e) => setDate(e.target.value)} InputLabelProps={{ shrink: true }} />
          <TextField size="small" type="number" label="Exposure (s)" value={row.exposure_s} sx={{ width: 110 }}
            inputProps={{ min: 1, step: 10 }} onChange={(e) => setRow({ ...row, exposure_s: Number(e.target.value) })} />
          <TextField size="small" type="number" label="Frames / pane" value={row.frames_per_pane} sx={{ width: 110 }}
            inputProps={{ min: 1, step: 1 }} onChange={(e) => setRow({ ...row, frames_per_pane: Number(e.target.value) })} />
          <Typography variant="body2" color="text.secondary">
            5 panes{ranking ? ` ≈ ${Math.round(ranking.plan_minutes)} min` : ''}
          </Typography>
        </Stack>
        {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}
        {!ranking && !error && <CircularProgress size={20} />}
        {ranking && ranking.fields.length === 0 && (
          <Alert severity="warning">No blank field is usable that night: none clears the moon and 40° altitude in darkness.</Alert>
        )}
        {ranking && ranking.fields.length > 0 && (
          <Table size="small">
            <TableHead>
              <TableRow>
                <TableCell padding="checkbox" />
                <TableCell>Field</TableCell>
                <TableCell>Usable (local time)</TableCell>
                <TableCell align="right">Max alt</TableCell>
                <TableCell align="right">Stars &lt; G11</TableCell>
                <TableCell>Notes</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {ranking.fields.map((f) => (
                <TableRow key={f.id} hover selected={f.id === fieldId} onClick={() => setFieldId(f.id)} sx={{ cursor: 'pointer' }}>
                  <TableCell padding="checkbox"><Radio size="small" checked={f.id === fieldId} /></TableCell>
                  <TableCell sx={{ fontFamily: 'monospace' }}>{f.id}</TableCell>
                  <TableCell sx={{ fontVariantNumeric: 'tabular-nums' }}>
                    {localTime(f.window_start_utc)}–{localTime(f.window_end_utc)} ({f.window_h.toFixed(1)} h)
                  </TableCell>
                  <TableCell align="right">{f.max_alt_deg}°</TableCell>
                  <TableCell align="right">{f.stars_brighter_than_g11}</TableCell>
                  <TableCell>
                    <Stack direction="row" spacing={0.5}>
                      {!f.fits && <Tooltip title="A field cleared for narrower rigs: something bright may sit near this rig's frame corners"><Chip size="small" color="warning" label="edges" /></Tooltip>}
                      {!f.long_enough && <Tooltip title="The usable window is shorter than the plan"><Chip size="small" color="warning" label="short" /></Tooltip>}
                    </Stack>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
        {text && (
          <Box sx={{ mt: 2 }}>
            <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 0.5 }}>
              <Typography variant="subtitle2">Telescopius panes · {field.id} · night of {date}</Typography>
              <CopyToClipboard text={text} onCopy={() => setCopied(true)}>
                <Button size="small" startIcon={<ContentCopyIcon />}>Copy</Button>
              </CopyToClipboard>
            </Stack>
            <Box component="pre" sx={{ m: 0, p: 1.5, borderRadius: 1, bgcolor: 'background.default',
              fontFamily: 'monospace', fontSize: 12, lineHeight: 1.5, whiteSpace: 'pre', overflowX: 'auto' }}>
              {text}
            </Box>
          </Box>
        )}
        {result && (
          <Alert severity="success" sx={{ mt: 2 }}>
            Added “{result.plan_name}” to {rig.name} as a new, disabled plan beside the one that is armed.
            Enable it on the tablet when you want it to run. The frames will become a night-sky flat by themselves.
          </Alert>
        )}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>{result || !rig.ip ? 'Done' : 'Cancel'}</Button>
        {rig.ip && (
          <Button variant="contained" disabled={!fieldId || busy || !!result || !(row.exposure_s > 0) || !(row.frames_per_pane > 0)} onClick={send}>
            Add to ASIAir
          </Button>
        )}
      </DialogActions>
      <Snackbar open={copied} autoHideDuration={3000} onClose={() => setCopied(false)} message="Copied" />
    </Dialog>
  );
}

export default function SkyFlatsPanel() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [dialog, setDialog] = useState(null);

  const load = useCallback(async () => {
    try {
      const r = await fetch('/api/sky_flats');
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
      setData(await r.json()); setError(null);
    } catch (e) {
      setError(String(e));
    }
  }, []);
  useEffect(() => { load(); const t = setInterval(load, 60000); return () => clearInterval(t); }, [load]);

  if (error) return <PanelStatus title="Night-Sky Flats" error={`Night-sky flats unavailable: ${error}`} />;
  if (data === null) return <PanelStatus title="Night-Sky Flats">Loading night-sky flats…</PanelStatus>;

  return (
    <PanelPage title="Night-Sky Flats" intro={<>
        A night-sky flat is a median of blank sky, shot at five slightly different pointings so the stars cancel
        and only the optics remain: vignetting, any ramp, and in narrowband the sensor's etalon cells, lit by the
        same emission lines as the science frames. It is cleaned of dust motes, so it stays valid while the dust
        changes — dust is corrected separately, per epoch (Dust Correction). Each rig needs one per filter.
      </>}>
      {data.rigs.length === 0 && <Typography color="text.secondary">No night-sky flats yet.</Typography>}
        {data.rigs.map((rig) => (
          <PanelSection key={rig.key} title={rigTitle(rig)}
            meta={[rig.camera_id && `camera ${rig.camera_id}`, `field ${rig.fov_deg[0]}° × ${rig.fov_deg[1]}°`,
              rig.ip && `ASIAir ${rigName(rig.name)}`].filter(Boolean).join(' · ')}>
            <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: 'repeat(auto-fill, minmax(min(100%, 340px), 1fr))' }}>
              {rig.filters.map((r) => (
                <FlatCard key={r.filter} rig={rig} row={r} onPlan={(row) => setDialog({ rig, row })} />
              ))}
            </Box>
          </PanelSection>
        ))}
      {dialog && <PlanDialog open onClose={() => { setDialog(null); load(); }} rig={dialog.rig} sites={data.sites} row={dialog.row} />}
    </PanelPage>
  );
}
