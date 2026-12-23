// ParameterDialog: add an object to the cart under a pipeline, with that
// pipeline's parameters in front of you.
//
// The parameters are those of the tools this pipeline reaches for THIS
// object (`/api/parameters/...`, found by tracing it): a pipeline that never
// denoises shows no denoiser. Everything starts at its default; changing
// nothing carts the pipeline exactly as it always ran. Changing something
// carts a variant, which builds beside the unchanged one so the two can be
// compared; the cart shows it as the pipeline with the changes beneath.
import { useEffect, useState } from 'react';
import {
  Alert, Box, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress,
  MenuItem, Stack, TextField, Tooltip, Typography,
} from '@mui/material';

const shortName = (name) => name.split('.').pop().replace(/_/g, ' ');

// What was typed, as the parameter's own kind of value; undefined while it is
// not one yet (empty, half-typed, or outside the range).
function typed(text, p) {
  if (typeof p.default === 'boolean' || typeof p.default === 'string') return text;
  if (text === '' || Number.isNaN(Number(text))) return undefined;
  const value = Number(text);
  if ((p.low !== null && value < p.low) || (p.high !== null && value > p.high)) return undefined;
  return value;
}

const rangeText = (p) => (p.low !== null && p.high !== null ? ` (${p.low} to ${p.high})` : '');

export default function ParameterDialog({ open, onClose, objectType, objectId, pipeline }) {
  const [groups, setGroups] = useState(null);
  const [values, setValues] = useState({});
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!open) return undefined;
    let cancelled = false;
    setGroups(null);
    setValues({});
    setError(null);
    fetch(`/api/parameters/${objectType}/${objectId}/${encodeURIComponent(pipeline)}`)
      .then((r) => r.json().then((body) => ({ ok: r.ok, body })))
      .then(({ ok, body }) => {
        if (cancelled) return;
        if (ok) setGroups(body.groups); else { setGroups([]); setError(body.error); }
      })
      .catch((e) => { if (!cancelled) { setGroups([]); setError(String(e)); } });
    return () => { cancelled = true; };
  }, [open, objectType, objectId, pipeline]);

  const all = (groups || []).flatMap((g) => g.parameters);
  const byName = Object.fromEntries(all.map((p) => [p.name, p]));
  const entries = Object.entries(values).map(([name, text]) => [name, typed(text, byName[name])]);
  const unfinished = entries.some(([, value]) => value === undefined);
  const changed = Object.fromEntries(entries.filter(([name, value]) => value !== undefined && value !== byName[name].default));
  const count = Object.keys(changed).length;

  const add = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await fetch(`/api/shopping_cart/${objectType}/${objectId}/${encodeURIComponent(pipeline)}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ parameters: changed }),
      });
      if (!r.ok) { setError((await r.json()).error); return; }
      onClose();
    } finally {
      setBusy(false);
    }
  };

  const field = (p) => {
    const value = p.name in values ? values[p.name] : p.default;
    const set = (v) => setValues((old) => ({ ...old, [p.name]: v }));
    if (typeof p.default === 'boolean') {
      return <Checkbox size="small" checked={value} onChange={(e) => set(e.target.checked)}
        inputProps={{ 'aria-label': p.name }} />;
    }
    if (p.choices) {
      return (
        <TextField select size="small" variant="standard" value={value} onChange={(e) => set(e.target.value)}
          inputProps={{ 'aria-label': p.name }} sx={{ width: 90 }}>
          {p.choices.map((c) => <MenuItem key={c} value={c}>{c}</MenuItem>)}
        </TextField>
      );
    }
    return <TextField size="small" variant="standard" value={value} onChange={(e) => set(e.target.value)}
      error={typed(value, p) === undefined}
      inputProps={{ 'aria-label': p.name, style: { width: 90, textAlign: 'right' } }} />;
  };

  return (
    <Dialog open={open} onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle sx={{ pb: 0.5 }}>{pipeline}</DialogTitle>
      <DialogContent>
        {error && <Alert severity="error" sx={{ mb: 1 }}>{error}</Alert>}
        {groups === null && (
          <Box sx={{ my: 2 }}>
            <Typography variant="body2" color="text.secondary">Finding this pipeline’s parameters…</Typography>
            <LinearProgress sx={{ mt: 1 }} />
          </Box>
        )}
        {groups !== null && groups.length === 0 && !error && (
          <Typography variant="body2" color="text.secondary">This pipeline has no parameters to change.</Typography>
        )}
        {(groups || []).map((g) => (
          <Box key={g.group} sx={{ mt: 1.5 }}>
            <Typography variant="caption" color="text.secondary">{g.title}</Typography>
            {g.parameters.map((p) => (
              <Stack key={p.name} direction="row" alignItems="center" justifyContent="space-between">
                <Tooltip title={`${p.help}${rangeText(p)}`} placement="left">
                  <Typography variant="body2" sx={{ fontWeight: p.name in changed ? 600 : 400 }}>
                    {shortName(p.name)}
                  </Typography>
                </Tooltip>
                <Stack direction="row" alignItems="center" spacing={1}>
                  {p.name in changed && (
                    <Typography variant="caption" color="text.secondary">was {String(p.default)}</Typography>
                  )}
                  {field(p)}
                </Stack>
              </Stack>
            ))}
          </Box>
        ))}
      </DialogContent>
      <DialogActions>
        <Typography variant="caption" color="text.secondary" sx={{ flex: 1, pl: 2 }}>
          {count === 0 ? 'As the pipeline is written' : `${count} changed: builds beside the unchanged one`}
        </Typography>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="contained" disabled={busy || unfinished} onClick={add}>Add to cart</Button>
      </DialogActions>
    </Dialog>
  );
}
