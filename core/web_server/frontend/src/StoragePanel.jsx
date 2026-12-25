// Folders: where AstroFlow reads raw frames (one or more raw data folders),
// where it writes what it makes (an output folder, a private folder and a
// scratch folder), and the sharing folders it keeps in step with other
// people's (AstroFlow never learns how they sync). `GET/PUT
// /api/storage`; "Choose…" opens the Mac's own folder picker on the machine
// running AstroFlow (`POST /api/storage/choose_folder`). Below the settings,
// every machine in the cluster reports the folders as it sees them at those
// paths (`GET /api/folders/cluster`), and a worker that refused to join
// because it could not see them appears there with its reason.
import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Alert, Box, Button, Chip, CircularProgress, IconButton, Stack, Table, TableBody, TableCell,
  TableContainer, TableRow, TextField, Tooltip, Typography,
} from '@mui/material';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import { PanelPage, PanelSection, PanelStatus } from './PanelPage.jsx';
import { changesText } from './variants.js';

const TITLE = 'Folders';

// The Mac's own picker; `file` picks a file instead of a folder.
export async function chooseFolder(prompt, file = false) {
  const r = await fetch('/api/storage/choose_folder', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt, file }),
  });
  return r.ok ? (await r.json()).path : null;
}

export function FolderField({ id, label, value, onChange, prompt, onRemove, placeholder = '/Volumes/Astro/Raw', file = false, removeTitle = 'Remove this folder' }) {
  return (
    <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
      <TextField id={id} label={label} value={value} onChange={(e) => onChange(e.target.value)}
        size="small" fullWidth placeholder={placeholder}
        inputProps={{ spellCheck: false, style: { fontFamily: 'monospace' } }} />
      <Button variant="outlined" sx={{ flex: '0 0 auto' }}
        onClick={async () => { const p = await chooseFolder(prompt, file); if (p) onChange(p); }}>
        Choose…
      </Button>
      {onRemove && (
        <Tooltip title={removeTitle}>
          <IconButton aria-label={removeTitle} onClick={onRemove}><DeleteOutlineIcon /></IconButton>
        </Tooltip>
      )}
    </Box>
  );
}

const freeText = (gb) => (gb == null ? '' : gb >= 1000 ? `${(gb / 1000).toFixed(1)} TB free` : `${gb.toFixed(0)} GB free`);

// One machine's view of the folders: the rows the head configured, each with
// how this node sees it at that path.
function FolderRows({ seen }) {
  const rows = [
    ...(seen.input_dirs || []).map((c, i) => ({ label: `Raw data folder ${i + 1}`, ...c })),
    ...(seen.scratch_dir ? [{ label: 'Scratch folder', ...seen.scratch_dir }] : []),
    ...(seen.output_dir ? [{ label: 'Output folder', ...seen.output_dir }] : []),
    ...(seen.private_dir ? [{ label: 'Private folder', ...seen.private_dir }] : []),
  ];
  return (
    <TableContainer sx={{ overflowX: 'auto' }}>
      <Table size="small">
        <TableBody>
          {rows.map((r) => (
            <TableRow key={`${r.label}-${r.path}`}>
              <TableCell sx={{ whiteSpace: 'nowrap' }}>{r.label}</TableCell>
              <TableCell sx={{ fontFamily: 'monospace' }}>{r.path}</TableCell>
              <TableCell>
                {r.ok
                  ? <Chip size="small" color="success" label="Seen" />
                  : <Chip size="small" color="error" label={r.problem} />}
              </TableCell>
              <TableCell sx={{ whiteSpace: 'nowrap', color: 'text.secondary' }}>{freeText(r.free_gb)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
}

// The node's header: who it is (model, chip, memory), its name and address.
export function NodeHeader({ node, ip, head, tail }) {
  const summary = node?.summary ? `${node.summary} · ` : '';
  return (
    <Box sx={{ mb: 1 }}>
      <Typography variant="subtitle1" sx={{ fontWeight: 600 }}>
        {node?.host || ip}{head ? ' (head)' : ''}{tail || ''}
      </Typography>
      <Typography variant="caption" color="text.secondary">{summary}{ip}</Typography>
    </Box>
  );
}

// Every node's view, and the workers that could not join because of it.
function ClusterFolders({ enabled, version }) {
  const [cluster, setCluster] = useState(null);
  const [state, setState] = useState('loading');   // loading | ready | starting | failed

  const load = async () => {
    setState('loading');
    try {
      const r = await fetch('/api/folders/cluster');
      if (r.status === 503) { setState('starting'); return; }
      if (!r.ok) { setState('failed'); return; }
      setCluster(await r.json()); setState('ready');
    } catch (e) {
      setState('failed');
    }
  };
  useEffect(() => { if (enabled) load(); }, [enabled, version]);
  if (!enabled) return null;

  const nodes = cluster?.nodes || [];
  const reports = cluster?.reports || [];
  // Most installations are one Mac: then this is simply how AstroFlow sees the
  // folders, and nothing speaks of nodes, heads or sharing.
  const single = state !== 'ready' || (nodes.length <= 1 && reports.length === 0);
  return (
    <PanelSection title={single ? 'As AstroFlow sees them' : 'Every node'}
      meta={!single ? `${nodes.length} node${nodes.length === 1 ? '' : 's'}` : null}
      subtitle={single
        ? 'Whether each folder can be read, whether the output folder can be written, and the free space on its disk.'
        : 'The folders as each machine in the cluster sees them, at the same paths. File sharing is yours to '
          + 'set up: share the head\'s disks and mount them on each worker where the head has them. A worker that '
          + 'cannot see a folder does not join, and says so here.'}>
      {state === 'loading' && <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}><CircularProgress size={16} /><Typography variant="body2">Checking…</Typography></Box>}
      {state === 'starting' && <Typography variant="body2" color="text.secondary">AstroFlow is still starting; try again in a moment.</Typography>}
      {state === 'failed' && <Alert severity="error">The folder check did not run.</Alert>}
      {state === 'ready' && (
        <Stack spacing={2}>
          {nodes.map((n) => (
            <Box key={n.ip}>
              <NodeHeader node={n.node} ip={n.ip} head={!single && n.head} />
              {n.error
                ? <Alert severity="warning">Did not answer the folder check: {n.error}</Alert>
                : <FolderRows seen={n} />}
            </Box>
          ))}
          {reports.map((r) => (
            <Box key={r.host}>
              <NodeHeader node={r} ip={r.ip} tail=" — has not joined" />
              <Alert severity="error" sx={{ mb: 1 }}>
                {(r.problems || []).map((p) => <div key={p}>{p}</div>)}
              </Alert>
              {r.folders && <FolderRows seen={r.folders} />}
            </Box>
          ))}
        </Stack>
      )}
      <Box sx={{ mt: 1.5 }}>
        <Button variant="outlined" size="small" disabled={state === 'loading'} onClick={load}>Check again</Button>
      </Box>
    </PanelSection>
  );
}

// Sharing folders (`/api/sharing`): folders kept in step with other people's
// through a sync tool, each made with one recipe. Whoever makes a folder
// owns it and sets its recipe; the others join with their own email
// address. Objects are carted into a folder from the cart menu.
export function SharingFolders({ enabled }) {
  const [state, setState] = useState(null);
  const [email, setEmail] = useState('');
  const [path, setPath] = useState('');
  const [pipeline, setPipeline] = useState('');
  const [recipes, setRecipes] = useState([]);       // [{name, label}]: pipelines, and the cart's variants
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const show = (s) => { setState(s); setEmail((e) => e || s.email || ''); };
  useEffect(() => {
    if (!enabled) return;
    const get = (url) => fetch(url).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))));
    get('/api/sharing').then(show).catch((e) => setError(String(e)));
    Promise.all([get('/api/pipelines'), get('/api/presets')]).then(([p, v]) => setRecipes([
      ...(p.pipelines || []).map(({ name }) => ({ name, label: name })),
      ...Object.entries(v.variants || {}).map(([name, variant]) => (
        { name, label: `${variant.pipeline} (${changesText(variant.parameters)})` })),
    ])).catch((e) => console.warn(e));
  }, [enabled]);
  if (!enabled || !state) return null;

  const send = async (method, body) => {
    setBusy(true); setError(null);
    const r = await fetch('/api/sharing', {
      method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    setBusy(false);
    if (!r.ok) {
      const html = await r.text();
      setError(new DOMParser().parseFromString(html, 'text/html').querySelector('p')?.textContent || `HTTP ${r.status}`);
      return;
    }
    show(await r.json());
    if (method === 'POST') setPath('');
  };
  const same = (a, b) => (a || '').trim().toLowerCase() === (b || '').trim().toLowerCase();

  return (
    <PanelSection title="Sharing folders"
      meta={state.folders.length ? `${state.folders.length}` : 'none'}
      subtitle="A sharing folder is a folder you and other people keep in step with a sync tool (Dropbox, Drive, Syncthing: your choice), made with one recipe: a pipeline and its parameters. Cart an object into it from the cart menu, and it is built with the folder's recipe: your masters of it become panels in the others' mosaics, theirs in yours, each of you takes part of the work and uses what the others finish. Everything else you make stays in your output folder. Whoever makes a folder owns it: everyone works with the owner's recipe and versions of AstroFlow and its tools.">
      <Stack spacing={1.5}>
        {state.folders.map((f) => (
          <Box key={f.path} data-testid="sharing-folder">
            <Box sx={{ display: 'flex', gap: 1, alignItems: 'baseline' }}>
              <Typography variant="body2" sx={{ fontFamily: 'monospace', flex: 1, overflowWrap: 'anywhere' }}>{f.path}</Typography>
              <Button size="small" disabled={busy} onClick={() => send('DELETE', { path: f.path })}>Leave</Button>
              {same(f.owner, state.email) && f.refusal.length > 0 && (
                <Button size="small" disabled={busy} onClick={() => send('POST', { path: f.path, email: state.email })}>
                  Update to this AstroFlow
                </Button>
              )}
            </Box>
            <Typography variant="body2" color="text.secondary">
              {f.recipe
                ? `${[f.recipe.pipeline, changesText(f.recipe.parameters)].filter(Boolean).join(', ')}; owned by ${f.owner}; ${f.cart.length} carted into it`
                : 'Its recipe has not arrived yet.'}
              {f.clusters.length > 1 ? `; ${f.clusters.length} AstroFlow installs have worked in it` : ''}
            </Typography>
            {f.refusal.map((reason) => (
              <Alert key={reason} severity="warning" sx={{ mt: 0.5 }}>This folder is not used while this holds: {reason}.</Alert>
            ))}
          </Box>
        ))}
        <TextField id="sharing-email" label="Your email address" value={email} size="small" fullWidth
          onChange={(e) => setEmail(e.target.value)} placeholder="you@example.org" />
        <FolderField id="sharing-path" label="Folder to join, or a new one to make" value={path} onChange={setPath}
          prompt="Choose a sharing folder" placeholder="/Users/you/Dropbox/Our mosaic" />
        <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
          <TextField id="sharing-recipe" select label="Recipe, for a new folder" value={pipeline} size="small" fullWidth
            onChange={(e) => setPipeline(e.target.value)} SelectProps={{ native: true }} InputLabelProps={{ shrink: true }}>
            <option value="">(joining a folder that has one)</option>
            {recipes.map((r) => <option key={r.name} value={r.name}>{r.label}</option>)}
          </TextField>
          <Button variant="outlined" sx={{ flex: '0 0 auto' }} disabled={busy || !email.includes('@') || !path.trim()}
            onClick={() => send('POST', { path: path.trim(), email: email.trim(), pipeline: pipeline || undefined })}>
            Add
          </Button>
        </Box>
        {error && <Alert severity="error">{error}</Alert>}
      </Stack>
    </PanelSection>
  );
}

// The three kinds of folder nothing runs without.
const complete = (s) => Boolean(s.input_dirs.length && s.scratch_dir && s.output_dir);

export default function StoragePanel() {
  const [saved, setSaved] = useState(null);
  const [checked, setChecked] = useState(0);
  const [inputs, setInputs] = useState([]);
  const [scratch, setScratch] = useState('');
  const [output, setOutput] = useState('');
  const [privateDir, setPrivateDir] = useState('');
  const [error, setError] = useState(null);
  const [status, setStatus] = useState(null);
  const [saving, setSaving] = useState(false);

  const load = ({ private_mark: _, ...s }) => {
    setSaved(s);
    setInputs(s.input_dirs.length ? s.input_dirs : ['']);
    setScratch(s.scratch_dir || '');
    setOutput(s.output_dir || '');
    setPrivateDir(s.private_dir || '');
  };

  useEffect(() => {
    fetch('/api/storage').then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(load).catch((e) => setError(String(e)));
  }, []);

  if (!saved) return <PanelStatus title={TITLE} error={error}>Loading…</PanelStatus>;

  const wanted = {
    input_dirs: inputs.map((d) => d.trim()).filter(Boolean),
    scratch_dir: scratch.trim(),
    output_dir: output.trim(),
    private_dir: privateDir.trim(),
  };
  const dirty = JSON.stringify(wanted) !== JSON.stringify(saved);
  const outputMoves = saved.output_dir && wanted.output_dir !== saved.output_dir;

  const save = async () => {
    setSaving(true); setError(null); setStatus(null);
    const r = await fetch('/api/storage', {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(wanted),
    });
    setSaving(false);
    if (!r.ok) {
      const html = await r.text();
      setError(new DOMParser().parseFromString(html, 'text/html').querySelector('p')?.textContent || `HTTP ${r.status}`);
      return;
    }
    load(await r.json());
    setStatus('Saved. AstroFlow is rescanning with the new folders.');
    setChecked((n) => n + 1);
  };

  const setInput = (i) => (v) => setInputs(inputs.map((d, j) => (j === i ? v : d)));

  return (
    <PanelPage title={TITLE} intro={
      'AstroFlow reads your raw frames from the raw data folders, including every folder inside them, '
      + 'and never changes them. The masters it makes, and everything made from them (mosaics, colour images), '
      + 'go into the output folder. What it works out on the way to a master (the stack of each kind of frame, '
      + 'star flats, dust maps, previews of single frames) stays in the private folder. Working files that are only needed while something is being built '
      + 'go into the scratch folder, which can be emptied at any time. To work on something with other people, make a sharing folder below. '
      + 'No folder may be inside another.'}>
      {!complete(saved) && (
        <Alert severity="info">
          Choose your folders to start. Nothing is scanned until a raw data folder, a scratch folder and an output folder are set.
        </Alert>
      )}
      <PanelSection title="Raw data folders" meta={`${wanted.input_dirs.length} folder${wanted.input_dirs.length === 1 ? '' : 's'}`}
        subtitle="Where your capture software or ASIAir downloads land: subframes, and any calibration masters you keep beside them. New frames are picked up automatically.">
        <Stack spacing={1.5}>
          {inputs.map((d, i) => (
            <FolderField key={i} id={`input-dir-${i}`} label={`Raw data folder ${i + 1}`} value={d}
              onChange={setInput(i)} prompt="Choose a folder of raw frames" removeTitle="Remove this raw data folder"
              onRemove={inputs.length > 1 ? () => setInputs(inputs.filter((_, j) => j !== i)) : null} />
          ))}
          <Box><Button onClick={() => setInputs([...inputs, ''])}>Add raw data folder</Button></Box>
        </Stack>
      </PanelSection>
      <PanelSection title="Scratch folder"
        subtitle="Working files that are deleted as each step finishes. A fast local disk is best; anything left here can be deleted.">
        <FolderField id="scratch-dir" label="Scratch folder" value={scratch} onChange={setScratch}
          prompt="Choose where AstroFlow keeps its working files" />
      </PanelSection>
      <PanelSection title="Output folder"
        subtitle="Needs plenty of free space: a mosaic's intermediates can run to hundreds of gigabytes. Masters made by another program are picked up from a folder named imported_masters inside it.">
        <FolderField id="output-dir" label="Output folder" value={output} onChange={setOutput}
          prompt="Choose where AstroFlow writes its results" />
        {outputMoves && (
          <Alert severity="warning" sx={{ mt: 1.5 }}>
            A new output folder starts empty, so everything is rebuilt there. The old folder is left as it is.
          </Alert>
        )}
      </PanelSection>
      <PanelSection title="Private folder"
        subtitle="Kept like the output folder, and never shared. With more than one machine, choose a folder on a disk they all reach at the same path.">
        <FolderField id="private-dir" label="Private folder" value={privateDir} onChange={setPrivateDir}
          prompt="Choose where AstroFlow keeps what it makes on the way to a master" />
      </PanelSection>
      <SharingFolders enabled={Boolean(saved.output_dir)} />
      {error && <Alert severity="error">{error}</Alert>}
      {status && !dirty && <Alert severity="success">{status}</Alert>}
      <Box sx={{ display: 'flex', gap: 1 }}>
        <Button variant="contained" disabled={!dirty || saving || !complete(wanted)}
          onClick={save}>
          {saving ? 'Saving…' : 'Save folders'}
        </Button>
        <Button disabled={!dirty || saving} onClick={() => { load(saved); setError(null); }}>Revert</Button>
      </Box>
      <ClusterFolders enabled={complete(saved)} version={checked} />
    </PanelPage>
  );
}

// The front page on a fresh install: send the user to Folders until the
// folders are set, since nothing is scanned before then.
export function RequireFolders({ children }) {
  const navigate = useNavigate();
  useEffect(() => {
    fetch('/api/storage').then((r) => (r.ok ? r.json() : null))
      .then((s) => {
        if (s && !complete(s)) navigate('/folders', { replace: true });
      }).catch(() => {});
  }, [navigate]);
  return children;
}
