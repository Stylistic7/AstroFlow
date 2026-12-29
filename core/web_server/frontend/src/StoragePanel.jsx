// Folders: where AstroFlow reads raw frames (one or more raw data folders),
// where it writes what it makes (an output folder and a private folder),
// and the sharing folders it keeps in step with other
// people's (AstroFlow never learns how they sync). `GET/PUT
// /api/storage`; "Choose…" opens the Mac's own folder picker on the machine
// running AstroFlow (`POST /api/storage/choose_folder`). Below the settings,
// every machine in the cluster reports the folders as it sees them at those
// paths (`GET /api/folders/cluster`), and a worker that refused to join
// because it could not see them appears there with its reason.
import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Alert, Box, Button, Checkbox, Chip, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle,
  FormControlLabel, IconButton, Stack, Table, TableBody, TableCell, TableContainer, TableRow, TextField, Tooltip,
  Typography,
} from '@mui/material';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import CodeView from './CodeView.jsx';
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

// A recipe in words: the pipeline, what it changes, and the finishes published with it.
const recipeText = (r) => [r.pipeline, changesText(r.parameters),
  r.finishes?.length ? `shown with ${r.finishes.join(', ')}` : ''].filter(Boolean).join('; ');
const setBy = (r) => `set by ${r.by}${r.made ? ` on ${new Date(r.made * 1000).toLocaleDateString()}` : ''}`;

// One recipe as a folder carries it (`GET /api/sharing/recipe`): who set
// it, and every file it brings, to read before it is accepted.
function RecipeView({ recipe }) {
  return (
    <Stack spacing={1.5} data-testid="recipe">
      <Box>
        <Typography variant="body1">{recipeText(recipe)}</Typography>
        <Typography variant="body2" color="text.secondary">
          {setBy(recipe)}, with AstroFlow {recipe.astroflow}
          {Object.entries(recipe.tools || {}).map(([tool, version]) => `, ${tool} ${version}`).join('')}
        </Typography>
      </Box>
      {recipe.differs_here.map((reason) => <Alert key={reason} severity="warning">{reason}.</Alert>)}
      {recipe.files.length === 0 && (
        <Typography variant="body2" color="text.secondary">
          Everything in this recipe ships with AstroFlow; its code is on the Pipelines and Finishes pages.
        </Typography>
      )}
      {recipe.files.map((file) => (
        <Box key={`${file.kind} ${file.filename}`}>
          <Typography variant="subtitle2">The {file.kind} {file.name} ({file.filename})</Typography>
          {file.yours === 'differs' && (
            <Alert severity="warning" sx={{ my: 0.5 }}>Accepting replaces your own {file.filename}, which differs from this one.</Alert>
          )}
          {file.parse_error && <Alert severity="error" sx={{ my: 0.5 }}>This is not Python that parses ({file.parse_error}).</Alert>}
          {file.reaches.length > 0 && (
            <Alert severity="warning" sx={{ my: 0.5 }}>
              This file reaches beyond AstroFlow: {file.reaches.join('; ')}. Accepting allows it to.
            </Alert>
          )}
          <CodeView source={file.source} />
        </Box>
      ))}
    </Stack>
  );
}

// Choosing a recipe: a pipeline (or a variant of one from the cart) and the
// finishes to publish with it.
function RecipeChoice({ recipes, finishes, pipeline, onPipeline, chosen, onChosen, label }) {
  return (
    <Box sx={{ flex: 1 }}>
      <TextField id="sharing-recipe" select label={label} value={pipeline} size="small" fullWidth
        onChange={(e) => onPipeline(e.target.value)} SelectProps={{ native: true }} InputLabelProps={{ shrink: true }}>
        <option value="">(none chosen)</option>
        {recipes.map((r) => <option key={r.name} value={r.name}>{r.label}</option>)}
      </TextField>
      {finishes.length > 0 && (
        <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', columnGap: 1 }}>
          <Typography variant="body2" color="text.secondary">Finishes to publish with it:</Typography>
          {finishes.map((name) => (
            <FormControlLabel key={name} label={<Typography variant="body2">{name}</Typography>}
              control={<Checkbox size="small" checked={chosen.includes(name)}
                onChange={(e) => onChosen(e.target.checked ? [...chosen, name] : chosen.filter((n) => n !== name))} />} />
          ))}
        </Box>
      )}
    </Box>
  );
}

// The masters carted into a folder that the share check holds back
// (`metadata/share_gate.py`), each with the check's reasons, so that nobody
// wonders why a panel never reaches the others. The check is a verdict: one
// master, or everything carted into the folder, is lent all the same if its
// person says so (`POST /api/sharing/lend_anyway`).
function HeldBack({ folder, busy, send }) {
  const masters = folder.held_back || [];
  if (masters.length === 0) return null;
  const lend = (body) => send('/api/sharing/lend_anyway', 'POST', body);
  if (folder.lend_anyway) {
    return (
      <Alert severity="info" sx={{ mt: 0.5 }} data-testid="held-back"
        action={<Button color="inherit" size="small" disabled={busy} onClick={() => lend({ path: folder.path, lend: false })}>Apply the share check again</Button>}>
        Everything carted into this folder is lent, whatever the share check says
        ({masters.length === 1 ? '1 master' : `${masters.length} masters`} it would hold back).
      </Alert>
    );
  }
  const held = masters.filter((m) => !m.lent_anyway).length;
  return (
    <Alert severity={held ? 'warning' : 'info'} sx={{ mt: 0.5, '& .MuiAlert-message': { flex: 1 } }} data-testid="held-back">
      <Box sx={{ display: 'flex', gap: 1, alignItems: 'baseline' }}>
        <Typography variant="body2" sx={{ flex: 1 }}>
          {held
            ? `The share check holds back ${held === 1 ? '1 master' : `${held} masters`} carted into this folder, so nobody else in it sees ${held === 1 ? 'it' : 'them'}.`
            : 'Every master the share check would hold back is lent anyway.'}
        </Typography>
        {held > 0 && (
          <Button color="inherit" size="small" disabled={busy} onClick={() => lend({ path: folder.path, lend: true })}>Lend them all anyway</Button>
        )}
      </Box>
      {masters.map((m) => (
        <Box key={m.stack} sx={{ display: 'flex', gap: 1, alignItems: 'baseline' }}>
          <Typography variant="body2" sx={{ flex: 1 }}>
            {m.name}{m.filter ? `, ${m.filter}` : ''}: {m.reasons.join(' · ')}{m.lent_anyway ? ' (lent anyway)' : ''}
          </Typography>
          <Button color="inherit" size="small" disabled={busy} onClick={() => lend({ stack: m.stack, lend: !m.lent_anyway })}>
            {m.lent_anyway ? 'Hold it back' : 'Lend it anyway'}
          </Button>
        </Box>
      ))}
    </Alert>
  );
}

// Sharing folders (`/api/sharing`): folders kept in step with other people's
// through a sync tool, each made with one recipe. Whoever makes a folder
// sets its first recipe and anyone in it may set the next; a recipe whose
// code is new here is used only once it has been looked at and accepted.
// Objects are carted
// into a folder from the cart menu.
export function SharingFolders({ enabled }) {
  const [state, setState] = useState(null);
  const [email, setEmail] = useState('');
  const [path, setPath] = useState('');
  const [pipeline, setPipeline] = useState('');
  const [chosen, setChosen] = useState([]);         // the finishes ticked in whichever recipe form is open
  const [recipes, setRecipes] = useState([]);       // [{name, label}]: pipelines, and the cart's variants
  const [finishes, setFinishes] = useState([]);     // the names of the finishes loaded here
  const [looking, setLooking] = useState(null);     // a recipe being read: `GET /api/sharing/recipe`, and `joining`
  const [changing, setChanging] = useState(null);   // the path of the folder whose recipe is being set anew
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const show = (s) => { setState(s); setEmail((e) => e || s.email || ''); };
  const get = (url) => fetch(url).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))));
  useEffect(() => {
    if (!enabled) return;
    get('/api/sharing').then(show).catch((e) => setError(String(e)));
    Promise.all([get('/api/pipelines'), get('/api/presets')]).then(([p, v]) => setRecipes([
      ...(p.pipelines || []).map(({ name }) => ({ name, label: name })),
      ...Object.entries(v.variants || {}).map(([name, variant]) => (
        { name, label: `${variant.pipeline} (${changesText(variant.parameters)})` })),
    ])).catch((e) => console.warn(e));
    get('/api/registry/finishes')
      .then((f) => setFinishes((f.finishes || []).filter((row) => row.loaded).map((row) => row.name)))
      .catch((e) => console.warn(e));
  }, [enabled]);
  // The app says when its objects changed (a pass found something, another
  // page changed a folder): the folders are read again, the forms left alone.
  useEffect(() => {
    if (!enabled) return undefined;
    const again = () => get('/api/sharing').then(show).catch(() => {});
    window.addEventListener('astroflow:reload', again);
    return () => window.removeEventListener('astroflow:reload', again);
  }, [enabled]);
  if (!enabled || !state) return null;

  const send = async (url, method, body) => {
    setBusy(true); setError(null);
    const r = await fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    setBusy(false);
    if (!r.ok) {
      const html = await r.text();
      setError(new DOMParser().parseFromString(html, 'text/html').querySelector('p')?.textContent || `HTTP ${r.status}`);
      return false;
    }
    show(await r.json());
    setLooking(null); setChanging(null); setPipeline(''); setChosen([]);
    return true;
  };
  const look = (folder) => get(`/api/sharing/recipe?path=${encodeURIComponent(folder)}`)
    .then(setLooking)
    .catch((e) => setError(String(e)));
  // A folder that has a recipe is joined by reading it first; one that has none is made.
  const add = async () => {
    setError(null);
    const there = await get(`/api/sharing/recipe?path=${encodeURIComponent(path.trim())}`).catch((e) => setError(String(e)));
    if (!there) return;
    if (!there.new) { setLooking({ ...there, joining: true }); return; }
    if (await send('/api/sharing', 'POST',
      { path: path.trim(), email: email.trim(), pipeline: pipeline || undefined, finishes: chosen })) setPath('');
  };
  const versionsDiffer = (f) => f.refusal.some((reason) => / here, .* in the folder$/.test(reason));

  return (
    <PanelSection title="Sharing folders"
      meta={state.folders.length ? `${state.folders.length}` : 'none'}
      subtitle="A sharing folder is a folder you and other people keep in step with a sync tool (Dropbox, Drive, Syncthing: your choice), made with one recipe: a pipeline, its parameters, and the finishes to show the result with. Cart an object into it from the cart menu, and it is built with the folder's recipe: your masters of it become panels in the others' mosaics, theirs in yours, each of you takes part of the work and uses what the others finish. Everything else you make stays in your output folder. The folder carries the code of its recipe, so whoever joins has it. Anyone in a folder may set a new recipe; everyone else reads it and accepts it before their AstroFlow uses it.">
      <Stack spacing={1.5}>
        {state.folders.map((f) => (
          <Box key={f.path} data-testid="sharing-folder">
            <Box sx={{ display: 'flex', gap: 1, alignItems: 'baseline', flexWrap: 'wrap' }}>
              <Typography variant="body2" sx={{ fontFamily: 'monospace', flex: 1, overflowWrap: 'anywhere' }}>{f.path}</Typography>
              {(f.recipe || f.choices > 0) && <Button size="small" disabled={busy} onClick={() => look(f.path)}>Recipe</Button>}
              {f.recipe && (
                <Button size="small" disabled={busy}
                  onClick={() => { setChanging(f.path); setPipeline(''); setChosen(f.recipe.finishes); }}>
                  Change recipe
                </Button>
              )}
              {f.accepted && versionsDiffer(f) && (
                <Button size="small" disabled={busy} onClick={() => send('/api/sharing/recipe', 'POST', { path: f.path })}>
                  Update to this AstroFlow
                </Button>
              )}
              <Button size="small" disabled={busy} onClick={() => send('/api/sharing', 'DELETE', { path: f.path })}>Leave</Button>
            </Box>
            <Typography variant="body2" color="text.secondary">
              {f.recipe ? `${recipeText(f.recipe)}; ${setBy(f)}; ${f.cart.length} carted into it`
                : f.choices > 0 ? `${f.choices} recipes were set at the same time: choose the one to keep.`
                  : 'Its recipe has not arrived yet.'}
              {f.clusters.length > 1 ? `; ${f.clusters.length} AstroFlow installs have worked in it` : ''}
            </Typography>
            {f.refusal.map((reason) => (
              <Alert key={reason} severity="warning" sx={{ mt: 0.5 }}
                action={f.recipe && !f.accepted
                  ? <Button color="inherit" size="small" onClick={() => look(f.path)}>Look at it</Button> : undefined}>
                This folder is not used while this holds: {reason}.
              </Alert>
            ))}
            <HeldBack folder={f} busy={busy} send={send} />
            {changing === f.path && (
              <Box sx={{ mt: 1 }}>
                <Box sx={{ display: 'flex', gap: 1, alignItems: 'flex-start' }}>
                  <RecipeChoice recipes={recipes} finishes={finishes} label="The new recipe"
                    pipeline={pipeline} onPipeline={setPipeline} chosen={chosen} onChosen={setChosen} />
                  <Button variant="outlined" sx={{ flex: '0 0 auto' }} disabled={busy || !pipeline}
                    onClick={() => send('/api/sharing/recipe', 'POST', { path: f.path, pipeline, finishes: chosen })}>
                    Set recipe
                  </Button>
                  <Button sx={{ flex: '0 0 auto' }} onClick={() => setChanging(null)}>Cancel</Button>
                </Box>
                <Typography variant="body2" color="text.secondary">
                  Everything carted into this folder is built again with the new recipe, where it differs. An
                  AstroFlow that already has this pipeline and these finishes takes the new recipe up by itself; the
                  others are asked to read it and accept it, and work without the folder until they do. When your
                  next run ends, everything in the folder that the new recipe does not make is removed from it,
                  whoever made it; every output folder keeps its own copies.
                </Typography>
              </Box>
            )}
          </Box>
        ))}
        <TextField id="sharing-email" label="Your email address" value={email} size="small" fullWidth
          onChange={(e) => setEmail(e.target.value)} placeholder="you@example.org" />
        <FolderField id="sharing-path" label="Folder to join, or a new one to make" value={path} onChange={setPath}
          prompt="Choose a sharing folder" placeholder="/Users/you/Dropbox/Our mosaic" />
        {changing === null && (
          <Box sx={{ display: 'flex', gap: 1, alignItems: 'flex-start' }}>
            <RecipeChoice recipes={recipes} finishes={finishes} label="Recipe, for a new folder"
              pipeline={pipeline} onPipeline={setPipeline} chosen={chosen} onChosen={setChosen} />
            <Button variant="outlined" sx={{ flex: '0 0 auto' }} disabled={busy || !email.includes('@') || !path.trim()}
              onClick={add}>
              Add
            </Button>
          </Box>
        )}
        {error && <Alert severity="error">{error}</Alert>}
      </Stack>
      <Dialog open={Boolean(looking)} onClose={() => setLooking(null)} maxWidth="lg" fullWidth>
        {looking && (
          <>
            <DialogTitle sx={{ pb: 0.5 }}>
              {looking.choices ? 'Two recipes were set at the same time' : 'The recipe of this folder'}
              <Typography variant="caption" sx={{ display: 'block', fontFamily: 'monospace', opacity: 0.7, wordBreak: 'break-all' }}>
                {looking.path}
              </Typography>
            </DialogTitle>
            <DialogContent>
              {looking.new && <Typography variant="body2">Its recipe has not arrived yet.</Typography>}
              {looking.digest && <RecipeView recipe={looking} />}
              {(looking.choices || []).map((choice) => (
                <Box key={choice.digest} sx={{ mb: 3 }}>
                  <RecipeView recipe={choice} />
                  <Button variant="outlined" sx={{ mt: 1 }} disabled={busy || looking.joining}
                    onClick={() => send('/api/sharing/recipe', 'POST', { path: looking.path, keep: choice.digest })}>
                    Keep this one
                  </Button>
                </Box>
              ))}
              {looking.choices && looking.joining && (
                <Alert severity="info">Someone already in the folder has to keep one of them before it can be joined.</Alert>
              )}
              {error && <Alert severity="error" sx={{ mt: 1 }}>{error}</Alert>}
            </DialogContent>
            <DialogActions>
              {looking.digest && looking.joining && (
                <Button variant="contained" disabled={busy} onClick={async () => {
                  if (await send('/api/sharing', 'POST', { path: looking.path, email: email.trim(), accept: looking.digest })) setPath('');
                }}>
                  Accept and join
                </Button>
              )}
              {looking.digest && !looking.joining && !looking.accepted && (
                <Button variant="contained" disabled={busy}
                  onClick={() => send('/api/sharing/accept', 'POST', { path: looking.path, digest: looking.digest })}>
                  Accept
                </Button>
              )}
              <Button onClick={() => setLooking(null)}>Close</Button>
            </DialogActions>
          </>
        )}
      </Dialog>
    </PanelSection>
  );
}

// The two kinds of folder nothing runs without.
const complete = (s) => Boolean(s.input_dirs.length && s.output_dir);

export default function StoragePanel() {
  const [saved, setSaved] = useState(null);
  const [checked, setChecked] = useState(0);
  const [inputs, setInputs] = useState([]);
  const [output, setOutput] = useState('');
  const [privateDir, setPrivateDir] = useState('');
  const [error, setError] = useState(null);
  const [status, setStatus] = useState(null);
  const [saving, setSaving] = useState(false);

  const load = ({ private_mark: _, ...s }) => {
    setSaved(s);
    setInputs(s.input_dirs.length ? s.input_dirs : ['']);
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
      + 'star flats, dust maps, previews of single frames) stays in the private folder. '
      + 'To work on something with other people, make a sharing folder below. '
      + 'No folder may be inside another.'}>
      {!complete(saved) && (
        <Alert severity="info">
          Choose your folders to start. Nothing is scanned until a raw data folder and an output folder are set.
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
