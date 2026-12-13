/**
 * The Pipelines and Finishes pages (2026-10-03): every pipeline or finish
 * present in the system, built-in or installed, with its author, version,
 * description and the file that defines it. Rows come from
 * /api/registry/<kind> (pipelines.registry.pipeline_listing /
 * finishes.registry.finish_listing).
 *
 * A row opens its file read-only, to read or copy into a forum post; Import
 * saves pasted code into the user's folder. A file that reaches beyond
 * AstroFlow (other programs, files, the network, dynamic code, packages we
 * do not ship) is held back until the user allows it, that file by its
 * content or every file at once (extension_safety). Editing is for the
 * user's own editor.
 */
import { useCallback, useEffect, useState } from 'react';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import FormControlLabel from '@mui/material/FormControlLabel';
import Paper from '@mui/material/Paper';
import Switch from '@mui/material/Switch';
import TextField from '@mui/material/TextField';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import CodeView from './CodeView.jsx';
import { PanelPage, PanelSection, PanelStatus } from './PanelPage.jsx';

// What a pipeline can build, in the order it builds them.
const LEVELS = ['Stack', 'Target', 'Mosaic', 'Sky'];

// A single-channel finish's swatch: the colour its filter is drawn in.
const CHANNEL_COLOURS = {
    H: '#e5484d', S: '#d97b3a', O: '#2fb8ac', R: '#e5484d', G: '#4cae5b', B: '#4a7fe0', L: '#d8d8d8',
};

const KINDS = {
    pipelines: {
        title: 'Pipelines',
        installDir: '~/AstroFlow/pipelines/',
        groups: [
            { title: 'Pipelines', meta: 'what turns frames into pictures', keep: (r) => r.listed !== false },
            { title: 'Internal', meta: 'used by AstroFlow itself, not offered in menus', keep: (r) => r.listed === false },
        ],
    },
    finishes: {
        title: 'Finishes',
        installDir: '~/AstroFlow/finishes/',
        groups: [
            { title: 'Palettes', meta: 'combine several channels into one picture', keep: (r) => !r.role },
            { title: 'Single channels', meta: 'one filter through the pinned stretch', keep: (r) => r.role && r.role !== 'none', compact: true },
            { title: 'Other', keep: (r) => r.role === 'none' },
        ],
    },
};

const mono = { fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize: 12 };

async function getJson(url, init) {
    const res = await fetch(url, init);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `${res.status} ${res.statusText}`);
    return body;
}

const post = (url, body) => getJson(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});

/** What a file reaches for, as one line per capability. */
function Reaches({ reaches, parseError }) {
    if (parseError) return <Alert severity="error" sx={{ my: 1 }}>Does not parse: {parseError}</Alert>;
    if (!reaches?.length) {
        return <Typography variant="body2" sx={{ my: 1, opacity: 0.8 }}>Keeps to AstroFlow's own framework.</Typography>;
    }
    return (
        <Alert severity="warning" sx={{ my: 1 }}>
            <Typography variant="body2" sx={{ fontWeight: 600 }}>Reaches beyond AstroFlow:</Typography>
            <Box component="ul" sx={{ m: 0, pl: 2.5 }}>
                {reaches.map((line) => <li key={line}><Typography variant="body2">{line}</Typography></li>)}
            </Box>
        </Alert>
    );
}

/** The switch that lets one file, by its content, load. */
function AllowSwitch({ kind, status, onChange }) {
    const [busy, setBusy] = useState(false);
    if (!status || status.builtin || !status.reaches?.length || status.parseError) return null;
    const flip = async (e) => {
        setBusy(true);
        try {
            const r = await post(`/api/registry/${kind}/allow`, { hash: status.hash, allowed: e.target.checked });
            onChange(r.allowed);
        } finally {
            setBusy(false);
        }
    };
    return (
        <FormControlLabel
            control={<Switch checked={!!status.allowed} onChange={flip} disabled={busy} />}
            label={<Typography variant="body2">Allow this file to load, as it is now (an edit asks again). Takes effect at the next start.</Typography>}
        />
    );
}

/** The line a location (`path:line`) points at, or null. */
const lineOf = (location) => Number(/:(\d+)$/.exec(location ?? '')?.[1]) || null;

/** A location as people read it: the file's name and line, the full path on hover. */
function Where({ location }) {
    const short = (location ?? '').split('/').pop();
    return (
        <Tooltip title={location ?? ''} placement="top-start">
            <Box component="span" sx={{ ...mono, color: 'text.secondary', minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {short}
            </Box>
        </Tooltip>
    );
}

/** The chips that say where a file came from and whether it loads. */
function StateChips({ r }) {
    return (
        <>
            {r.origin === 'installed' && <Chip size="small" color="info" variant="outlined" label="installed" />}
            {r.loaded === false && <Chip size="small" color="warning" label={r.parse_error ? 'does not parse' : 'not loaded: allow it to use'} />}
            {r.loaded !== false && r.reaches?.length > 0 && <Chip size="small" color="warning" variant="outlined" label="reaches beyond AstroFlow" />}
        </>
    );
}

/** Which of Stack, Target, Mosaic and Sky a pipeline builds, as one strip. */
function Builds({ processes }) {
    const has = new Set(processes ?? []);
    return (
        <Box data-testid="builds" sx={{ display: 'flex', alignItems: 'center', gap: 0.5, flexWrap: 'wrap' }}>
            {LEVELS.map((level, i) => (
                <Box key={level} sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                    {i > 0 && <Box component="span" sx={{ color: 'text.disabled', fontSize: 11 }}>›</Box>}
                    <Box component="span" data-built={has.has(level) || undefined}
                         sx={{ fontSize: 11.5, px: 0.9, py: 0.15, borderRadius: 10, border: 1,
                               borderColor: has.has(level) ? 'rgba(255,255,255,0.35)' : 'divider',
                               color: has.has(level) ? 'text.primary' : 'text.disabled',
                               bgcolor: has.has(level) ? 'rgba(255,255,255,0.06)' : 'transparent',
                               textDecoration: has.has(level) ? 'none' : 'line-through' }}>
                        {level}
                    </Box>
                </Box>
            ))}
        </Box>
    );
}

/** What a finish reads: the layers it is offered on. */
function Reads({ reads }) {
    return (
        <Box sx={{ display: 'flex', gap: 0.5, flexWrap: 'wrap' }}>
            {(reads ?? []).map((name) => (
                <Box key={name} component="span" sx={{ fontSize: 11.5, px: 0.9, py: 0.15, borderRadius: 10,
                                                       border: 1, borderColor: 'divider', color: 'text.secondary' }}>{name}</Box>
            ))}
        </Box>
    );
}

function Card({ kind, r, onOpen, compact }) {
    const swatch = kind === 'finishes' && CHANNEL_COLOURS[r.role];
    return (
        <Paper variant="outlined" data-testid="registry-card" role="button" tabIndex={0}
               onClick={() => onOpen(r)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(r); } }}
               sx={{ p: compact ? 1.25 : 1.75, display: 'flex', flexDirection: 'column', gap: compact ? 0.75 : 1.25, cursor: 'pointer',
                     transition: 'border-color 120ms, background-color 120ms',
                     '&:hover': { borderColor: 'rgba(255,255,255,0.4)', bgcolor: 'rgba(255,255,255,0.025)' },
                     '&:focus-visible': { outline: '2px solid', outlineColor: 'info.light', outlineOffset: 2 } }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                {swatch && <Box sx={{ width: 14, height: 14, borderRadius: '50%', bgcolor: swatch, flex: 'none',
                                      boxShadow: `0 0 10px ${swatch}66` }} />}
                <Typography variant={compact ? 'subtitle1' : 'h6'} sx={{ fontWeight: 600, lineHeight: 1.25 }}>{r.name}</Typography>
                <StateChips r={r} />
            </Box>
            {!compact && (
                <Typography variant="body2" color={r.description ? 'text.primary' : 'text.secondary'}
                            sx={{ opacity: r.description ? 0.88 : 1, lineHeight: 1.5 }}>
                    {r.description ?? '—'}
                </Typography>
            )}
            {kind === 'pipelines' ? <Builds processes={r.processes} /> : !compact && <Reads reads={r.reads} />}
            <Box sx={{ flex: 1 }} />
            <Box sx={{ display: 'flex', alignItems: 'baseline', gap: 1.5, pt: compact ? 0 : 1,
                       borderTop: compact ? 0 : 1, borderColor: 'divider', fontSize: 12, minWidth: 0 }}>
                {!compact && <Box component="span" sx={{ color: 'text.secondary', whiteSpace: 'nowrap' }}>{r.author ?? '—'}</Box>}
                <Box component="span" sx={{ ...mono, color: 'text.secondary', whiteSpace: 'nowrap' }}>{r.version ?? '—'}</Box>
                <Box sx={{ flex: 1 }} />
                <Where location={r.location} />
            </Box>
        </Paper>
    );
}

function SourceDialog({ kind, row, onClose }) {
    const [data, setData] = useState(null);
    const [error, setError] = useState(null);
    const [copied, setCopied] = useState(false);
    useEffect(() => {
        if (!row) return;
        setData(null);
        setError(null);
        getJson(`/api/registry/${kind}/source?location=${encodeURIComponent(row.location)}`)
            .then(setData).catch((e) => setError(e.message));
    }, [kind, row]);
    const copy = async () => {
        try {
            await navigator.clipboard.writeText(data.source);
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
        } catch (e) { setError(`Could not copy: ${e.message}`); }
    };
    return (
        <Dialog open={!!row} onClose={onClose} maxWidth="lg" fullWidth>
            <DialogTitle sx={{ pb: 0.5 }}>
                {row?.name}
                <Typography variant="caption" sx={{ display: 'block', ...mono, opacity: 0.7, wordBreak: 'break-all' }}>{row?.location}</Typography>
            </DialogTitle>
            <DialogContent>
                {error && <Alert severity="error">{error}</Alert>}
                {!data && !error && <Typography variant="body2">Reading…</Typography>}
                {data && (
                    <>
                        <Reaches reaches={data.reaches} parseError={data.parse_error} />
                        <AllowSwitch kind={kind} status={data} onChange={(allowed) => setData({ ...data, allowed })} />
                        <CodeView source={data.source} focus={lineOf(row?.location)} />
                    </>
                )}
            </DialogContent>
            <DialogActions>
                <Button onClick={copy} disabled={!data}>{copied ? 'Copied' : 'Copy'}</Button>
                <Button onClick={onClose}>Close</Button>
            </DialogActions>
        </Dialog>
    );
}

function ImportDialog({ kind, open, onClose, onImported }) {
    const [code, setCode] = useState('');
    const [filename, setFilename] = useState('');
    const [check, setCheck] = useState(null);     // the dry run's answer
    const [result, setResult] = useState(null);   // the save's answer
    const [error, setError] = useState(null);
    const reset = () => { setCode(''); setFilename(''); setCheck(null); setResult(null); setError(null); };
    const close = () => { reset(); onClose(); };
    const look = async () => {
        setError(null);
        try {
            const r = await post(`/api/registry/${kind}/import`, { code, filename: filename || undefined, dry_run: true });
            setCheck(r);
            if (!filename) setFilename(r.filename);
        } catch (e) { setCheck(null); setError(e.message); }
    };
    const save = async (overwrite = false) => {
        setError(null);
        try {
            const r = await post(`/api/registry/${kind}/import`, { code, filename, overwrite });
            setResult(r);
            onImported();
        } catch (e) { setError(e.message); }
    };
    const single = kind.slice(0, -1);
    return (
        <Dialog open={open} onClose={close} maxWidth="md" fullWidth>
            <DialogTitle>Import a {single}</DialogTitle>
            <DialogContent>
                <Typography variant="body2" sx={{ mb: 1 }}>
                    Paste the code of a {single}, from a forum post for example. It is saved into {KINDS[kind].installDir} and
                    loads the next time AstroFlow starts. Nothing runs when you paste.
                </Typography>
                {!result && (
                    <TextField
                        multiline minRows={10} maxRows={22} fullWidth value={code}
                        onChange={(e) => { setCode(e.target.value); setCheck(null); }}
                        placeholder={`# a ${single}, as its file reads`}
                        inputProps={{ style: mono, spellCheck: false }}
                    />
                )}
                {error && <Alert severity="error" sx={{ mt: 1 }}>{error}</Alert>}
                {check && !result && (
                    <Box sx={{ mt: 1 }}>
                        <Reaches reaches={check.reaches} />
                        <TextField
                            size="small" label="File name" value={filename}
                            onChange={(e) => setFilename(e.target.value)} sx={{ mt: 1, minWidth: 320 }}
                            helperText={check.exists ? 'A file of this name exists; saving replaces it.' : `Saved as ${KINDS[kind].installDir}${filename}`}
                        />
                    </Box>
                )}
                {result && (
                    <Alert severity="success" sx={{ mt: 1 }}>
                        Saved as <Box component="span" sx={mono}>{result.path}</Box>. It loads {result.loads}
                        {result.reaches?.length && !result.allowed
                            ? ', once you allow it: it reaches beyond AstroFlow, so open it from the list and switch it on.'
                            : '.'}
                    </Alert>
                )}
            </DialogContent>
            <DialogActions>
                <Button onClick={close}>{result ? 'Close' : 'Cancel'}</Button>
                {!result && !check && <Button onClick={look} disabled={!code.trim()}>Check</Button>}
                {!result && check && <Button onClick={() => save(check.exists)} variant="contained">Save</Button>}
            </DialogActions>
        </Dialog>
    );
}

export default function RegistryPanel({ kind }) {
    const k = KINDS[kind];
    const [rows, setRows] = useState(null);
    const [error, setError] = useState(null);
    const [viewing, setViewing] = useState(null);
    const [importing, setImporting] = useState(false);

    const load = useCallback(() => {
        setError(null);
        getJson(`/api/registry/${kind}`).then((d) => setRows(d[kind])).catch((e) => setError(e.message));
    }, [kind]);
    useEffect(() => { setRows(null); load(); }, [load]);

    if (error) return <PanelStatus title={k.title} error={error} />;
    if (!rows) return <PanelStatus title={k.title}>Loading {kind}…</PanelStatus>;
    const installed = rows.filter((r) => r.origin === 'installed').length;
    const held = rows.filter((r) => r.loaded === false).length;
    return (
        <PanelPage title={k.title} intro={<>
            {rows.length} present: {rows.length - installed} built-in, {installed} installed.
            Installed {kind} load from <Box component="span" sx={mono}>{k.installDir}</Box>; click one to read or copy
            its code. A file that reaches beyond AstroFlow (other programs, files, the network, packages AstroFlow does
            not ship) loads only once you allow it, here for that file or in Options for every file
            {held ? `; ${held} waiting` : ''}.
        </>}>
            <Box sx={{ display: 'flex', gap: 2 }}>
                <Button variant="outlined" size="small" onClick={() => setImporting(true)}>Import…</Button>
            </Box>
            {k.groups.map((g) => {
                const members = rows.filter(g.keep);
                if (!members.length) return null;
                return (
                    <PanelSection key={g.title} title={g.title} meta={g.meta && `${members.length} · ${g.meta}`}>
                        <Box sx={{ display: 'grid', gap: 1.5,
                                   gridTemplateColumns: `repeat(auto-fill, minmax(${g.compact ? 220 : 340}px, 1fr))` }}>
                            {members.map((r) => <Card key={`${r.name}|${r.location}`} kind={kind} r={r} onOpen={setViewing} compact={g.compact} />)}
                        </Box>
                    </PanelSection>
                );
            })}
            <SourceDialog kind={kind} row={viewing} onClose={() => { setViewing(null); load(); }} />
            <ImportDialog kind={kind} open={importing} onClose={() => setImporting(false)} onImported={load} />
        </PanelPage>
    );
}
