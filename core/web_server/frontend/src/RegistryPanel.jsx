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
import Table from '@mui/material/Table';
import TableBody from '@mui/material/TableBody';
import TableCell from '@mui/material/TableCell';
import TableContainer from '@mui/material/TableContainer';
import TableHead from '@mui/material/TableHead';
import TableRow from '@mui/material/TableRow';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { PanelPage, PanelStatus } from './PanelPage.jsx';

const KINDS = {
    pipelines: {
        title: 'Pipelines',
        installDir: '~/AstroFlow/pipelines/',
        extraHeader: 'Processes',
        extra: (r) => (r.processes ?? []).join(', '),
        badge: (r) => (r.listed === false ? 'internal' : null),
    },
    finishes: {
        title: 'Finishes',
        installDir: '~/AstroFlow/finishes/',
        extraHeader: 'Reads',
        extra: (r) => (r.reads ?? []).join(', '),
        badge: (r) => (r.role && r.role !== 'none' ? `channel ${r.role}` : null),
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
        <Dialog open={!!row} onClose={onClose} maxWidth="md" fullWidth>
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
                        <Box component="pre" sx={{ ...mono, m: 0, mt: 1, p: 1.5, maxHeight: '60vh', overflow: 'auto',
                                                  bgcolor: 'action.hover', borderRadius: 1, whiteSpace: 'pre', lineHeight: 1.45 }}>
                            {data.source}
                        </Box>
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
    const [allowUnsafe, setAllowUnsafe] = useState(null);
    const [viewing, setViewing] = useState(null);
    const [importing, setImporting] = useState(false);

    const load = useCallback(() => {
        setError(null);
        getJson(`/api/registry/${kind}`).then((d) => setRows(d[kind])).catch((e) => setError(e.message));
        getJson('/api/registry/allow_unsafe').then((d) => setAllowUnsafe(d.allow_unsafe)).catch(() => {});
    }, [kind]);
    useEffect(() => { setRows(null); load(); }, [load]);

    const flipAll = async (e) => {
        const r = await post('/api/registry/allow_unsafe', { allow_unsafe: e.target.checked });
        setAllowUnsafe(r.allow_unsafe);
        load();
    };

    if (error) return <PanelStatus title={k.title} error={error} />;
    if (!rows) return <PanelStatus title={k.title}>Loading {kind}…</PanelStatus>;
    const installed = rows.filter((r) => r.origin === 'installed').length;
    const held = rows.filter((r) => r.loaded === false).length;
    return (
        <PanelPage title={k.title} intro={<>
            {rows.length} present: {rows.length - installed} built-in, {installed} installed.
            Installed {kind} load from <Box component="span" sx={mono}>{k.installDir}</Box>; click one to read or copy
            its code. A file that reaches beyond AstroFlow (other programs, files, the network, packages AstroFlow does
            not ship) loads only once you allow it{held ? `; ${held} waiting` : ''}.
        </>}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, mb: 1, flexWrap: 'wrap' }}>
                <Button variant="outlined" size="small" onClick={() => setImporting(true)}>Import…</Button>
                <FormControlLabel
                    control={<Switch size="small" checked={!!allowUnsafe} onChange={flipAll} disabled={allowUnsafe === null} />}
                    label={<Typography variant="body2">Load every installed file without asking</Typography>}
                />
            </Box>
            <TableContainer component={Paper} variant="outlined" sx={{ overflowX: 'auto' }}>
                <Table size="small">
                    <TableHead>
                        <TableRow>
                            <TableCell>Name</TableCell>
                            <TableCell sx={{ minWidth: 280 }}>Description</TableCell>
                            <TableCell>Author</TableCell>
                            <TableCell>Version</TableCell>
                            <TableCell>{k.extraHeader}</TableCell>
                            <TableCell>Location</TableCell>
                        </TableRow>
                    </TableHead>
                    <TableBody>
                        {rows.map((r) => {
                            const badge = k.badge(r);
                            return (
                                <TableRow key={`${r.name}|${r.location}`} hover onClick={() => setViewing(r)}
                                          sx={{ verticalAlign: 'top', cursor: 'pointer' }}>
                                    <TableCell sx={{ whiteSpace: 'nowrap' }}>
                                        <Typography variant="body2" sx={{ fontWeight: 600 }}>{r.name}</Typography>
                                        <Box sx={{ display: 'flex', gap: 0.5, mt: 0.5, flexWrap: 'wrap' }}>
                                            <Chip size="small" label={r.origin}
                                                  color={r.origin === 'installed' ? 'primary' : 'default'}
                                                  variant={r.origin === 'installed' ? 'filled' : 'outlined'} />
                                            {badge && <Chip size="small" variant="outlined" label={badge} />}
                                            {r.loaded === false && <Chip size="small" color="warning" label={r.parse_error ? 'does not parse' : 'not loaded: allow it to use'} />}
                                            {r.loaded !== false && r.reaches?.length > 0 && <Chip size="small" color="warning" variant="outlined" label="reaches beyond AstroFlow" />}
                                        </Box>
                                    </TableCell>
                                    <TableCell>
                                        <Typography variant="body2">{r.description ?? '—'}</Typography>
                                    </TableCell>
                                    <TableCell sx={{ whiteSpace: 'nowrap' }}>{r.author ?? '—'}</TableCell>
                                    <TableCell sx={{ whiteSpace: 'nowrap', ...mono }}>{r.version ?? '—'}</TableCell>
                                    <TableCell>{k.extra(r)}</TableCell>
                                    <TableCell sx={{ ...mono, wordBreak: 'break-all', minWidth: 220 }}>{r.location}</TableCell>
                                </TableRow>
                            );
                        })}
                    </TableBody>
                </Table>
            </TableContainer>
            <SourceDialog kind={kind} row={viewing} onClose={() => { setViewing(null); load(); }} />
            <ImportDialog kind={kind} open={importing} onClose={() => setImporting(false)} onImported={load} />
        </PanelPage>
    );
}
