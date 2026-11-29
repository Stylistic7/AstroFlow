/**
 * The Options page: the few switches that change how AstroFlow behaves for
 * everyone who opens this instance. Stored on the server (/api/options), so
 * every browser sees the same settings; a change is announced and the page
 * that cares re-reads it.
 */
import { useEffect, useState } from 'react';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import FormControlLabel from '@mui/material/FormControlLabel';
import Switch from '@mui/material/Switch';
import Typography from '@mui/material/Typography';
import { PanelPage, PanelSection, PanelStatus } from './PanelPage.jsx';

const OPTIONS = [
    {
        name: 'show_function_names',
        label: 'Show function names in the progress dropdown',
        help: 'For developers: list what the compute graph is doing by the code names of its tasks instead of in words.',
    },
    {
        name: 'allow_unsafe_code',
        label: 'Load every installed pipeline and finish without asking',
        help: 'By default a file that reaches beyond AstroFlow (runs other programs, reads or writes files on its own, '
            + 'uses the network, loads code dynamically, imports packages AstroFlow does not ship) waits until you allow '
            + 'it on the Pipelines or Finishes page. With this on, everything in your pipelines and finishes folders loads. '
            + 'Takes effect at the next start.',
    },
];

export default function OptionsPanel() {
    const [values, setValues] = useState(null);
    const [error, setError] = useState(null);
    useEffect(() => {
        fetch('/api/options').then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
            .then(setValues).catch((e) => setError(e.message));
    }, []);
    const flip = async (name, checked) => {
        setValues((v) => ({ ...v, [name]: checked }));
        try {
            const r = await fetch('/api/options', {
                method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ [name]: checked }),
            });
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            const fresh = await r.json();
            setValues(fresh);
            window.dispatchEvent(new CustomEvent('astroflow:options', { detail: fresh }));
        } catch (e) {
            setError(e.message);
        }
    };
    if (error) return <PanelStatus title="Options" error={error} />;
    if (!values) return <PanelStatus title="Options">Loading…</PanelStatus>;
    return (
        <PanelPage title="Options" intro="How this AstroFlow behaves, for everyone who opens it. Each switch applies at once unless it says otherwise.">
            <PanelSection title="Switches">
                <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                    {OPTIONS.map((o) => (
                        <Box key={o.name}>
                            <FormControlLabel
                                control={<Switch checked={!!values[o.name]} onChange={(e) => flip(o.name, e.target.checked)} />}
                                label={<Typography variant="body1">{o.label}</Typography>}
                            />
                            <Typography variant="body2" color="text.secondary" sx={{ ml: 6, maxWidth: 720 }}>{o.help}</Typography>
                        </Box>
                    ))}
                </Box>
                {values.allow_unsafe_code && (
                    <Alert severity="warning" sx={{ mt: 2, maxWidth: 760 }}>
                        Every file in your pipelines and finishes folders runs as you, with everything you can reach. Read what you install.
                    </Alert>
                )}
            </PanelSection>
        </PanelPage>
    );
}
