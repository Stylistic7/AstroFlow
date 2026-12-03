/**
 * The All-Sky Image page: the HEALPix viewer inside the app layout, on the
 * filter the URL names. Route: /sky/library/:pipeline/:finish, where the
 * finish is the filter (H, O, S, ...) whose sky is shown as the map
 * `AstroFlow-<F>` (allsky/maps.py); the breadcrumb pills switch filters
 * and the cart menu adds the skies. `/sky/library` alone lands on the
 * first published filter.
 */
import { useEffect } from 'react';
import { Link as RouterLink, Navigate, useParams } from 'react-router-dom';
import Box from '@mui/material/Box';
import Link from '@mui/material/Link';
import Typography from '@mui/material/Typography';

import HealpixViewer from './HealpixViewer.jsx';
import { useSkies } from '../useVersions.js';

export const SKY_PIPELINE = 'All-Sky Image';

export function skyPath(filter) {
    return `/sky/library/${encodeURIComponent(SKY_PIPELINE)}/${encodeURIComponent(filter)}`;
}

export function SkyRedirect() {
    const skies = useSkies();
    const first = skies.find((s) => s.published) || skies.find((s) => s.carted) || skies.find((s) => s.exists);
    if (!skies.length) return null;
    return <Navigate to={skyPath(first ? first.filter : 'H')} replace />;
}

/** The members the last run left without a master: made again each pass,
 *  kept off the sky until one lands. Each links to its stack's page, where
 *  the failed step is on the graph. */
function LeftOut({ stacks }) {
    if (!stacks || !stacks.length) return null;
    return (
        <Typography variant="body2" sx={{ mt: 2 }}>
            {stacks.length === 1 ? 'One stack is' : `${stacks.length} stacks are`} left off the sky until a master can be made:{' '}
            {stacks.map((m, i) => (
                <span key={m.stack}>
                    {i > 0 && ', '}
                    <Link component={RouterLink} to={`/stack/${m.stack}`}>{m.stack.slice(0, 8)}</Link>
                    {` (${m.op})`}
                </span>
            ))}
        </Typography>
    );
}

export default function AllSkyPage() {
    const { finish } = useParams();
    const skies = useSkies();
    const sky = skies.find((s) => s.filter === finish);
    useEffect(() => { document.title = `All-Sky Image ${finish}`; }, [finish]);
    if (!skies.length) return null;    // before the first answer a viewer would ask for a map that may not exist
    if (sky && !sky.published) {
        return (
            <Box sx={{ p: 4, maxWidth: 640 }}>
                <Typography variant="h6" gutterBottom>All-Sky Image, {finish}</Typography>
                <Typography variant="body1">
                    {sky.carted
                        ? 'Carted: the sky is being built from every master of this filter and appears here once its first pass publishes.'
                        : sky.exists
                            ? 'Not in the cart yet. Add the All-Sky Image with the cart button in the bar above; every eligible master of this filter then goes onto one sky.'
                            : 'The library has no eligible stack of this filter.'}
                </Typography>
                <LeftOut stacks={sky.leftOut} />
            </Box>
        );
    }
    return (
        <Box sx={{ flex: 1, minHeight: 0, display: 'flex' }}>
            <HealpixViewer name={`AstroFlow-${finish}`} embedded />
        </Box>
    );
}
