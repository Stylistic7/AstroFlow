/**
 * The All-Sky Image page: the HEALPix viewer inside the app layout, on the
 * sky one pipeline made for one filter. Route: /sky/:pipeline/:finish, the
 * finish being the filter (H, O, S, ...), shown as the map
 * `AstroFlow-<pipeline slug>-<F>` (allsky/maps.py). The breadcrumb pills
 * switch pipelines and filters; the cart menu on the Starmap adds the sky
 * under a pipeline, and the cart panel leads here. `/sky` alone lands on
 * the first published sky, else the first carted one.
 */
import { useEffect } from 'react';
import { Link as RouterLink, Navigate, useParams } from 'react-router-dom';
import Box from '@mui/material/Box';
import Link from '@mui/material/Link';
import Typography from '@mui/material/Typography';

import HealpixViewer from './HealpixViewer.jsx';
import { useSkies } from '../useVersions.js';

export function skyPath(pipeline, filter) {
    return `/sky/${encodeURIComponent(pipeline)}/${encodeURIComponent(filter)}`;
}

/** The (pipeline, filter) a visitor to `/sky` should see: the first
 *  published sky, else the first carted one; null when nothing is carted. */
export function firstSky(pipelines) {
    for (const test of [(f) => f.published, (f) => f.carted]) {
        for (const p of pipelines) {
            const f = p.filters.find(test);
            if (f) return { pipeline: p.name, filter: f.filter };
        }
    }
    return null;
}

export function SkyRedirect() {
    const { pipelines, loaded } = useSkies();
    if (!loaded) return null;
    const first = firstSky(pipelines);
    if (first) return <Navigate to={skyPath(first.pipeline, first.filter)} replace />;
    return (
        <Box sx={{ p: 4, maxWidth: 640 }}>
            <Typography variant="h6" gutterBottom>All-Sky Image</Typography>
            <Typography variant="body1">
                Not in the cart. On the Starmap, the cart button adds the All-Sky Image under a
                pipeline: every eligible master in the library then goes onto one sky per filter,
                made by that pipeline.
            </Typography>
        </Box>
    );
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
    const { pipeline, finish } = useParams();
    const { skies, pipelines, loaded } = useSkies();
    const entry = pipelines.find((p) => p.name === pipeline)?.filters.find((f) => f.filter === finish);
    useEffect(() => { document.title = `All-Sky Image ${finish}`; }, [finish]);
    if (!loaded) return null;    // before the first answer a viewer would ask for a map that may not exist
    if (!entry || !entry.published) {
        const exists = skies.find((s) => s.filter === finish)?.exists;
        return (
            <Box sx={{ p: 4, maxWidth: 640 }}>
                <Typography variant="h6" gutterBottom>All-Sky Image, {finish}</Typography>
                <Typography variant="body1">
                    {!entry
                        ? `No pipeline named "${pipeline}" offers the All-Sky Image.`
                        : entry.carted
                            ? `Carted: the sky is being built by ${pipeline} from every master of this filter and appears here once its first pass publishes.`
                            : exists
                                ? 'Not in the cart under this pipeline. On the Starmap, the cart button adds the All-Sky Image under a pipeline.'
                                : 'The library has no eligible stack of this filter.'}
                </Typography>
                <LeftOut stacks={entry?.leftOut} />
            </Box>
        );
    }
    return (
        <Box sx={{ flex: 1, minHeight: 0, display: 'flex' }}>
            <HealpixViewer name={entry.name} embedded />
        </Box>
    );
}
