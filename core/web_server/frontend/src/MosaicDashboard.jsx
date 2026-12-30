// MosaicDashboard.jsx — at-a-glance view of a mosaic: what each pipeline
// PRODUCED, and whether it is current. One section per pipeline, showing:
//
//   EVERY FINISH the pipeline lists — composites and single channels alike —
//   each with its build status, deep-linked into the viewer. (A target's
//   page also lists each pipeline's stacked masters; see PipelineSection.)
//
// Data source: `/api/finishes/mosaic/<id>` returns one entry per pipeline,
// each with its finishes in preference order (`absent` = traced but not
// built yet). Finishes are discovered at pipeline-trace time, so user
// pipelines and user-authored finishes surface here automatically.
import React, { useContext, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { Box, Paper, Typography, Divider, Button, Collapse, IconButton } from "@mui/material";
import AccountTreeIcon from "@mui/icons-material/AccountTree";
import DeleteSweepIcon from "@mui/icons-material/DeleteSweep";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";

import AstroFlowContext from "./AstroFlowContext.jsx";
import DiscardResultsDialog from "./DiscardResultsDialog.jsx";
import { buildUrl, buildApiUrl } from "./urls.js";
import { useFinishes } from "./useVersions.js";
import StackThumbnail from "./StackThumbnail.jsx";


// A finish's preview tile: an image (or "not yet built"), its name, an OUT OF
// DATE chip; the whole tile opens `href`. (Masters are StackThumbnails, which
// carry the stack's own filter, subs, hours and exposure widget.)
function Tile({ src, caption, status, href }) {
    const navigate = useNavigate();
    return (
        <Box
            onClick={() => navigate(href)}
            sx={{
                minWidth: 0,
                aspectRatio: '3 / 2',
                borderRadius: 1,
                border: '1px solid',
                borderColor: 'divider',
                overflow: 'hidden',
                position: 'relative',
                // Always clickable — even before it is built, the viewer page
                // is useful for the workflow graph + progress.
                cursor: 'pointer',
                backgroundColor: src ? 'transparent' : 'rgba(255,255,255,0.04)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
            }}
        >
            {src ? (
                <img src={src} alt={caption}
                     style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
            ) : (
                <Typography variant="caption" sx={{ color: 'text.disabled' }}>
                    not yet built
                </Typography>
            )}
            <Box sx={{
                position: 'absolute', bottom: 0, left: 0, right: 0,
                backgroundColor: 'rgba(0,0,0,0.6)',
                color: 'white',
                fontSize: 12,
                px: 1, py: 0.25,
            }}>
                {caption}
            </Box>
            {status === 'out_of_date' && (
                <Box sx={{
                    position: 'absolute', top: 4, right: 4,
                    backgroundColor: 'warning.main',
                    color: 'warning.contrastText',
                    fontSize: 10, fontWeight: 700, letterSpacing: 0.3,
                    px: 0.5, py: 0.25, borderRadius: 0.5, lineHeight: 1.3,
                }}>
                    OUT OF DATE
                </Box>
            )}
        </Box>
    );
}


const tileGrid = {
    display: 'grid', gap: 1.5, width: '100%',
    gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(4, 1fr)' },
};


function GroupTitle({ children }) {
    return (
        <Typography variant="subtitle2" sx={{ color: 'text.secondary', mt: 1, mb: 1 }}>
            {children}
        </Typography>
    );
}


// Whether a section is open is this viewer's choice, remembered per kind of
// page and pipeline. A browser may refuse storage (a private window); then
// the default applies each time.
const sectionKey = (objectType, pipeline) => `pipelineSection:${objectType}:${pipeline}`;

function rememberedOpen(key) {
    try {
        const v = window.localStorage.getItem(key);
        return v === null ? null : v === 'open';
    } catch (e) {
        return null;
    }
}

function rememberOpen(key, open) {
    try { window.localStorage.setItem(key, open ? 'open' : 'closed'); } catch (e) { /* not remembered */ }
}

const plural = (n, word, suffix = 's') => `${n} ${word}${n === 1 ? '' : suffix}`;


// One section per pipeline, in two halves: what the PIPELINE made (a
// target's stacked masters, `pipeline.masters`, each opening the stack viewer
// in this pipeline) and the FINISHES applied to its outputs, each opening the
// finish viewer. No hero image: the full-screen viewer is the one big picture
// (2026-10-17). Exported: TargetPanel and MosaicDashboard both render it; a
// mosaic's pipelines list finishes only.
//
// A pipeline with finishes for this object made something at this page's
// level: its section opens, and its results can be discarded from here. One
// that only stacked the frames on its way to something larger (the All-Sky
// Image, through every stack of a filter) starts collapsed behind a one-line
// summary, and files nothing at this level to discard.
export function PipelineSection({ objectType, objectId, pipeline, hierarchy, masterBadges }) {
    const [discardOpen, setDiscardOpen] = useState(false);
    const own = [{ type: objectType, id: objectId }];
    const pageHierarchy = hierarchy || own;
    const masters = pipeline.masters || [];
    const madeHere = pipeline.finishes.length > 0;
    // In the cart under this pipeline with nothing traced or built yet: the
    // section is here from the start, and its graph can be watched.
    const waiting = !!pipeline.carted && !madeHere && masters.length === 0;
    const key = sectionKey(objectType, pipeline.name);
    const [open, setOpen] = useState(() => rememberedOpen(key) ?? (madeHere || waiting));
    const toggle = () => { rememberOpen(key, !open); setOpen(!open); };
    const summary = [
        masters.length > 0 && plural(masters.length, 'stacked master'),
        madeHere && plural(pipeline.finishes.length, 'finish', 'es'),
    ].filter(Boolean).join(' · ');
    return (
        <Box sx={{ mb: open ? 5 : 2 }}>
            <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
                <IconButton
                    size="small"
                    onClick={toggle}
                    aria-label={open ? 'Collapse' : 'Expand'}
                    aria-expanded={open}
                    sx={{ mr: 0.5, transform: open ? 'none' : 'rotate(-90deg)', transition: 'transform 150ms' }}
                >
                    <ExpandMoreIcon />
                </IconButton>
                <Typography variant="h6" sx={{ color: 'primary.main', cursor: 'pointer' }} onClick={toggle}>
                    <Box component="span" sx={{ color: 'text.secondary', mr: 1 }}>Pipeline:</Box>
                    {pipeline.name}
                </Typography>
                {!open && (
                    <Typography variant="body2" sx={{ color: 'text.secondary', ml: 2 }}>{summary}</Typography>
                )}
                <Box sx={{ flexGrow: 1 }} />
                {(madeHere || pipeline.carted) && (
                    <Button
                        size="small"
                        startIcon={<AccountTreeIcon />}
                        // A pipeline with no finish yet has none to name: the page
                        // moves to its first one when it has (`useValidFinish`).
                        href={`${buildUrl({ hierarchy: pageHierarchy, view: { pipeline: pipeline.name, finish: pipeline.finishes[0]?.name ?? 'Image' } })}?view=graph`}
                    >
                        Graph
                    </Button>
                )}
                {madeHere && (
                    <Button
                        size="small"
                        color="warning"
                        startIcon={<DeleteSweepIcon />}
                        onClick={() => setDiscardOpen(true)}
                    >
                        Discard results…
                    </Button>
                )}
            </Box>
            <Divider sx={{ mb: 1 }} />
            {madeHere && (
                <DiscardResultsDialog
                    objectType={objectType}
                    objectId={objectId}
                    pipeline={pipeline.name}
                    open={discardOpen}
                    onClose={() => setDiscardOpen(false)}
                />
            )}

            {/* mountOnEnter: a collapsed section fetches no thumbnails. */}
            <Collapse in={open} mountOnEnter>
            {waiting && (
                <Typography sx={{ color: 'text.secondary' }}>
                    In the cart, not yet built. Its steps appear in the graph as the pass reaches them.
                </Typography>
            )}
            {masters.length > 0 && (
                <>
                    <GroupTitle>Pipeline outputs · stacked masters</GroupTitle>
                    <Box sx={{ ...tileGrid, mb: 2 }}>
                        {masters.map((m) => {
                            const leaf = [{ type: 'stack', id: m.stack_id }];
                            const view = m.finish && { pipeline: pipeline.name, finish: m.finish };
                            return (
                                <StackThumbnail
                                    key={m.stack_id}
                                    stack_id={m.stack_id}
                                    src={view && m.status !== 'absent'
                                        ? `${buildApiUrl('/tap/thumbnail', leaf, view)}?v=${m.mtime}` : undefined}
                                    status={m.status}
                                    handleClick={() => window.open(
                                        buildUrl({ hierarchy: [...pageHierarchy, ...leaf], view }), '_blank')}
                                >
                                    {masterBadges && masterBadges(m.stack_id)}
                                </StackThumbnail>
                            );
                        })}
                    </Box>
                </>
            )}

            {pipeline.finishes.length > 0 && (
                <>
                    {masters.length > 0 && <GroupTitle>Finishes</GroupTitle>}
                    {/* Every finish this pipeline lists, in preference order. */}
                    <Box sx={tileGrid}>
                        {pipeline.finishes.map((f) => {
                            const view = { pipeline: pipeline.name, finish: f.name };
                            return (
                                <Tile
                                    key={f.name}
                                    src={f.status !== 'absent'
                                        ? `${buildApiUrl('/tap/thumbnail', own, view)}?v=${f.mtime}` : null}
                                    caption={f.name}
                                    status={f.status}
                                    href={buildUrl({ hierarchy: pageHierarchy, view })}
                                />
                            );
                        })}
                    </Box>
                </>
            )}
            </Collapse>
        </Box>
    );
}


// Whose masters are in this mosaic besides ours (foreign stacks, from the
// output folder): credit, nothing more.
function ContributorsLine({ mosaic }) {
    const { targets, stacks } = useContext(AstroFlowContext);
    const names = new Set();
    let anonymous = 0;
    (mosaic.target_ids || []).forEach((tid) => {
        (targets?.[tid]?.stack_ids || []).forEach((sid) => {
            const s = stacks?.[sid];
            if (!s?.foreign) return;
            if (s.observer) names.add(s.observer); else anonymous += 1;
        });
    });
    if (!names.size && !anonymous) return null;
    const list = [...names].sort();
    if (anonymous) list.push(`${anonymous} other${anonymous === 1 ? '' : 's'}`);
    return (
        <Typography variant="body2" sx={{ color: 'text.secondary', ml: 1 }}>
            with masters from {list.join(', ')}
        </Typography>
    );
}


export default function MosaicDashboard() {
    const { mosaic_id } = useParams();
    const { mosaics, computeGraphStatus } = useContext(AstroFlowContext);
    const data = useFinishes("mosaic", mosaic_id, computeGraphStatus);

    const mosaic = mosaics?.[mosaic_id];

    if (!mosaic) {
        return <Typography sx={{ p: 3 }}>Loading…</Typography>;
    }

    const pipelines = data?.pipelines || [];

    return (
        <Paper elevation={2} sx={{
            borderRadius: 0,
            borderTop: "1px solid",
            borderColor: "divider",
            display: 'flex',
            flexDirection: 'column',
            flex: 1,
            minHeight: 0,
            p: 3,
            overflow: 'auto',
        }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 3 }}>
                <Typography variant="h5">
                    {mosaic.name || `Mosaic ${mosaic_id.slice(0, 8)}`}
                </Typography>
                <ContributorsLine mosaic={mosaic} />
            </Box>

            {pipelines.length === 0 ? (
                <Typography sx={{ color: 'text.secondary' }}>
                    No pipeline has processed this mosaic yet. Add it to the cart to build it.
                </Typography>
            ) : (
                pipelines.map((p) => (
                    <PipelineSection
                        key={p.name}
                        objectType="mosaic"
                        objectId={mosaic_id}
                        pipeline={p}
                    />
                ))
            )}
        </Paper>
    );
}
