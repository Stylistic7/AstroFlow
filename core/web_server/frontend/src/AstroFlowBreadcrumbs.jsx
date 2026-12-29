import { useContext, useRef, useState } from 'react';
import { useParams, useLocation, useNavigate } from "react-router-dom";
import { useTheme } from '@mui/material/styles';

import Box from '@mui/material/Box';
import Breadcrumbs from '@mui/material/Breadcrumbs';
import Menu from '@mui/material/Menu';
import MenuItem from '@mui/material/MenuItem';
import LayersIcon from '@mui/icons-material/Layers';
import SquareFootIcon from '@mui/icons-material/SquareFoot';
import AutoAwesomeMosaicIcon from '@mui/icons-material/AutoAwesomeMosaic';
import AutoAwesomeIcon from '@mui/icons-material/AutoAwesome';
import AccountTreeIcon from '@mui/icons-material/AccountTree';
import ColorLensIcon from '@mui/icons-material/ColorLens';
import FilterAltIcon from '@mui/icons-material/FilterAlt';
import PreviewIcon from '@mui/icons-material/Preview';
import Link from '@mui/material/Link';
import PanoramaHorizontalIcon from '@mui/icons-material/PanoramaHorizontal';
import PublicIcon from '@mui/icons-material/Public';
import RuleIcon from '@mui/icons-material/Rule';

import AstroFlowContext from './AstroFlowContext.jsx';
import Chevron from './Chevron.jsx';
import QuarantineToggle from './QuarantineToggle.jsx';
import ShoppingCartMenu from './ShoppingCartMenu.jsx';
import SuggestionBadge from './suggestions/SuggestionBadge.jsx';
import MosaicMembershipToggle from './MosaicMembershipToggle.jsx';
import { useFinishes, useSkies } from './useVersions.js';
import { skyPath } from './sky/AllSkyPage.jsx';
import { filterLabel } from './filters.js';
import { PipelineLabel, useVariants } from './variants.js';
import { PAGE_TOOLS, VIEW_LABELS, usePageView } from './pageView.js';

const ALL_FILTERS = 'All filters';

function capitalizeFirst(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

/**
 * A breadcrumb crumb that opens a dropdown of selectable values.
 *
 * Renders an icon + the currently-active value + a chevron. Clicking
 * the chip opens an MUI Menu listing all options; unavailable ones
 * (not built yet) are dimmed and disabled. Keeps the breadcrumb
 * compact even when there are many options.
 */
function PillCrumb({ icon, options, active, exists, onPick, fontColor, activeColor, formatOption }) {
    const [open, setOpen] = useState(false);
    const anchorRef = useRef(null);
    const label = formatOption ? formatOption : (v) => v;

    return (
        <Box sx={{
            display: 'flex',
            alignItems: 'center',
            marginLeft: '0.5em',
            marginRight: '0.5em',
        }}>
            {icon}
            <Box
                ref={anchorRef}
                onClick={() => setOpen((o) => !o)}
                sx={{
                    color: activeColor,
                    fontWeight: 600,
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.25em',
                    px: '0.4em',
                    py: '0.1em',
                    borderRadius: '4px',
                    '&:hover': { backgroundColor: 'rgba(255,255,255,0.06)' },
                }}
            >
                {label(active)}
                <Chevron open={open} size={14} color={fontColor} />
            </Box>
            <Menu
                anchorEl={anchorRef.current}
                open={open}
                onClose={() => setOpen(false)}
                anchorOrigin={{ vertical: 'bottom', horizontal: 'left' }}
                transformOrigin={{ vertical: 'top', horizontal: 'left' }}
            >
                {options.map((opt) => {
                    const isActive = opt === active;
                    const isAvailable = exists(opt);
                    return (
                        <MenuItem
                            key={opt}
                            selected={isActive}
                            disabled={!isAvailable}
                            onClick={() => {
                                setOpen(false);
                                if (!isActive && isAvailable) onPick(opt);
                            }}
                            sx={{
                                fontWeight: isActive ? 600 : 400,
                                opacity: isAvailable ? 1 : 0.4,
                            }}
                        >
                            {label(opt)}
                        </MenuItem>
                    );
                })}
            </Menu>
        </Box>
    );
}


export default function AstroFlowBreadcrumbs() {
    const { calibrationStacks, stacks, targets, mosaics, computeGraphStatus, shoppingCart } = useContext(AstroFlowContext);

    const params = useParams();
    const variants = useVariants(JSON.stringify(shoppingCart || []));
    const location = useLocation();
    const navigate = useNavigate();
    const theme = useTheme();

    const { pipeline, finish } = params;
    // The All-Sky Image: /sky, or /sky/<pipeline>/<filter>. A peer of the
    // mosaics under the Starmap, its pills are the pipelines that made a sky
    // and the filters; /sky/<name> alone is a named external map, shown
    // without this bar.
    const onSky = /^\/sky(\/[^/]+\/[^/]+)?$/.test(location.pathname);
    const { skies, pipelines: skyPipelines } = useSkies(computeGraphStatus);
    const skyFiltersOf = (name) => skyPipelines.find((p) => p.name === name)?.filters || [];

    const mosaic = mosaics[params.mosaic_id];
    const target = targets[params.target_id];
    const stack = stacks[params.stack_id];
    const calStack = calibrationStacks[params.calibration_stack_id];

    // TODO: Don't hardcode the font color; use the theme.
    const fontColor = "#aaa";

    // Breadcrumb-link URLs intentionally drop the viewer's trailing
    // (pipeline, finish) segments — those describe image-viewer state
    // and shouldn't ride along into deeper crumbs.
    let mosaic_url = "";
    let target_url = "";
    let stack_url = "";
    let cal_stack_url = "";
    if (params.mosaic_id) {
        mosaic_url = `/mosaic/${params.mosaic_id}`;
        target_url = mosaic_url;
        stack_url = mosaic_url;
        cal_stack_url = mosaic_url;
    }
    if (params.target_id) {
        target_url += `/target/${params.target_id}`;
        stack_url += `/target/${params.target_id}`;
        cal_stack_url += `/target/${params.target_id}`;
    }
    if (params.stack_id) {
        stack_url += `/stack/${params.stack_id}`;
        cal_stack_url += `/stack/${params.stack_id}`;
    }
    if (params.calibration_stack_id) {
        cal_stack_url += `/calibration_stack/${params.calibration_stack_id}`;
    }

    // The DEEPEST object the URL names is the one being viewed, and its
    // finish list drives the pill crumbs: a calibration stack under a
    // stack, a stack under a target, a target under a mosaic, the mosaic
    // itself. Every one of them renders an image and resolves by its own
    // (type, id).
    let viewerObjectType = null;
    let viewerObjectId = null;
    let viewerPathPrefix = "";
    if (params.calibration_stack_id) {
        viewerObjectType = "calibration_stack";
        viewerObjectId = params.calibration_stack_id;
        viewerPathPrefix = cal_stack_url;
    } else if (params.stack_id) {
        viewerObjectType = "stack";
        viewerObjectId = params.stack_id;
        viewerPathPrefix = stack_url;
    } else if (params.target_id) {
        viewerObjectType = "target";
        viewerObjectId = params.target_id;
        viewerPathPrefix = target_url;
    } else if (params.mosaic_id) {
        viewerObjectType = "mosaic";
        viewerObjectId = params.mosaic_id;
        viewerPathPrefix = mosaic_url;
    }

    const finishesData = useFinishes(
        onSky ? null : viewerObjectType, viewerObjectId, computeGraphStatus,
    ) || { pipelines: [] };  // null until the first fetch lands
    // The pipeline pill offers what this OBJECT has: the pipelines whose
    // trace produced a finish for it (the same list the finish pill and the
    // viewer read), not the registry of everything the cart could queue.
    const implementations = finishesData.pipelines.map((p) => p.name);

    // Finishes the current pipeline lists, in preference order. One that is
    // traced but not built yet (`absent`) stays in the menu, dimmed.
    const currentFinishes = finishesData.pipelines.find(
        (p) => p.name === pipeline,
    )?.finishes || [];
    const finishNames = currentFinishes.map((f) => f.name);
    // On a stack page under a target the pill also offers the SIBLING
    // stacks' roles: each stack has exactly one filter, so picking another
    // channel means navigating to a different stack_id.
    const siblingRoles = viewerObjectType === "stack" && target
        ? target.stack_ids.map((sid) => stacks[sid]?.role).filter(Boolean)
        : [];
    const finishOptions = onSky
        ? skies.filter((s) => s.exists).map((s) => s.filter)
        : [...new Set([...finishNames, ...siblingRoles])];
    const finishExists = (f) => (onSky
        ? !!skyFiltersOf(pipeline).find((x) => x.filter === f)?.published
        : currentFinishes.find((x) => x.name === f)?.status !== 'absent');
    // The sky's pipeline pill offers the pipelines the sky is carted under or
    // that published it; one with no sky published yet is dimmed.
    const skyPipelineOptions = skyPipelines
        .filter((p) => p.carted || p.filters.some((f) => f.published))
        .map((p) => p.name);
    const skyPipelineExists = (name) => skyFiltersOf(name).some((f) => f.published);

    // The view pill: what the page shows of the object. A mosaic or a
    // target under a pipeline has its image and its workflow graph; a stack
    // has its runs too, and a graph only as part of a target's or a
    // mosaic's (a bare stack names no cart entry).
    const views = onSky ? ['image']
        : (viewerObjectType === 'mosaic' || viewerObjectType === 'target') && pipeline ? ['image', 'graph']
        : viewerObjectType === 'stack' ? ['image', 'runs', ...(pipeline && params.target_id ? ['graph'] : [])]
        : ['image'];
    const [view, setView] = usePageView(views);
    // A graph is cut by filter, not by finish: a single-channel finish is
    // named by its filter, so in the graph view the last pill offers those
    // and the whole graph.
    const role = currentFinishes.find((f) => f.name === finish)?.role ?? null;
    const filterFinishes = currentFinishes.filter((f) => f.role).map((f) => f.name);
    const wholeGraphFinish = currentFinishes.find((f) => !f.role)?.name;
    const graphFilters = wholeGraphFinish ? [ALL_FILTERS, ...filterFinishes] : [];

    // Keep the current finish IF the new pipeline lists it; else land on
    // that pipeline's first (preferred) finish, so a pipeline switch never
    // names a finish the target pipeline never built. The view rides along.
    const goToPipeline = (nextPipeline) => {
        if (onSky) {
            const published = skyFiltersOf(nextPipeline).filter((f) => f.published).map((f) => f.filter);
            navigate(skyPath(nextPipeline, published.includes(finish) ? finish : (published[0] || finish)));
            return;
        }
        const next = finishesData.pipelines.find((p) => p.name === nextPipeline);
        const names = (next?.finishes || []).map((f) => f.name);
        const f = names.includes(finish) ? finish : names[0];
        if (!f) return;
        navigate(`${viewerPathPrefix}/${encodeURIComponent(nextPipeline)}/${encodeURIComponent(f)}${location.search}`);
    };
    const goToFinish = (f) => {
        if (onSky) {
            navigate(skyPath(pipeline, f));
            return;
        }
        if (finishNames.includes(f)) {
            navigate(`${viewerPathPrefix}/${encodeURIComponent(pipeline)}/${encodeURIComponent(f)}${location.search}`);
            return;
        }
        const siblingId = target?.stack_ids?.find((sid) => stacks[sid]?.role === f);
        if (!siblingId) return;
        const prefix = params.mosaic_id
            ? `/mosaic/${params.mosaic_id}/target/${params.target_id}/stack/${siblingId}`
            : `/target/${params.target_id}/stack/${siblingId}`;
        navigate(`${prefix}/${encodeURIComponent(pipeline)}/${encodeURIComponent(f)}${location.search}`);
    };

    // Determine the deepest (most specific) object for the quarantine toggle.
    let pageObjectType = null;
    let pageObjectId = null;
    if (params.calibration_stack_id && calStack) {
        pageObjectType = "stack";
        pageObjectId = params.calibration_stack_id;
    } else if (params.stack_id && stack) {
        pageObjectType = "stack";
        pageObjectId = params.stack_id;
    } else if (params.target_id && target) {
        pageObjectType = "target";
        pageObjectId = params.target_id;
    } else if (params.mosaic_id && mosaic) {
        pageObjectType = "mosaic";
        pageObjectId = params.mosaic_id;
    } else if (onSky || location.pathname === "/") {
        // The Starmap shows the whole library, and the All-Sky Image is the
        // whole library on one sky: its cart menu lives on both pages.
        pageObjectType = "sky";
        pageObjectId = "sky";
    }

    return (
        <Box sx={{
            display: 'flex',
            alignItems: 'center',
            backgroundColor: theme.palette.background.default,
            pr: 1,
        }}>
            <Breadcrumbs aria-label="breadcrumb" sx={{
                padding: "12px",
                flex: 1,
            }}>
                <Link
                    href="/"
                    underline="hover"
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        color: location.pathname === "/" ? theme.palette.text.primary : fontColor,
                        marginLeft: '0.5em',
                        marginRight: '0.5em',
                    }}
                    style={{ pointerEvents: "auto" }}
                    color="inherit"
                >
                    <PanoramaHorizontalIcon sx={{ marginRight: '0.5em' }} />
                    Starmap
                </Link>
                {onSky && <Link
                    href="/sky"
                    underline="hover"
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        color: fontColor,
                        marginLeft: '0.5em',
                        marginRight: '0.5em',
                    }}
                    style={{ pointerEvents: "auto" }}
                    color="inherit"
                >
                    <PublicIcon sx={{ marginRight: '0.5em' }} />
                    All-Sky Image
                </Link>}
                {params.items && <Link
                    href={location.pathname}
                    underline="hover"
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        color: fontColor,
                        marginLeft: '0.5em',
                        marginRight: '0.5em',
                    }}
                    style={{ pointerEvents: "auto" }}
                    color="inherit"
                >
                    <RuleIcon sx={{ marginRight: '0.5em' }} />
                    Disambiguation
                </Link>}
                {params.mosaic_id && <Link
                    href={mosaic_url}
                    underline="hover"
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        color: fontColor,
                        marginLeft: '0.5em',
                        marginRight: '0.5em',
                    }}
                    style={{ pointerEvents: "auto" }}
                    color="inherit"
                >
                    <AutoAwesomeMosaicIcon sx={{ marginRight: '0.5em' }} />
                    Mosaic "{mosaic.name}"
                </Link>}
                {params.target_id && <Link
                    href={target_url}
                    underline="hover"
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        color: fontColor,
                        marginLeft: '0.5em',
                        marginRight: '0.5em',
                    }}
                    style={{ pointerEvents: "auto" }}
                    color="inherit"
                >
                    <AutoAwesomeIcon sx={{ marginRight: '0.5em' }} />
                    Target "{target.name}"
                </Link>}
                {params.stack_id && <Link
                    href={stack_url}
                    underline="hover"
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        color: fontColor,
                        marginLeft: '0.5em',
                        marginRight: '0.5em',
                    }}
                    style={{ pointerEvents: "auto" }}
                    color="inherit"
                >
                    <LayersIcon sx={{ marginRight: '0.5em' }} />
                    Stack "{stack.name}"
                </Link>}
                {params.calibration_stack_id && <Link
                    href={cal_stack_url}
                    underline="hover"
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        color: fontColor,
                        marginLeft: '0.5em',
                        marginRight: '0.5em',
                    }}
                    style={{ pointerEvents: "auto" }}
                    color="inherit"
                >
                    <SquareFootIcon sx={{ marginRight: '0.5em' }} />
                    {capitalizeFirst(calStack.image_type)} calibration stack
                </Link>}
                {/* Pipeline pill — switches which pipeline's finish is
                    displayed, carrying the current finish across when the
                    next pipeline lists it. */}
                {pipeline && (
                    <PillCrumb
                        icon={<AccountTreeIcon sx={{ marginRight: '0.5em' }} />}
                        options={onSky ? skyPipelineOptions : implementations}
                        active={pipeline}
                        exists={onSky ? skyPipelineExists : () => true}
                        onPick={goToPipeline}
                        fontColor={fontColor}
                        activeColor={theme.palette.text.primary}
                        formatOption={(name) => <PipelineLabel name={name} variants={variants} inline />}
                    />
                )}
                {/* View pill: the object's image, its workflow graph, or a
                    stack's runs. One option is no choice, so no pill. */}
                {views.length > 1 && (
                    <PillCrumb
                        icon={<PreviewIcon sx={{ marginRight: '0.5em' }} />}
                        options={views}
                        active={view}
                        exists={() => true}
                        onPick={setView}
                        fontColor={fontColor}
                        activeColor={theme.palette.text.primary}
                        formatOption={(v) => VIEW_LABELS[v]}
                    />
                )}
                {/* In the graph view, the filter the graph is cut to. */}
                {finish && view === 'graph' && graphFilters.length > 1 && (
                    <PillCrumb
                        icon={<FilterAltIcon sx={{ marginRight: '0.5em' }} />}
                        options={graphFilters}
                        active={role ? finish : ALL_FILTERS}
                        exists={() => true}
                        onPick={(f) => goToFinish(f === ALL_FILTERS ? wholeGraphFinish : f)}
                        fontColor={fontColor}
                        activeColor={theme.palette.text.primary}
                        formatOption={(f) => (f === ALL_FILTERS ? f : filterLabel(f))}
                    />
                )}
                {/* Finish pill — the display recipe the viewer composes
                    live. Single-channel finishes are named by filter role
                    and labelled like filters; composites show as-is. */}
                {finish && view === 'image' && (
                    <PillCrumb
                        icon={<ColorLensIcon sx={{ marginRight: '0.5em' }} />}
                        options={finishOptions}
                        active={finish}
                        exists={finishExists}
                        onPick={goToFinish}
                        fontColor={fontColor}
                        activeColor={theme.palette.text.primary}
                        formatOption={filterLabel}
                    />
                )}
            </Breadcrumbs>
            {/* The page's object's actions, once, on this row: every page
                about a stack, target or mosaic gets the same set, and no
                page body repeats them. */}
            {/* The page's own tools (`pageView.PageTools`): an image's
                overlays, HDR and exports, while the image is what is shown. */}
            <Box id={PAGE_TOOLS} sx={{ display: 'flex', alignItems: 'center', gap: 1, mr: 1 }} />
            {pageObjectType && (<>
                <ShoppingCartMenu objectType={pageObjectType} objectId={pageObjectId} />
                {pageObjectType !== "sky" && (<>
                    <QuarantineToggle objectType={pageObjectType} objectId={pageObjectId} />
                    {pageObjectType === "target" && <MosaicMembershipToggle targetId={pageObjectId} />}
                    {pageObjectType !== "stack" && (<>
                        <SuggestionBadge objectType={pageObjectType} objectId={pageObjectId} />
                    </>)}
                </>)}
            </>)}
        </Box>
    );
}
