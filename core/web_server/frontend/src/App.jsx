import { useState, useEffect, useMemo, useCallback } from 'react';
import Box from '@mui/material/Box';
import Starmap from "./Starmap.jsx";
import TargetPanel from "./TargetPanel.jsx";
import DisambiguationPanel from "./DisambiguationPanel.jsx";
import RecentPanel from "./RecentPanel.jsx";
import RegistryPanel from "./RegistryPanel.jsx";
import OptionsPanel from './OptionsPanel.jsx';
import { ThemeProvider } from '@mui/material/styles';
import { StyledEngineProvider } from '@mui/material/styles';
import darkTheme from './theme.js';
import CssBaseline from '@mui/material/CssBaseline';
import './App.css';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import AstroFlowContext from './AstroFlowContext.jsx';
import TileViewerV2 from './tile_viewer/TileViewerV2.jsx';
import HealpixViewer from './sky/HealpixViewer.jsx';
import AllSkyPage, { SkyRedirect } from './sky/AllSkyPage.jsx';
import StackViewer from './StackViewer.jsx';
import MosaicViewer from './MosaicViewer.jsx';
import MosaicDashboard from './MosaicDashboard.jsx';
import AppLayout from './AppLayout.jsx';
import PerformanceExplorer from './PerformanceExplorer.jsx';

import { FolderProvider } from './FolderContext';
import constellationPolylines from './constellationPolylines.json';
import PlannerPanel from './planner/PlannerPanel.jsx';
import DustCorrectionPanel from './DustCorrectionPanel.jsx';
import SitesPanel from './SitesPanel.jsx';
import StoragePanel, { RequireFolders } from './StoragePanel.jsx';
import ToolsPanel from './ToolsPanel.jsx';
import SkyFlatsPanel from './SkyFlatsPanel.jsx';

// Pieces of the object pages' addresses.
const STACK = '/stack/:stack_id';
const CALIBRATION = '/calibration_stack/:calibration_stack_id';
const TARGET = '/target/:target_id';
const MOSAIC = '/mosaic/:mosaic_id';
const VIEW = '/:pipeline/:finish';

// The object pages: [address, the page there, the page at address + VIEW,
// which shows one finish of one pipeline]. A stack is reached on its own,
// through its target, or through its target's mosaic. A target's view uses
// the viewer mosaics use: the colour tail gives targets the same deliverables.
const OBJECT_PAGES = [
  [STACK, StackViewer, StackViewer],
  [STACK + CALIBRATION, StackViewer, StackViewer],
  [CALIBRATION, StackViewer, StackViewer],
  [TARGET, TargetPanel, MosaicViewer],
  [TARGET + STACK, StackViewer, StackViewer],
  [TARGET + STACK + CALIBRATION, StackViewer, StackViewer],
  [MOSAIC, MosaicDashboard, MosaicViewer],
  [MOSAIC + TARGET, TargetPanel, MosaicViewer],
  [MOSAIC + TARGET + STACK, StackViewer, StackViewer],
  [MOSAIC + TARGET + STACK + CALIBRATION, StackViewer, StackViewer],
];

// The route of a page inside the app's frame. A page that shows the library
// passes `ready`, and stays blank until the library has loaded.
const page = (path, content, ready = true) => (
  <Route key={path} path={path} element={ready && <AppLayout>{content}</AppLayout>} />
);

function App() {
  const [dataIsAvailable, setDataIsAvailable] = useState(false);

  const [stacks, setStacks] = useState({});
  const [calibrationStacks, setCalibrationStacks] = useState({});
  const [targets, setTargets] = useState({});
  const [mosaics, setMosaics] = useState({});
  const [shoppingCart, setShoppingCart] = useState([]);
  const [plannerStars, setPlannerStars] = useState([]);    // [type, id] cart entries shot and processed first
  const [catalogEntries, setCatalogEntries] = useState([]);
  const [computeGraphStatus, setComputeGraphStatus] = useState({});
  const [rayStatus, setRayStatus] = useState({});
  const [asiairDevices, setAsiairDevices] = useState({ rigs: [], summary: { total: 0, active: 0 } });
  const [decisionOverrides, setDecisionOverrides] = useState([]);
  const [quarantined, setQuarantined] = useState({});
  // Stack ids that are night-sky flat sources NOW: promoted by hand, or shot
  // as SkyFlat panes and not demoted (`GET /api/sky_flat_sources`).
  const [skyFlatSources, setSkyFlatSources] = useState([]);
  const [observingPlan, setObservingPlan] = useState({ entries: [] });
  const [sseConnected, setSseConnected] = useState(false);
  const [showQuarantined, setShowQuarantined] = useState(
    () => localStorage.getItem('astroflow_showQuarantined') !== 'false'
  );
  const [showForeign, setShowForeign] = useState(
    () => localStorage.getItem('astroflow_showForeign') !== 'false'
  );

  // Lifted out of the SSE useEffect so the AstroFlowContext provider
  // can expose `refreshAsiairDevices` to the panel — the panel calls
  // it after a successful PATCH to repaint immediately without
  // waiting for the SSE round-trip.
  const refreshAsiairDevices = useCallback(async () => {
    try {
      const s = await fetch('/api/asiair/devices').then(r => r.json());
      setAsiairDevices(s);
    } catch (e) { console.warn(e); }
  }, []);

  // Likewise for decisions: a toggle calls it after saving one.
  const refreshDecisions = useCallback(async () => {
    try {
      const d = await fetch('/api/decision_overrides').then(r => r.json());
      setDecisionOverrides(d.overrides || []);
      setQuarantined(d.quarantined || {});
      setSkyFlatSources(await fetch('/api/sky_flat_sources').then(r => r.json()));
    } catch (e) { console.warn(e); }
  }, []);

  useEffect(() => {
    const loadObjectData = async () => {
      // Every fetch is individually guarded: one failing endpoint must
      // degrade ONE panel, never blank the whole UI. (A leftover fetch of
      // a removed endpoint once rejected this entire Promise.all and
      // emptied the starmap + cart despite a fully healthy backend.)
      const guarded = (url, fallback) =>
        fetch(url).then(r => r.ok ? r.json() : fallback).catch(() => fallback);
      const [s, c, t, m, cart, catalog, stars] = await Promise.all([
        guarded('/api/stacks', {}),
        guarded('/api/calibration_stacks', {}),
        guarded('/api/targets', {}),
        guarded('/api/mosaics', {}),
        guarded('/api/shopping_cart', []),
        guarded('/api/catalog/entries', []),
        guarded('/api/planner/stars', []),
      ]);

      setStacks(s);
      setCalibrationStacks(c);
      setTargets(t);
      setMosaics(m);
      setShoppingCart(cart);
      setPlannerStars(stars);
      setCatalogEntries(catalog);

      setDataIsAvailable(true);
    };

    loadObjectData();

    // Polled on every SSE tick. A refused fetch (the browser's in-flight
    // budget during a zoom burst, a proxy hiccup) keeps the last value; it
    // must never surface as an unhandled rejection, which is a full-page
    // error overlay in the dev server (2026-10-01).
    const loadComputeGraphStatus = async () => {
      try {
        const s = await fetch('/api/compute_graph/status').then(r => r.json());
        setComputeGraphStatus(s);
      } catch (e) { console.warn(e); }
    };

    const loadRayStatus = async () => {
      try {
        const s = await fetch('/api/ray/status').then(r => r.json());
        setRayStatus(s);
      } catch (e) { console.warn(e); }
    };

    loadComputeGraphStatus();
    loadRayStatus();
    refreshAsiairDevices();
    refreshDecisions();

    const stream_url = `${window.location.protocol}//${window.location.hostname}:8001/stream`;
    const HEARTBEAT_TIMEOUT_MS = 45000;
    let sse = null;
    let reconnectTimer = null;
    let heartbeatTimer = null;
    let destroyed = false;

    const resetHeartbeatTimer = () => {
      clearTimeout(heartbeatTimer);
      setSseConnected(true);
      heartbeatTimer = setTimeout(() => {
        // No message (including heartbeat) received for 15s — assume dead.
        setSseConnected(false);
        if (sse) { sse.close(); sse = null; }
        reconnectTimer = setTimeout(connect, 3000);
      }, HEARTBEAT_TIMEOUT_MS);
    };

    const connect = () => {
      if (destroyed) return;
      sse = new window.EventSource(stream_url);

      sse.onopen = () => resetHeartbeatTimer();

      // Any event (including heartbeat) resets the dead-man timer.
      const onAnyEvent = () => resetHeartbeatTimer();

      // Pages that keep their own copy of something (the Folders page)
      // hear of it through the window event.
      const reload = () => {
        onAnyEvent(); loadObjectData(); refreshDecisions();
        window.dispatchEvent(new Event('astroflow:reload'));
      };
      sse.onmessage = reload;
      sse.addEventListener("reload_data", reload);
      sse.addEventListener("compute_graph_status", e => { onAnyEvent(); loadComputeGraphStatus(); });
      sse.addEventListener("ray_status", e => { onAnyEvent(); loadRayStatus(); });
      sse.addEventListener("asiair_devices", e => { onAnyEvent(); refreshAsiairDevices(); });
      sse.addEventListener("heartbeat", onAnyEvent);

      sse.onerror = () => {
        setSseConnected(false);
        sse.close();
        sse = null;
        clearTimeout(heartbeatTimer);
        reconnectTimer = setTimeout(connect, 3000);
      };
    };

    connect();

    return () => {
      destroyed = true;
      clearTimeout(reconnectTimer);
      clearTimeout(heartbeatTimer);
      if (sse) sse.close();
    };
  }, [refreshAsiairDevices, refreshDecisions]);

  // TODO: Breadcrumbs should preserve the path the user took to get here,
  // but with some normalization. One example: if the user clicks on a mosaic,
  // and then on a panel, the breadcrumb should reflect that path.
  //
  // This could maybe be implemented with "complex but normalized" routes like
  // /mosaic/:mosaic_id/target/:target_id/stack/:stack_id.

  const toggleShowQuarantined = useCallback(() => {
    setShowQuarantined(prev => {
      const next = !prev;
      localStorage.setItem('astroflow_showQuarantined', String(next));
      return next;
    });
  }, []);

  // Effective quarantine is the server's call (decisions/quarantine.py):
  // a key of the object's own, or every child's — run → stack → target →
  // mosaic. The same rule processing uses, so what is dimmed here is what
  // the pipelines leave out.
  const quarantinedSet = useMemo(() => {
    const set = new Set();
    for (const [objectType, ids] of Object.entries(quarantined)) {
      for (const id of ids) set.add(`${objectType}:${id}`);
    }
    return set;
  }, [quarantined]);

  const isQuarantined = useCallback(
    (objectType, objectId) => quarantinedSet.has(`${objectType}:${objectId}`),
    [quarantinedSet]
  );

  // The user's own keys, not what they imply.
  const quarantineCount = decisionOverrides.filter(
    ({ key, choice }) => key.decision_type === "quarantine" && choice === "exclude"
  ).length;

  const toggleShowForeign = useCallback(() => {
    setShowForeign(prev => {
      const next = !prev;
      localStorage.setItem('astroflow_showForeign', String(next));
      return next;
    });
  }, []);

  // Other people's masters (in the output folder) and everything made from
  // them: a target with any foreign stack, a mosaic with any such target.
  const isForeign = useCallback(
    (objectType, objectId) => {
      const target = (id) => (targets[id]?.stack_ids || []).some(sid => stacks[sid]?.foreign);
      if (objectType === "stack") return Boolean(stacks[objectId]?.foreign);
      if (objectType === "target") return target(objectId);
      if (objectType === "mosaic") return (mosaics[objectId]?.target_ids || []).some(target);
      return false;
    },
    [stacks, targets, mosaics]
  );

  const foreignCount = useMemo(
    () => Object.values(stacks).filter(s => s.foreign).length, [stacks]);

  // Targets the user keeps out of every mosaic (decision "mosaic_membership").
  const standaloneTargets = useMemo(() => new Set(
    decisionOverrides
      .filter(({ key, choice }) => key.decision_type === "mosaic_membership" && choice === "standalone")
      .map(({ key }) => key.subject_id)
  ), [decisionOverrides]);

  const skyFlatSourceSet = useMemo(() => new Set(skyFlatSources), [skyFlatSources]);

  const isSkyFlatSource = useCallback(
    (stackId) => skyFlatSourceSet.has(stackId), [skyFlatSourceSet]
  );

  const refreshObservingPlan = useCallback(async () => {
    try {
      const p = await fetch('/api/observing_plan').then(r => r.json());
      setObservingPlan(p);
    } catch (e) { console.warn(e); }
  }, []);

  useEffect(() => { refreshObservingPlan(); }, [refreshObservingPlan]);

  return (
    <ThemeProvider theme={darkTheme}>
      <StyledEngineProvider injectFirst>
        <AstroFlowContext.Provider
          value={{
            constellationPolylines,
            stacks,
            calibrationStacks,
            targets,
            mosaics,
            catalogEntries,
            shoppingCart,
            plannerStars,
            computeGraphStatus,
            rayStatus,
            asiairDevices,
            refreshAsiairDevices,
            isQuarantined,
            standaloneTargets,
            isSkyFlatSource,
            showQuarantined,
            toggleShowQuarantined,
            quarantineCount,
            isForeign,
            showForeign,
            toggleShowForeign,
            foreignCount,
            refreshDecisions,
            observingPlan,
            refreshObservingPlan,
            sseConnected,
          }}
        >
          <FolderProvider>
            <CssBaseline />
            <Router>
              <Routes>
                {page('/', <RequireFolders><Starmap /></RequireFolders>)}
                {OBJECT_PAGES.flatMap(([path, Page, View]) => [
                  page(path, <Page />, dataIsAvailable),
                  page(path + VIEW, <View />, dataIsAvailable),
                ])}
                {page('/disambiguation/', <DisambiguationPanel />, dataIsAvailable)}
                {page('/disambiguation/:items', <DisambiguationPanel />, dataIsAvailable)}
                {page('/recent', <RecentPanel />, dataIsAvailable)}
                <Route path="/tile_viewer/:objectType/:imageHash" element={
                  <Box sx={{ width: '100vw', height: '100vh' }}>
                    <TileViewerV2 />
                  </Box>
                } />
                {page('/sky', <SkyRedirect />)}
                {page('/sky/:pipeline/:finish', <AllSkyPage />)}
                <Route path="/sky/:name" element={<HealpixViewer />} />
                {page('/pipelines', <RegistryPanel key="pipelines" kind="pipelines" />)}
                {page('/finishes', <RegistryPanel key="finishes" kind="finishes" />)}
                {page('/options', <OptionsPanel />)}
                {page('/planner', <PlannerPanel />)}
                {page('/dust-correction', <DustCorrectionPanel />)}
                {page('/sites', <SitesPanel />)}
                {page('/folders', <StoragePanel />)}
                {page('/tools', <ToolsPanel />)}
                {page('/sky-flats', <SkyFlatsPanel />)}
                {page('/performance', <PerformanceExplorer />)}
              </Routes>
            </Router>
          </FolderProvider>
        </AstroFlowContext.Provider>
      </StyledEngineProvider>
    </ThemeProvider>
  );
}

export default App;
