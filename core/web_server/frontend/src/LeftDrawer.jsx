// The hamburger menu, and the app's one place to say what still needs doing.
// `GET /api/readiness` (on load, then every 30 s) grades the Folders and
// Third-Party Tools entries — "blocker" when nothing can run, "warning" when
// something is degraded — and a flagged entry carries a badge whose tooltip is
// the action, one sentence per problem. A blocker opens the drawer by itself
// on every page load until it is fixed; while the drawer is closed, the menu
// button shows a dot in the worst level's colour.
import { useEffect, useRef, useState } from 'react';
import { useNavigate } from "react-router-dom";
import Badge from '@mui/material/Badge';
import Box from '@mui/material/Box';
import Drawer from '@mui/material/Drawer';
import List from '@mui/material/List';
import ListItem from '@mui/material/ListItem';
import ListItemButton from '@mui/material/ListItemButton';
import ListItemIcon from '@mui/material/ListItemIcon';
import ListItemText from '@mui/material/ListItemText';
import IconButton from '@mui/material/IconButton';
import Tooltip from '@mui/material/Tooltip';
import MenuIcon from '@mui/icons-material/Menu';
import ScheduleIcon from '@mui/icons-material/Schedule';
import NightsStayIcon from '@mui/icons-material/NightsStay';
import AccountTreeIcon from '@mui/icons-material/AccountTree';
import PaletteIcon from '@mui/icons-material/Palette';
import CameraAltIcon from '@mui/icons-material/CameraAlt';
import BlurOnIcon from '@mui/icons-material/BlurOn';
import PlaceIcon from '@mui/icons-material/Place';
import FolderIcon from '@mui/icons-material/Folder';
import BuildIcon from '@mui/icons-material/Build';
import TuneIcon from '@mui/icons-material/Tune';
import Divider from '@mui/material/Divider';

const POLL_MS = 30000;
const SEVERITY = { ok: 0, unknown: 0, warning: 1, blocker: 2 };
const COLOR = { warning: 'warning', blocker: 'error' };

// The readiness of each flagged entry, or null before the first answer (and
// while the head is still starting: a 503 is "not yet", not "wrong").
export function useReadiness() {
  const [readiness, setReadiness] = useState(null);
  useEffect(() => {
    let timer = null;
    let stopped = false;
    const poll = async () => {
      try {
        const r = await fetch('/api/readiness');
        if (!stopped) setReadiness(r.ok ? await r.json() : null);
      } catch (e) {
        if (!stopped) setReadiness(null);
      }
      if (!stopped) timer = setTimeout(poll, POLL_MS);
    };
    poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, []);
  return readiness;
}

const flagged = (entry) => entry && SEVERITY[entry.level] > 0;

function Flag({ entry, children }) {
  if (!flagged(entry)) return children;
  return (
    <Badge variant="dot" color={COLOR[entry.level]} overlap="circular">
      {children}
    </Badge>
  );
}

// The tooltip is the action: one line per problem, so the badge never sends
// anyone hunting for what it means.
function Entry({ icon, label, to, entry, navigate }) {
  const button = (
    <ListItemButton onClick={() => navigate(to)}>
      <ListItemIcon><Flag entry={entry}>{icon}</Flag></ListItemIcon>
      <ListItemText primary={label} />
    </ListItemButton>
  );
  if (!flagged(entry)) return <ListItem disablePadding>{button}</ListItem>;
  return (
    <ListItem disablePadding>
      <Tooltip placement="right" title={
        <Box component="ul" sx={{ m: 0, pl: 2 }}>
          {entry.items.map((text) => <li key={text}>{text}</li>)}
        </Box>
      }>
        {button}
      </Tooltip>
    </ListItem>
  );
}

export default function LeftDrawer() {
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const readiness = useReadiness();
  const openedForBlocker = useRef(false);

  const worst = ['folders', 'tools']
    .map((k) => readiness?.[k]?.level || 'ok')
    .reduce((a, b) => (SEVERITY[b] > SEVERITY[a] ? b : a), 'ok');

  // Once per page load: a blocker shows the menu without being asked.
  useEffect(() => {
    if (worst === 'blocker' && !openedForBlocker.current) {
      openedForBlocker.current = true;
      setOpen(true);
    }
  }, [worst]);

  const toggleDrawer = (newOpen) => (event) => {
    if (event.type === 'keydown' && (event.key === 'Tab' || event.key === 'Shift')) {
      return;
    }
    setOpen(newOpen);
  };

  return (
    <>
      <IconButton
        size="large"
        edge="start"
        color="inherit"
        aria-label="open drawer"
        sx={{ mr: 2 }}
        onClick={toggleDrawer(true)}
      >
        <Badge variant="dot" color={COLOR[worst] || 'default'} invisible={open || !COLOR[worst]}>
          <MenuIcon />
        </Badge>
      </IconButton>
      <Drawer
        anchor="left"
        open={open}
        onClose={toggleDrawer(false)}
      >
        <Box
          sx={{ width: 250 }}
          role="presentation"
          onClick={toggleDrawer(false)}
          onKeyDown={toggleDrawer(false)}
        >
          <List>
            <Entry icon={<ScheduleIcon />} label="Recent" to="/recent" navigate={navigate} />
            <Entry icon={<NightsStayIcon />} label="Next Night" to="/planner" navigate={navigate} />
            <Entry icon={<AccountTreeIcon />} label="Pipelines" to="/pipelines" navigate={navigate} />
            <Entry icon={<PaletteIcon />} label="Finishes" to="/finishes" navigate={navigate} />
            <Entry icon={<CameraAltIcon />} label="Night-Sky Flats" to="/sky-flats" navigate={navigate} />
            <Entry icon={<BlurOnIcon />} label="Dust Correction" to="/dust-correction" navigate={navigate} />
            <Entry icon={<PlaceIcon />} label="Observing Sites" to="/sites" navigate={navigate} />
            <Divider sx={{ my: 1 }} />
            <Entry icon={<FolderIcon />} label="Folders" to="/folders" entry={readiness?.folders} navigate={navigate} />
            <Entry icon={<BuildIcon />} label="Third-Party Tools" to="/tools" entry={readiness?.tools} navigate={navigate} />
            <Entry icon={<TuneIcon />} label="Options" to="/options" navigate={navigate} />
          </List>
        </Box>
      </Drawer>
    </>
  );
}
