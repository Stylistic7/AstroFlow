// ShoppingCartMenu: click the cart icon → the registered pipelines.
// Choosing one opens its parameters for this object (ParameterDialog) and
// adds `(objectType, objectId, pipeline)` to the cart from there; a
// checkmark is an entry already in the cart, and clicking it removes it. An
// entry with changed parameters sits under its pipeline with the changes in
// gray: the same pipeline, carted twice, to compare.
//
// Below the pipelines, the sharing folders (`/api/sharing`): carting an
// object into one builds it with that folder's recipe, and shares it with
// the people the folder is synced with. No parameters are asked: the
// recipe is the folder's.
import { useState, useContext, useEffect, useRef } from 'react';
import {
  IconButton, Tooltip, Menu, MenuItem, Checkbox, ListItemText, ListSubheader,
} from '@mui/material';
import ShoppingCartIcon from '@mui/icons-material/ShoppingCart';
import ShoppingCartOutlinedIcon from '@mui/icons-material/ShoppingCartOutlined';
import AstroFlowContext from './AstroFlowContext.jsx';
import { usePipelines } from './useVersions.js';
import ParameterDialog from './ParameterDialog.jsx';
import { changesText, pipelineOf, useVariants } from './variants.js';


export default function ShoppingCartMenu({ objectType, objectId }) {
  const { shoppingCart } = useContext(AstroFlowContext);
  const pipelines = usePipelines();
  const variants = useVariants(JSON.stringify(shoppingCart || []));
  const [choosing, setChoosing] = useState(null);       // the pipeline whose parameters are open
  // The All-Sky Image is one thing to the user and one entry per filter's
  // sky in the cart: `sky/sky/<pipeline>` carts or uncarts every sky the
  // library has in one request (web_server/backend/app.py).
  const isSky = objectType === "sky";
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const anchorRef = useRef(null);
  const [folders, setFolders] = useState([]);
  const showFolders = (d) => setFolders((d && d.folders) || []);
  useEffect(() => {
    if (!open || isSky) return;
    fetch('/api/sharing').then((r) => (r.ok ? r.json() : null)).then(showFolders).catch((e) => console.warn(e));
  }, [open, isSky]);
  const inFolder = (f) => f.cart.some(([t, id]) => t === objectType && id === objectId);
  const toggleFolder = async (f) => {
    if (busy) return;
    setBusy(true);
    try {
      const r = await fetch('/api/sharing/cart', {
        method: inFolder(f) ? 'DELETE' : 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: f.path, type: objectType, id: objectId }),
      });
      if (r.ok) showFolders(await r.json());
    } finally {
      setBusy(false);
    }
  };
  const usable = folders.filter((f) => f.recipe && f.refusal.length === 0);

  const cart = shoppingCart || [];
  const queuedPipelines = new Set(
    cart
      .filter(([t, id]) => t === objectType && (isSky || id === objectId))
      .map(([, , pipe]) => pipe),
  );
  const anyQueued = queuedPipelines.size > 0;

  const remove = async (name) => {
    if (busy) return;
    setBusy(true);
    try {
      await fetch(
        `/api/shopping_cart/${objectType}/${objectId}/${encodeURIComponent(name)}`,
        { method: 'DELETE' },
      );
    } finally {
      setBusy(false);
    }
  };
  const queuedVariantsOf = (pipelineName) => [...queuedPipelines]
    .filter((name) => name !== pipelineName && pipelineOf(name, variants) === pipelineName);

  const tooltip = anyQueued
    ? `Queued: ${[...new Set([...queuedPipelines].map((n) => pipelineOf(n, variants)))].join(', ')}`
    : 'Add to processing queue';

  return (
    <>
      <Tooltip title={tooltip}>
        <IconButton
          ref={anchorRef}
          size="small"
          onClick={() => setOpen((o) => !o)}
          sx={{ color: anyQueued ? 'primary.main' : 'text.secondary' }}
        >
          {anyQueued ? <ShoppingCartIcon /> : <ShoppingCartOutlinedIcon />}
        </IconButton>
      </Tooltip>
      <Menu
        anchorEl={anchorRef.current}
        open={open}
        onClose={() => setOpen(false)}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
        transformOrigin={{ vertical: 'top', horizontal: 'right' }}
      >
        {pipelines.length === 0 ? (
          <MenuItem disabled>No pipelines registered</MenuItem>
        ) : (
          pipelines.flatMap((p) => {
            const isQueued = queuedPipelines.has(p.name);
            return [
              <MenuItem
                key={p.name}
                onClick={() => (isQueued ? remove(p.name) : (setOpen(false), setChoosing(p.name)))}
                disabled={busy}
                dense
              >
                <Checkbox
                  edge="start"
                  checked={isQueued}
                  tabIndex={-1}
                  disableRipple
                  size="small"
                />
                <ListItemText>{p.name}</ListItemText>
              </MenuItem>,
              ...queuedVariantsOf(p.name).map((name) => (
                <MenuItem key={name} onClick={() => remove(name)} disabled={busy} dense data-testid="variant">
                  <Checkbox edge="start" checked tabIndex={-1} disableRipple size="small" />
                  <ListItemText
                    primary={p.name}
                    secondary={changesText(variants[name].parameters)}
                    secondaryTypographyProps={{ variant: 'caption' }}
                  />
                </MenuItem>
              )),
              // Carted already: one more row offers the same pipeline again, with other parameters.
              ...(isQueued || queuedVariantsOf(p.name).length > 0 ? [
                <MenuItem key={`${p.name}:again`} onClick={() => { setOpen(false); setChoosing(p.name); }}
                  disabled={busy} dense>
                  <ListItemText inset secondary="with other parameters…" />
                </MenuItem>,
              ] : []),
            ];
          })
        )}
        {usable.length > 0 && <ListSubheader sx={{ lineHeight: '2em' }}>Sharing folders</ListSubheader>}
        {usable.map((f) => (
          <MenuItem key={f.path} onClick={() => toggleFolder(f)} disabled={busy} dense data-testid="folder">
            <Checkbox edge="start" checked={inFolder(f)} tabIndex={-1} disableRipple size="small" />
            <ListItemText
              primary={f.path.split('/').filter(Boolean).pop()}
              secondary={[f.recipe.pipeline, changesText(f.recipe.parameters)].filter(Boolean).join(', ')}
              secondaryTypographyProps={{ variant: 'caption' }}
            />
          </MenuItem>
        ))}
      </Menu>
      {choosing && (
        <ParameterDialog
          open
          onClose={() => setChoosing(null)}
          objectType={objectType}
          objectId={objectId}
          pipeline={choosing}
        />
      )}
    </>
  );
}
