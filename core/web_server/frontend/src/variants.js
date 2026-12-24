// A cart entry carted with changed parameters names a VARIANT of its
// pipeline: "Siril + GraXpert + OSS Mosaic [3fa2c1]" (core/pipelines/presets.py).
// Nobody should have to read that: everywhere an entry is shown it is the
// pipeline's own name, with what was changed in small gray text beneath.
import { useEffect, useState } from 'react';
import { Box, Typography } from '@mui/material';

/** `{variant name: {pipeline, parameters}}` for the variants in the cart,
 * fetched again whenever `refreshKey` changes (pass the cart). */
export function useVariants(refreshKey) {
  const [variants, setVariants] = useState({});
  useEffect(() => {
    let cancelled = false;
    fetch('/api/presets')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (!cancelled && d) setVariants(d.variants || {}); })
      .catch((e) => console.warn(e));
    return () => { cancelled = true; };
  }, [refreshKey]);
  return variants;
}

export const pipelineOf = (name, variants) => variants[name]?.pipeline || name;

const shown = (value) => (typeof value === 'boolean' ? (value ? 'on' : 'off') : String(value));

/** "nxt iterations 1, edge erosion px 0": a variant's changes, for the gray line. */
export const changesText = (parameters) => Object.entries(parameters || {})
  .map(([name, value]) => `${name.replace('.', ' ').replace(/_/g, ' ')} ${shown(value)}`).join(', ');

/** A pipeline as the user knows it: its name, and what this entry changed in
 * small gray text, beneath it or (`inline`, for a one-line pill) after it. */
export function PipelineLabel({ name, variants, inline = false }) {
  const variant = variants[name];
  if (!variant) return name;
  return (
    <Box component="span" sx={inline
      ? { display: 'inline-flex', alignItems: 'baseline', gap: '0.5em' }
      : { display: 'inline-flex', flexDirection: 'column', lineHeight: 1.2, py: 0.25 }}>
      <span>{variant.pipeline}</span>
      <Typography component="span" variant="caption" color="text.secondary" sx={{ fontSize: '0.7rem', fontWeight: 400 }}>
        {changesText(variant.parameters)}
      </Typography>
    </Box>
  );
}
