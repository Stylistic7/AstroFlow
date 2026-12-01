import React, { useContext, useEffect, useMemo, useState } from 'react';
import { Box, IconButton, Paper } from '@mui/material';
import { OpenInNew } from '@mui/icons-material';
import MetadataItem from './MetadataItem.jsx';
import DecisionBadge from './DecisionBadge.jsx';
import ConcernsBadge from './ConcernsBadge.jsx';
import SkyFlatSourceToggle from './SkyFlatSourceToggle.jsx';
import AstroFlowContext from './AstroFlowContext.jsx';

import { ra_to_hms, dec_to_dms, format_duration } from './units.js'

const StackHeader = ({
  stack_type, stack, stack_id, pipeline, finish,
}) => {
  const { isQuarantined, catalogEntries } = useContext(AstroFlowContext);

  // What the master file itself says (`/api/stack/<id>/stacking_report`):
  // the software that wrote it, its noise and its size. Absent until the
  // page has a pipeline, and for fields the file does not carry.
  const [report, setReport] = useState(null);
  useEffect(() => {
    if (stack_type !== 'stack' || !pipeline) return undefined;
    let cancelled = false;
    fetch(`/api/stack/${stack_id}/stacking_report?pipeline=${encodeURIComponent(pipeline)}`)
      .then(res => (res.ok ? res.json() : null))
      .then(data => { if (!cancelled) setReport(data); })
      .catch(e => console.warn(e));
    return () => { cancelled = true; };
  }, [stack_type, stack_id, pipeline]);

  // Catalog designations behind this object's canonical name, e.g.
  // "Lion Nebula" -> "Sh2-132", "Andromeda Galaxy" -> "NGC224 · M31".
  // Self-named entries (name === designation) carry no extra information.
  const catalogDesignations = useMemo(() => {
    const designations = (catalogEntries || [])
      .filter(([designation, name]) => name === stack.name && designation !== name)
      .map(([designation]) => designation);
    return designations.slice(0, 3).join(' · ');
  }, [catalogEntries, stack.name]);
  const handleOpenStack = async () => {
    // Opens the viewed finish's input taps — the CURRENT pipeline's master
    // (e.g. WBPP `stack_files` for "PI Master + OSS Mosaic"), not
    // some default pipeline's. No view yet ⇒ nothing to open.
    if (!pipeline || !finish) return;
    // 202: opens in PixInsight as soon as the master is readable there.
    await fetch(
      `/api/open/${stack_type}/${stack_id}/${encodeURIComponent(pipeline)}/${encodeURIComponent(finish)}`,
      { method: 'POST' },
    );
  };

  // NO pipeline chips here. The breadcrumb bar already carries the pipeline
  // as one PillCrumb dropdown (AstroFlowBreadcrumbs), which is the canonical
  // URL grammar — hierarchy / pipeline / finish, one control per segment.
  // This header used to render a Chip PER PIPELINE beneath it, so a stack
  // with two producing pipelines showed two chips offering exactly the
  // choice the dropdown above already offered.
  return (
    <Paper
      elevation={3}
      sx={{
        pl: 2, pt: 0.5, pb: 0.5,
        opacity: isQuarantined(stack_type, stack_id) ? 0.5 : 1,
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center' }}>
        {/* A dense run of facts: each label-value pair stays whole, a fixed
            gap separates neighbours, and the run wraps into as many rows as
            the width the badges leave asks for. */}
        <Box sx={{ flex: 1, minWidth: 0, display: 'flex', flexWrap: 'wrap', columnGap: 3, rowGap: 0.5 }}>
          {catalogDesignations && <MetadataItem label="Catalog" value={catalogDesignations} />}
          {(stack_type === 'stack') && <MetadataItem label="RA" value={ra_to_hms(stack.center[0])} />}
          {(stack_type === 'stack') && <MetadataItem label="Dec" value={dec_to_dms(stack.center[1])} />}
          {(stack_type === 'stack') && stack.focal_length && <MetadataItem label="Focal length" value={`${Math.round(stack.focal_length)} mm`} />}
          {(stack_type === 'stack') && <MetadataItem label="Scale" value={`${stack.image_scale.toFixed(3)}"/px`} />}
          {(stack_type === 'stack') && <MetadataItem label="Angle" value={`${(stack.rotation_angle * (180.0 / Math.PI)).toFixed(1)}°`} />}
          <MetadataItem label="Camera" value={stack.camera} />
          {stack.camera_id_short && (
            <MetadataItem
              label="Camera ID"
              value={stack.camera_id_short}
              title={stack.camera_id_hash}
            />
          )}
          {(stack_type === 'stack') && <MetadataItem label="Filter" value={stack.filter} />}
          {(stack_type === 'calibration_stack') && <MetadataItem label="Exposure" value={format_duration(stack.exposure)} />}
          <MetadataItem label="Integration" value={format_duration(stack.integration)} />
          <MetadataItem label="Temp" value={`${stack.mean_temperature.toFixed(1)}°C`} />
          {report?.pipeline && <MetadataItem label="Software" value={report.pipeline} />}
          {report?.frames_combined != null && <MetadataItem label="Frames combined" value={report.frame_exposure_seconds ? `${report.frames_combined} × ${format_duration(report.frame_exposure_seconds)}` : `${report.frames_combined}`} />}
          {report?.noise_estimate != null && <MetadataItem label="Noise" value={report.noise_estimate.toExponential(2)} />}
          {report?.output_width && report?.output_height && <MetadataItem label="Output size" value={`${report.output_width} × ${report.output_height} px`} />}
          {report?.date_obs && report?.date_end && <MetadataItem label="Window" value={`${report.date_obs.slice(0, 10)} – ${report.date_end.slice(0, 10)}`} />}
          {/* The dust record the master carries (products/audit.py): the runs
              whose flat had the epoch's mote shadows folded in. The sidecar's
              "dust" section says why each other run got none. */}
          {report?.dust_runs != null && (
            <MetadataItem
              label="Dust motes"
              value={report.dust_models ? `${report.dust_runs} runs corrected` : 'not corrected'}
              title={report.dust_models
                ? `${report.dust_models} mote model${report.dust_models === 1 ? '' : 's'} folded into the night-sky flat`
                : 'no mote model among the stacking inputs; the master\'s sidecar says why per run'}
            />
          )}
        </Box>
        {stack_type === 'stack' && (
          <DecisionBadge objectType="stack" objectId={stack_id} />
        )}
        {stack_type === 'stack' && <SkyFlatSourceToggle stackId={stack_id} />}
        <ConcernsBadge objectType="stack" objectId={stack_id} />
        <IconButton onClick={handleOpenStack}>
          <OpenInNew />
        </IconButton>
      </Box>
    </Paper>
  );
};

export default StackHeader;
