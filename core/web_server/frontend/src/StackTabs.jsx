import React, { useState, useEffect } from 'react';
import { useParams } from 'react-router-dom';
import {
  Box,
  Tabs,
  Tab,
  Divider,
  Paper,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import { AstroFlowImage } from './AstroFlowImage.jsx';
import RunsTab from './RunsTab.jsx';
import WorkflowGraph from './WorkflowGraph.jsx';
import darkTheme from './theme.js';
import { buildApiUrl } from './urls.js';

function QualityFilterInfo({ stack_id }) {
  const [decision, setDecision] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const fetchDecision = async () => {
      try {
        const res = await fetch(`/api/decisions/for/stack/${stack_id}`);
        const all = await res.json();
        const qd = all.find(d => d.decision_type === 'subframe_quality');
        setDecision(qd || null);
      } catch (e) { console.warn(e); }
    };
    fetchDecision();
  }, [stack_id]);

  if (!decision) return null;

  const handleOverride = async (event, newValue) => {
    if (newValue === null) return;
    setLoading(true);
    try {
      const choice = newValue === 'default' ? null : newValue;
      await fetch('/api/decisions/override', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key: decision.key, choice }),
      });
      setDecision(prev => ({
        ...prev,
        effective_choice: choice || prev.default_choice,
        is_overridden: choice !== null,
      }));
    } finally {
      setLoading(false);
    }
  };

  const { metadata: m } = decision;
  const toggleValue = decision.is_overridden ? decision.effective_choice : 'default';

  return (
    <Paper elevation={1} sx={{ p: 1.5, mt: 1, display: 'flex', alignItems: 'center', gap: 2, flexWrap: 'wrap' }}>
      <Typography variant="body2" color="text.secondary">
        Quality filter: {m.excluded_count} of {m.total_frames} frames excluded
        (best: {m.best_star_count} stars, threshold: {m.threshold_stars})
      </Typography>
      <ToggleButtonGroup
        value={toggleValue}
        exclusive
        onChange={handleOverride}
        disabled={loading}
        size="small"
      >
        <ToggleButton value="include" color="success">Apply filter</ToggleButton>
        <ToggleButton value="exclude" color="error">Keep all</ToggleButton>
        <ToggleButton value="default">Default ({decision.default_choice})</ToggleButton>
      </ToggleButtonGroup>
    </Paper>
  );
}

const StackTabs = ({ stack_type, stack, stack_id, pipeline, finish }) => {
  // A stack is never a cart item, so it has no workflow graph of its own: its
  // graph is the part of its mosaic's (or, failing that, its target's) that
  // feeds this stack, and the API is asked the way the page URL is written.
  // A bare stack URL names no cart item, so it has no graph to show.
  const { mosaic_id, target_id } = useParams();
  const hierarchy = [
    ...(mosaic_id ? [{ type: 'mosaic', id: mosaic_id }] : []),
    ...(target_id ? [{ type: 'target', id: target_id }] : []),
    { type: stack_type, id: stack_id },
  ];
  const graphUrl = stack_type === 'stack' && hierarchy.length > 1 && pipeline
    ? `${buildApiUrl('/api/workflow_graph', hierarchy, null)}/${encodeURIComponent(pipeline)}`
    : null;
  const [tabIndex, setTabIndex] = useState(0);

  return (
    <Paper
      elevation={2}
      sx={{
        borderRadius: 0,
        borderTop: '1px solid',
        borderColor: 'divider',
        display: 'flex',
        flexDirection: 'column',
        flex: 1,
        minHeight: 0,
      }}
    >
      <Box sx={{ backgroundColor: 'rgba(255,255,255,0.05)', px: 2 }}>
        <Tabs
          value={tabIndex}
          onChange={(_e, newIndex) => setTabIndex(newIndex)}
          indicatorColor="primary"
          textColor="primary"
          variant="scrollable"
          scrollButtons="auto"
        >
          <Tab label="Stacked" />
          {(stack_type === 'stack') && <Tab label="Runs" />}
          {graphUrl && <Tab label="Graph" />}
        </Tabs>
      </Box>
      <Divider />

      <Box sx={{ flex: 1, p: 3, minHeight: 0, position: 'relative' }}>
        <Box hidden={tabIndex !== 0} sx={{ height: '100%', overflow: 'hidden', position: 'absolute', inset: 0, p: 3 }}>
          {/* Nested flex: `display: flex`
              on the outer Box would override `hidden`'s `display: none`
              (sx wins specificity), leaving this tab rendered under the
              Runs tab. */}
          <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
            {stack_type === 'stack' && <QualityFilterInfo stack_id={stack_id} />}
            <Box sx={{ flex: 1, minHeight: 0 }}>
              <AstroFlowImage
                objectType={stack_type}
                objectId={stack_id}
                pipeline={pipeline}
                finish={finish}
              />
            </Box>
          </Box>
        </Box>

        <Box hidden={tabIndex !== 1} sx={{ height: '100%', overflow: 'auto', position: 'absolute', inset: 0, p: 3 }}>
          <RunsTab stack={stack} />
        </Box>

        {graphUrl && <Box hidden={tabIndex !== 2} sx={{ height: '100%', overflow: 'auto', position: 'absolute', inset: 0, p: 3 }}>
          <WorkflowGraph theme={darkTheme} url={graphUrl} />
        </Box>}
      </Box>
    </Paper>
  );
};

export default StackTabs;
