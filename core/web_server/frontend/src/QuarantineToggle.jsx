import { useState, useContext } from 'react';
import { Tooltip } from '@mui/material';
import VisibilityIcon from '@mui/icons-material/Visibility';
import VisibilityOffIcon from '@mui/icons-material/VisibilityOff';
import ToggleIconButton from './ToggleIconButton';
import AstroFlowContext from './AstroFlowContext.jsx';

export default function QuarantineToggle({ objectType, objectId, parentId }) {
  const { isQuarantined, refreshDecisions } = useContext(AstroFlowContext);
  const [loading, setLoading] = useState(false);
  const [refused, setRefused] = useState(null);

  const quarantined = isQuarantined(objectType, objectId);

  const handleToggle = async () => {
    setLoading(true);
    const url = parentId
      ? `/api/quarantine/${objectType}/${objectId}?parent=${parentId}`
      : `/api/quarantine/${objectType}/${objectId}`;
    try {
      const response = await fetch(url, {
        method: 'POST',
      });
      // The server refuses a quarantine on something only received: say why.
      setRefused(response.ok ? null : (await response.json()).error);
      await refreshDecisions();
    } finally {
      setLoading(false);
    }
  };

  return (
    <Tooltip open={refused ? true : undefined} onClose={() => setRefused(null)}
             title={refused || (quarantined ? "Un-quarantine (include in processing)" : "Quarantine (exclude from processing)")}>
      <span>
        <ToggleIconButton
          name="quarantine"
          icon={quarantined ? <VisibilityOffIcon /> : <VisibilityIcon />}
          checked={quarantined}
          handleChange={handleToggle}
          disabled={loading}
        />
      </span>
    </Tooltip>
  );
}
