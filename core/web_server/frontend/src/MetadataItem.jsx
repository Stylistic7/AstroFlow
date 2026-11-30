// src/components/MetadataItem.jsx
import React from 'react';
import { Box, Typography } from '@mui/material';

const MetadataItem = ({ label, value, title }) => (
  <Box sx={{ display: 'flex', gap: 0.5, whiteSpace: 'nowrap', minWidth: 0 }} title={title ?? value}>
    <Typography component="span" sx={{ color: 'text.secondary' }}>{label}:</Typography>
    <Typography component="span" sx={{ color: 'text.primary', overflow: 'hidden', textOverflow: 'ellipsis' }}>{value}</Typography>
  </Box>
);

export default MetadataItem;
