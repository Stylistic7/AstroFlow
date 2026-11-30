import { Box } from '@mui/material';
import Search from './Search.jsx';

const AppLayout = ({ children }) => {
  return (
    <>
      <Box
        sx={{
          height: '100vh',
          display: 'flex',
          flexDirection: 'column',
        }}
      >
        {/* The app bar and the breadcrumb bar sit in the flow, so however
            many lines they wrap to, the page starts below them. */}
        <Search />
        <Box sx={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          {children}
        </Box>
      </Box>
    </>
  );
};

export default AppLayout;