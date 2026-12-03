import { Box } from '@mui/material';
import { useLocation } from 'react-router-dom';
import PageErrorBoundary from './PageErrorBoundary.jsx';
import Search from './Search.jsx';

const AppLayout = ({ children }) => {
  const { pathname } = useLocation();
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
            many lines they wrap to, the page starts below them. Each half
            fails on its own: a page that throws leaves the bars up, and
            the bars throwing leaves the page. */}
        <PageErrorBoundary key={`bars:${pathname}`}>
          <Search />
        </PageErrorBoundary>
        <Box sx={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          <PageErrorBoundary key={`page:${pathname}`}>
            {children}
          </PageErrorBoundary>
        </Box>
      </Box>
    </>
  );
};

export default AppLayout;
