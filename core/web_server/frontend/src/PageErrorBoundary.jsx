/**
 * The routed page's safety net: a React exception in a page unmounts the
 * whole tree and leaves a white window with the reason only in the
 * console. Inside this boundary the app bar and the breadcrumbs stay up
 * and the page's place shows what threw, where, so the report is one
 * screenshot. Keyed by the route in AppLayout: the next page starts clean.
 */
import { Component } from 'react';
import Box from '@mui/material/Box';
import Typography from '@mui/material/Typography';

export default class PageErrorBoundary extends Component {
    constructor(props) {
        super(props);
        this.state = { error: null, info: null };
    }

    static getDerivedStateFromError(error) {
        return { error };
    }

    componentDidCatch(error, info) {
        this.setState({ info });
    }

    render() {
        const { error, info } = this.state;
        if (!error) return this.props.children;
        return (
            <Box sx={{ p: 4, maxWidth: 900, overflow: 'auto' }}>
                <Typography variant="h6" gutterBottom>This page failed to render</Typography>
                <Typography variant="body1" gutterBottom>{String(error && error.message ? error.message : error)}</Typography>
                <Typography component="pre" variant="caption"
                            sx={{ whiteSpace: 'pre-wrap', fontFamily: 'monospace', opacity: 0.8 }}>
                    {(error && error.stack) || ''}
                    {info && info.componentStack ? `\n\nComponent stack:${info.componentStack}` : ''}
                </Typography>
            </Box>
        );
    }
}
