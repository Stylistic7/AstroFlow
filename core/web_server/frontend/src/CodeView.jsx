/**
 * Python source, highlighted, with line numbers. `focus` (a 1-based line) marks the
 * definition that starts there and scrolls it into view: a pipeline or finish is
 * one definition inside a longer file.
 */
import { useEffect, useMemo, useRef } from 'react';
import Box from '@mui/material/Box';
import { definitionSpan, highlightLines } from './python_highlight.js';

export const CODE_COLOURS = {
    comment: { color: '#7d8799', fontStyle: 'italic' },
    string: { color: '#a8cc8c' },
    keyword: { color: '#c39ae8' },
    constant: { color: '#e8a36a' },
    number: { color: '#e8a36a' },
    builtin: { color: '#7fb4e8' },
    definition: { color: '#f0c674', fontWeight: 600 },
    decorator: { color: '#e88a8a' },
};

export default function CodeView({ source, focus }) {
    const lines = useMemo(() => highlightLines(source), [source]);
    const [first, last] = useMemo(
        () => (focus ? definitionSpan(source.split('\n'), focus) : [0, -1]), [source, focus]);
    const focusRef = useRef(null);
    useEffect(() => { focusRef.current?.scrollIntoView?.({ block: 'start' }); }, [lines, first]);
    const gutter = `${String(lines.length).length + 1}ch`;
    return (
        <Box data-testid="code" sx={{
            fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize: 12.5, lineHeight: 1.55,
            bgcolor: '#15171c', color: '#d4d7dd', borderRadius: 1, border: 1, borderColor: 'divider',
            maxHeight: '65vh', overflow: 'auto', py: 1,
        }}>
            {lines.map((runs, i) => {
                const n = i + 1;
                const inside = n >= first && n <= last;
                return (
                    <Box key={n} ref={n === first ? focusRef : undefined} data-focus={inside || undefined}
                         sx={{ display: 'flex', minWidth: 'max-content', scrollMarginTop: 32,
                               bgcolor: inside ? 'rgba(240, 198, 116, 0.07)' : 'transparent',
                               boxShadow: inside ? 'inset 2px 0 0 #f0c674' : 'none' }}>
                        <Box component="span" sx={{ width: gutter, flex: 'none', textAlign: 'right', pr: 2, pl: 1,
                                                    color: inside ? '#9aa0aa' : '#4b505a', userSelect: 'none' }}>{n}</Box>
                        <Box component="span" sx={{ whiteSpace: 'pre', pr: 2 }}>
                            {runs.map(([kind, text], j) => (
                                <span key={j} className={`py-${kind}`} style={CODE_COLOURS[kind]}>{text}</span>
                            ))}
                        </Box>
                    </Box>
                );
            })}
        </Box>
    );
}
