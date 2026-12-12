/**
 * Python source as coloured runs, one array per line, for the code viewer of the
 * Pipelines and Finishes pages. A scanner, not a parser: it knows comments,
 * strings (prefixed, triple-quoted, spanning lines), decorators, numbers, keywords,
 * builtins, and the name after `def` or `class`. Everything else is plain text.
 */
const KEYWORDS = new Set(('and as assert async await break class continue def del elif else except finally for from ' +
    'global if import in is lambda nonlocal not or pass raise return try while with yield').split(' '));
const CONSTANTS = new Set(['True', 'False', 'None', 'self', 'cls']);
const BUILTINS = new Set(('abs all any bool bytes dict dir divmod enumerate filter float frozenset getattr hasattr ' +
    'isinstance issubclass iter len list map max min next object open print range repr reversed round set ' +
    'setattr slice sorted str sum super tuple type zip Exception ValueError TypeError KeyError RuntimeError').split(' '));

const RULES = [
    ['comment', /#[^\n]*/y],
    ['string', /[rRbBuUfF]{0,2}(?:"""[\s\S]*?(?:"""|$(?![\s\S]))|'''[\s\S]*?(?:'''|$(?![\s\S]))|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?)/y],
    ['decorator', /@[A-Za-z_][\w.]*/y],
    ['number', /\d(?:[eE][+-]|[\w.])*/y],
    ['name', /[A-Za-z_]\w*/y],
    ['plain', /\s+|./y],
];

function tokens(src) {
    const out = [];
    let at = 0;
    let previous = null;   // the last name or keyword seen, to colour what `def`/`class` names
    while (at < src.length) {
        for (const [type, re] of RULES) {
            re.lastIndex = at;
            const m = re.exec(src);
            if (!m || !m[0]) continue;
            let kind = type;
            if (type === 'name') {
                const word = m[0];
                if (KEYWORDS.has(word)) kind = 'keyword';
                else if (CONSTANTS.has(word)) kind = 'constant';
                else if (previous === 'def' || previous === 'class') kind = 'definition';
                else if (BUILTINS.has(word)) kind = 'builtin';
                else kind = 'plain';
                previous = word;
            } else if (type !== 'plain' || m[0].trim()) {
                previous = null;
            }
            out.push([kind, m[0]]);
            at += m[0].length;
            break;
        }
    }
    return out;
}

/** The source's lines, each an array of [kind, text] runs; adjacent runs of one kind are joined. */
export function highlightLines(src) {
    const lines = [[]];
    for (const [kind, text] of tokens(src)) {
        text.split('\n').forEach((piece, i) => {
            if (i > 0) lines.push([]);
            if (!piece) return;
            const line = lines[lines.length - 1];
            const last = line[line.length - 1];
            if (last && last[0] === kind) last[1] += piece;
            else line.push([kind, piece]);
        });
    }
    return lines;
}

/**
 * The lines (1-based, inclusive) of the definition that starts at `line`: its
 * decorators, its `def` or `class` line, and its indented body.
 */
export function definitionSpan(lines, line) {
    const text = (i) => lines[i - 1] ?? '';
    let seenDef = false;
    let end = line;
    for (let i = line; i <= lines.length; i += 1) {
        const t = text(i);
        if (seenDef && t.trim() && !/^[\s)\]}]/.test(t)) break;
        if (/^\s*(async\s+)?(def|class)\b/.test(t)) seenDef = true;
        if (t.trim()) end = i;
    }
    return [line, end];
}
