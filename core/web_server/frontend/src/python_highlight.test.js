import { definitionSpan, highlightLines } from './python_highlight.js';

const kinds = (src) => highlightLines(src).map((line) => line.filter(([k]) => k !== 'plain'));

test('colours what Python source is made of', () => {
    expect(kinds('@node(cache=True)\ndef f(x, n=0x1F):  # note\n    return len(x) + 2.5e-3')).toEqual([
        [['decorator', '@node'], ['constant', 'True']],
        [['keyword', 'def'], ['definition', 'f'], ['number', '0x1F'], ['comment', '# note']],
        [['keyword', 'return'], ['builtin', 'len'], ['number', '2.5e-3']],
    ]);
});

test('a string keeps its colour across lines, and a # inside it is not a comment', () => {
    expect(kinds('s = f"a # b"\nt = """one\ntwo"""\nu = 1')).toEqual([
        [['string', 'f"a # b"']],
        [['string', '"""one']],
        [['string', 'two"""']],
        [['number', '1']],
    ]);
});

test('a definition spans its decorators and its indented body, not what follows', () => {
    const lines = '@finish(\n    "x",\n)\ndef x(a):\n    b = a\n\n    return b\nY = 1'.split('\n');
    expect(definitionSpan(lines, 1)).toEqual([1, 7]);
});
