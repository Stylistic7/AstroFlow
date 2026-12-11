"""Every @node that reads an image and has no output file of its own must
declare `sidecar_witness=True`: its result lives only in the cache, and a
cache entry cannot tell that its input file was re-made under the same call
(`cache.cached_decorator._witness_missing`)."""
import ast
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent


def _record_nodes_without_witness() -> list[str]:
    offenders = []
    for path in CORE.rglob("*.py"):
        if path.name.startswith("test_") or ".venv" in path.parts or "node_modules" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            decorators = [ast.unparse(d) for d in fn.decorator_list]
            if not any(d == "node" or d.startswith("node(") for d in decorators):
                continue
            params = [*fn.args.args, *fn.args.kwonlyargs, *([fn.args.vararg] if fn.args.vararg else [])]
            reads_an_image = any(a.annotation is not None and "ImageMetadata" in ast.unparse(a.annotation) for a in params)
            has_own_output = any(a.arg == "out" for a in params)
            if not reads_an_image or has_own_output:
                continue
            if not any("sidecar_witness=True" in d for d in decorators):
                offenders.append(f"{path.relative_to(CORE)}:{fn.lineno} {fn.name}")
    return offenders


def test_every_record_node_that_reads_an_image_declares_a_witness():
    assert _record_nodes_without_witness() == []
