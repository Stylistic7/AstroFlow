"""Real `@node` ops and subgraphs for `test_subgraph_interiors`, in a
normal module so cloudpickle ships them as it ships a pipeline's.

    _sc_source ─▶ _sc_middle ─▶ _sc_terminal        one subgraph
    └── interior: working images ──┘ └─ kept ──┘

None of the ops says anything about how long its file lives: the executor
decides that from where the node sits."""
from pathlib import Path

import numpy as np
import ray
from astropy.io import fits as pyfits

from context import context
from decorators import node
from dependency_graph.classes import Graph
from dependency_graph.tracing import record, subgraph, trace
from file_io.types import FitsFilePath, Produced
from metadata.classes import ImageMetadata

EXEC_LOG_NAME = "_sc_execs.log"
FAIL_FLAG = "_sc_fail_terminal"
FAIL_OUTER_FLAG = "_sc_fail_outer"


def _note(op_name: str) -> None:
    with open(Path(context.output_dir) / EXEC_LOG_NAME, "a") as f:
        f.write(op_name + "\n")


def _must_fail(flag: str = FAIL_FLAG) -> bool:
    return (Path(context.output_dir) / flag).exists()


def executions(out_dir, op_name: str) -> int:
    log = Path(out_dir) / EXEC_LOG_NAME
    return log.read_text().split().count(op_name) if log.exists() else 0


def _write(path, seed) -> None:
    data = (np.arange(32 * 32, dtype=np.float32).reshape(32, 32) + float(seed)) / 1000.0
    hdu = pyfits.PrimaryHDU(data=data)
    hdu.header["EXPOSURE"] = 1.0
    hdu.writeto(str(path), overwrite=True)


@node()
def _sc_source(seed: int, *, out: FitsFilePath) -> Produced:
    _note("_sc_source")
    _write(out, seed)
    return Produced(out)


@node()
def _sc_middle(config: str, source, *, out: FitsFilePath) -> Produced:
    _note("_sc_middle")
    assert Path(source.filename).exists()
    _write(out, len(source.content_hash))
    return Produced(out)


@node(max_retries=0)
def _sc_terminal(config: str, middle, *, out: FitsFilePath) -> Produced:
    _note("_sc_terminal")
    if _must_fail():
        raise RuntimeError("asked to fail")
    assert Path(middle.filename).exists()
    _write(out, len(middle.content_hash))
    return Produced(out)


@node(max_retries=0)
def _sc_outer(config: str, inner, *, out: FitsFilePath) -> Produced:
    _note("_sc_outer")
    if _must_fail(FAIL_OUTER_FLAG):
        raise RuntimeError("asked to fail")
    assert Path(inner.filename).exists()
    _write(out, len(inner.content_hash))
    return Produced(out)


@node(sidecar_witness=True)
def _sc_note(image: ImageMetadata) -> ImageMetadata:
    """Annotates an image another node made, as a plate solution does."""
    _note("_sc_note")
    return image


@ray.remote(num_cpus=0.1)
def _sc_done(*results) -> None:
    return None


def _chain(seed, config):
    return _sc_terminal(config, _sc_middle(config, _sc_source(seed)))


@subgraph
def build_scope(seed, config):
    """source → middle → terminal."""
    return _chain(seed, config)


@subgraph
def build_nested(seed, config):
    """{subgraph} → outer: the inner terminal is the outer's interior."""
    return _sc_outer(config, build_scope(seed, config))


@ray.remote(num_cpus=0.1)
def build_plain(seed, config, dry_run=False):
    """The same chain ending in a completion sentinel, as a pipeline's graph
    does: nobody declared it, every image is a product."""
    del dry_run
    return Graph(trace(lambda: record(_sc_done, _chain(seed, config))))


@subgraph
def build_pair(seed, config) -> tuple:
    """Two terminals, the first annotated and feeding the second:

        _sc_source ─▶ _sc_middle ─▶ _sc_note ─▶ _sc_terminal
        └ interior ┘  └──── terminal 1 ─────┘   └ terminal 2 ┘
    """
    first = _sc_note(_sc_middle(config, _sc_source(seed)))
    return first, _sc_terminal(config, first)


def pair_top(seed, config) -> Graph:
    """A graph that uses each terminal of the pair on its own."""
    def _body():
        first, second = build_pair(seed, config)
        return record(_sc_done, _sc_outer("of first", first), _sc_outer("of second", second))
    return Graph(trace(_body))


@subgraph
def build_on(image, config):
    """A subgraph given an image from outside, which its first step only
    annotates: that image is not the subgraph's to delete."""
    return _sc_terminal(config, _sc_note(image))


def on_a_product(seed, config) -> Graph:
    def _body():
        return record(_sc_done, build_on(_sc_source(seed), config))
    return Graph(trace(_body))


def top(builder, seed, config) -> Graph:
    return Graph({(builder, seed, config): []})


@ray.remote(num_cpus=0.1)
def run_pipeline(entity, cfg, pipeline_name, type_tag, builder, seed, config):
    """A cart entry's pipeline in miniature. The executor knows the work of
    a cart entry by this name and these first four arguments."""
    del entity, cfg, pipeline_name, type_tag
    return Graph({(builder, seed, config): []})


class Carted:
    """An object in the cart, as far as the executor looks at one."""

    def __init__(self, stable_hash: str):
        self.stable_hash = self.content_hash = stable_hash

    def __eq__(self, other):
        return isinstance(other, Carted) and other.stable_hash == self.stable_hash

    def __hash__(self):
        return hash(self.stable_hash)


def carted(builder, seed, config, object_id: str = "obj", pipeline: str = "Recipe") -> Graph:
    """`top`, as the work of the cart entry `("stack", object_id, pipeline)`."""
    return Graph({(run_pipeline, Carted(object_id), None, pipeline, "stack", builder, seed, config): []})


def exposed_source(seed) -> Graph:
    """`_sc_source` in a top-level graph: a product."""
    return Graph(trace(lambda: _sc_source(seed)))


@node(private=True)
def _sc_stack(seed: int, *, out: FitsFilePath) -> Produced:
    """A step before the master: its image is the owner's alone."""
    _note("_sc_stack")
    _write(out, seed)
    return Produced(out)


@node(private=True, display="Stack")
def _sc_shown_stack(seed: int, *, out: FitsFilePath) -> Produced:
    """A step before the master that the user is shown."""
    _note("_sc_shown_stack")
    _write(out, seed)
    return Produced(out)


def master_plain(seed, config) -> Graph:
    """_sc_stack ─▶ _sc_terminal in a graph nobody declared."""
    return Graph(trace(lambda: record(_sc_done, _sc_terminal(config, _sc_stack(seed)))))


@subgraph
def build_master(seed, config):
    """_sc_shown_stack ─▶ _sc_middle ─▶ _sc_terminal: the stack is interior
    and shown, so it outlives the subgraph; it is private, so not in the
    output folder."""
    return _sc_terminal(config, _sc_middle(config, _sc_shown_stack(seed)))


@subgraph
def build_private_end(seed, config):
    """A subgraph that ends in a private image."""
    del config
    return _sc_stack(seed)
