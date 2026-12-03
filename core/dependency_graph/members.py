"""The members of a cart item a pipeline run left unfinished, recorded when
the run concludes and read when the item is identified again.

A pipeline over a composite object, a Sky over every stack of a filter, is
traced as one graph, and the graph's rule is that a node whose ancestor
failed is skipped (`dependency_graph.py`): one master that cannot be made
would keep the whole sky from publishing, pass after pass. The sky's way out
is to hold such a member off until its master lands (`allsky/sky.py`), which
needs this record. When a run concludes (`GraphRuntime`'s `concluded_fn`),
every node that did not succeed is attributed to the one member whose
identity its arguments or its ancestors carry, and the members are written
under the item and the pipeline. The next run that lands a member's work
overwrites the record, so a member is held off only while its last run left
it unfinished.
"""
from __future__ import annotations

from cache.types import NeverRun
from context import context
from dependency_graph.classes import Node, Skipped
from dependency_graph.preflight import _op_name

UNFINISHED = "unfinished"


def identity_of(graph, node):
    """The identity-bearing object (a Stack, Target, Mosaic, Sky) a node's
    literal args carry, or the first one found up its dependency chain. The
    tracer keeps literals on the node and strips its dependencies onto the
    graph's edges, so `stack_files(stack, config, *cal_masters)` with `stack`
    a dependency has `args = (config,)` and the stack one edge up."""
    for a in node.args:
        if hasattr(a, "stable_hash"):
            return a
    for d in graph.get(node, []) or ():
        if isinstance(d, Node):
            found = identity_of(graph, d)
            if found is not None:
                return found
    return None


def identities_of(graph, node) -> set[str]:
    """Every identity a node's work is for, by stable hash: its own literal
    args', or else the first identity up each dependency branch. A node with
    several (a run's completion sentinel over every terminal) is nobody's."""
    own = {str(a.stable_hash) for a in node.args if hasattr(a, "stable_hash")}
    if own:
        return own
    found: set[str] = set()
    for d in graph.get(node, []) or ():
        if isinstance(d, Node):
            found |= identities_of(graph, d)
    return found


def unfinished_key(type_tag: str, stable_hash: str, pipeline: str) -> tuple:
    return (UNFINISHED, type_tag, stable_hash, pipeline)


def unfinished_members(graph, results, entity) -> dict[str, dict]:
    """Every identity other than `entity`'s whose nodes in the run did not all
    succeed, by stable hash: the op that raised and its error, or else the op
    that was skipped when the failure was attributed elsewhere (a calibration
    master shared with other stacks, which is listed too). Readers pick the
    members they know from it."""
    members: dict[str, dict] = {}
    for node in graph:
        result = results.get(node, NeverRun)
        failed = isinstance(result, Exception)
        if not failed and result is not Skipped and result is not NeverRun:
            continue
        owners = identities_of(graph, node) - {str(entity.stable_hash)}
        if len(owners) != 1:
            continue
        (owner,) = owners
        if owner not in members or (failed and not members[owner]["failed"]):
            error = str(result).strip().splitlines()[-1][:300] if failed else ""
            members[owner] = {"op": _op_name(node), "failed": failed, "error": error}
    return members


def store_unfinished_members(entity, pipeline: str, type_tag: str, graph, results) -> None:
    """A pipeline run's `Graph.concluded_fn` (`compute_graph.run_pipeline`)."""
    unfinished = unfinished_members(graph, results, entity)
    context[unfinished_key(type_tag, entity.stable_hash, pipeline)] = unfinished
    if unfinished:
        print(f"### unfinished members of {type_tag} {entity.stable_hash} after {pipeline}: "
              + ", ".join(f"{k} ({v['op']})" for k, v in sorted(unfinished.items())))
