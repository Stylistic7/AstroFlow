"""End-to-end test: a @node function's run leaves a record in context (when,
where, how long, its structlog output), under the key its result is cached
under, and a later pass that finds the result in the cache leaves it alone."""
import structlog

import pytest

from context import context
from decorators import node
from dependency_graph import Graph, Node, run_graph
from dependency_graph.logging import node_report, run_key

log = structlog.get_logger()


@node
def task_with_logs(x: int) -> int:
    log.info("Starting computation", input=x)
    log.debug("Debug detail", step="multiply")
    result = x * 2
    log.warning("Large result", result=result)
    return result


@node
def task_that_fails(x: int) -> int:
    log.info("About to fail", input=x)
    raise ValueError("something went wrong")


def _run(func, *args) -> dict:
    return context[run_key(*func.call_key(*args))]


def test_node_captures_structured_logs(test_context):
    task_node = Node(task_with_logs, 21)
    graph = Graph({task_node: {}})
    run_graph(graph)

    logs = _run(task_with_logs, 21)["logs"]
    assert len(logs) == 3

    assert logs[0]["event"] == "Starting computation"
    assert logs[0]["level"] == "info"
    assert logs[0]["input"] == "21", "kept as bounded text"

    assert logs[1]["event"] == "Debug detail"
    assert logs[1]["level"] == "debug"
    assert logs[1]["step"] == "multiply"

    assert logs[2]["event"] == "Large result"
    assert logs[2]["level"] == "warning"
    assert logs[2]["result"] == "42"

    for entry in logs:
        assert "timestamp" in entry


def test_node_captures_logs_on_exception(test_context):
    task_node = Node(task_that_fails, 5)
    graph = Graph({task_node: {}})
    run_graph(graph)

    run = _run(task_that_fails, 5)
    assert "something went wrong" in run["exception"]
    assert "ValueError" in run["stack_trace"], "the worker's own traceback"
    logs = run["logs"]
    assert len(logs) >= 1
    assert logs[0]["event"] == "About to fail"
    assert logs[0]["input"] == "5"


def test_the_record_is_of_the_run_that_made_the_result(test_context):
    run_graph(Graph({Node(task_with_logs, 7): {}}))
    first = _run(task_with_logs, 7)
    assert first["host"] and first["elapsed_s"] >= 0 and "exception" not in first

    run_graph(Graph({Node(task_with_logs, 7): {}}))          # found in the cache: not run
    assert _run(task_with_logs, 7) == first

    report = node_report(context, "no-such-node", "/".join(task_with_logs.call_key(7)))
    assert report["at"] == first["at"] and len(report["logs"]) == 3
    assert node_report(context, "no-such-node") is None


def test_a_steps_status_is_written_once_and_not_again_while_it_stands(test_context, monkeypatch):
    """A write is a round trip to the context actor; a pass over work made
    before finds every status as it left it and writes none."""
    from dependency_graph import workflow_graph_adapter as adapter
    from dependency_graph.visual_graph import node_to_id
    step = Node(task_with_logs, 5)
    written = []
    kept = type(context).set
    monkeypatch.setattr(type(context), "set", lambda self, key, value: written.append(key) or kept(self, key, value))
    adapter.store_node_status(step, 10)
    adapter.store_node_status(step, 10)
    assert written == [("node_status", node_to_id(step))]
    adapter.store_node_status(step, ValueError("it failed this time"))
    assert len(written) == 2 and "it failed this time" in context[("node_status", node_to_id(step))]["exception"]
