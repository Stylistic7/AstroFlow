"""`resolve_decision` refreshes each decision's default for the UI with a context
write. Under `batched_decision_writes` (what `dependency_graph.tracing.trace`
opens around a pipeline body) the writes merge in memory and leave in one call."""
import pytest
from frozendict import frozendict

import context as context_pkg
from decisions.decisions import (
    BinaryChoice, DecisionKey, DecisionPoint, batched_decision_writes, resolve_decision,
)


class _Recorder:
    def __init__(self):
        self.calls = []

    def or_equals(self, key, value):
        self.calls.append(("or_equals", key, value))

    def or_equals_many(self, items):
        self.calls.append(("or_equals_many", items))


def _decision(run: str) -> DecisionPoint:
    key = DecisionKey.rotation_outlier("stack-1", run)
    return DecisionPoint(key=key, decision_type=key.decision_type, default_choice=None, title="t",
                         description="d", object_type=key.object_type, object_id=key.parent_stack_id,
                         subject_id=key.subject_id)


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(context_pkg, "context", rec)
    return rec


def test_outside_a_batch_every_decision_is_written_at_once(recorder):
    resolve_decision(_decision("run-a"), frozendict(), default=BinaryChoice.INCLUDE)
    resolve_decision(_decision("run-b"), frozendict(), default=BinaryChoice.INCLUDE)
    assert [c[0] for c in recorder.calls] == ["or_equals", "or_equals"]


def test_a_batch_merges_the_writes_and_sends_them_once_when_it_closes(recorder):
    with batched_decision_writes():
        a = resolve_decision(_decision("run-a"), frozendict(), default=BinaryChoice.INCLUDE)
        b = resolve_decision(_decision("run-b"), frozendict(), default=BinaryChoice.EXCLUDE)
        assert recorder.calls == []                         # nothing has left yet
    assert (a, b) == (BinaryChoice.INCLUDE, BinaryChoice.EXCLUDE)
    assert len(recorder.calls) == 1 and recorder.calls[0][0] == "or_equals_many"
    (items,) = recorder.calls[0][1:]
    (key,) = items
    assert key == ("decisions", "stack", "stack-1")
    assert {d.subject_id: d.default_choice for d in items[key].values()} == {
        "run-a": BinaryChoice.INCLUDE, "run-b": BinaryChoice.EXCLUDE}


def test_an_empty_batch_writes_nothing(recorder):
    with batched_decision_writes():
        pass
    assert recorder.calls == []
