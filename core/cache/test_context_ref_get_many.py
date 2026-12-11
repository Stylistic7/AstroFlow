"""`ContextRef.get_many`: the values not read yet come in one call."""
import cache.context_ref as context_ref
import context as context_pkg
from cache.context_ref import ContextRef


class _Store:
    def __init__(self, values):
        self.values, self.calls = values, []

    def get_many(self, keys):
        self.calls.append(list(keys))
        return [self.values.get(k) for k in keys]

    def __getitem__(self, key):
        self.calls.append(key)
        return self.values[key]


def _refs():
    return [ContextRef(cache_key=("stacks", k, k), content_hash=k) for k in ("a", "b", "c")]


def test_the_unread_values_come_in_one_call_and_are_kept_on_their_handles(monkeypatch):
    store = _Store({("stacks", "a", "a"): "A", ("stacks", "b", "b"): "B", ("stacks", "c", "c"): "C"})
    monkeypatch.setattr(context_ref, "_active_context", None)
    monkeypatch.setattr("context.cache.on_diskcache_node", lambda: False)   # a worker elsewhere: the actor path
    monkeypatch.setattr(context_pkg, "context", store)
    refs = _refs()
    refs[1]._value = "B-already"                             # read before: not fetched again
    assert ContextRef.get_many(refs) == ["A", "B-already", "C"]
    assert store.calls == [[("stacks", "a", "a"), ("stacks", "c", "c")]]
    assert [r.get() for r in refs] == ["A", "B-already", "C"] and store.calls[1:] == []


def test_a_process_with_a_local_store_asks_it_and_never_the_actor(monkeypatch):
    store = _Store({("stacks", "a", "a"): "A", ("stacks", "b", "b"): "B", ("stacks", "c", "c"): "C"})
    monkeypatch.setattr(context_ref, "_active_context", store)
    monkeypatch.setattr(context_pkg, "context", None)                    # the actor path would fail loudly
    assert ContextRef.get_many(_refs()) == ["A", "B", "C"]
    assert store.calls == [[("stacks", "a", "a"), ("stacks", "b", "b"), ("stacks", "c", "c")]]
