"""A process beside the canonical diskcache reads it directly; every other process,
and any process before its lazy Ray connect, reads through the ContextActor.
Writes always go to the actor."""
import sys

import ray

import context.cache as cache_mod
from context.context import Context

# The package attribute `context.context` is the Context INSTANCE (its __init__ rebinds
# it), so a dotted monkeypatch would write through it to the live store: patch the module.
_cc = sys.modules["context.context"]


def test_before_ray_is_up_the_answer_is_no_and_is_not_remembered(monkeypatch):
    monkeypatch.setattr(cache_mod, "_ON_DISKCACHE_NODE", None)
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    assert cache_mod.on_diskcache_node() is False
    assert cache_mod._ON_DISKCACHE_NODE is None


class _LocalStore:
    """Stands in for `local_context`: setting attributes on the real one would
    write them to the store."""
    def get(self, key, default_value=None):
        return ("local", key, default_value)

    def get_many(self, keys):
        return [("local", k) for k in keys]


def test_on_the_diskcache_node_a_read_never_touches_the_actor(monkeypatch):
    monkeypatch.setattr(_cc, "on_diskcache_node", lambda: True)
    monkeypatch.setattr(_cc, "local_context", _LocalStore())
    monkeypatch.setattr(Context, "_actor", lambda self: (_ for _ in ()).throw(AssertionError("actor used")))
    c = Context()
    assert c.get("k", 7) == ("local", "k", 7)
    assert c.get_many(["a", "b"]) == [("local", "a"), ("local", "b")]


def test_elsewhere_reads_and_all_writes_go_to_the_actor(monkeypatch):
    monkeypatch.setattr(_cc, "on_diskcache_node", lambda: False)
    calls = []

    class _Fake:
        def __getattr__(self, name):
            class _R:
                def remote(_s, *a, **k):
                    calls.append(name)
                    return None
            return _R()
    monkeypatch.setattr(Context, "_actor", lambda self: _Fake())
    monkeypatch.setattr(ray, "get", lambda x: x)
    c = Context()
    c.get("k")
    c.or_equals_many({"k": {}})
    assert calls == ["get", "or_equals_many"]


def test_on_the_node_a_write_still_goes_to_the_actor(monkeypatch):
    monkeypatch.setattr(_cc, "on_diskcache_node", lambda: True)
    calls = []

    class _Fake:
        def __getattr__(self, name):
            class _R:
                def remote(_s, *a, **k):
                    calls.append(name)
                    return None
            return _R()
    monkeypatch.setattr(Context, "_actor", lambda self: _Fake())
    monkeypatch.setattr(ray, "get", lambda x: x)
    Context().set("k", 1)
    assert calls == ["set"]
