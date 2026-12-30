"""The evictable cache is the head's alone; a worker keeps only machine
configuration, in its durable store."""
import pytest

from context import cache as cache_mod


def test_a_worker_cannot_open_the_evictable_cache(monkeypatch):
    """Off the head, `get_cache` raises instead of opening a private copy of
    the head's cache path — the silent fork of cluster state that put 170k
    @node results on the MacBook's disk (2026-09-14)."""
    monkeypatch.setattr(cache_mod, "_hosts_evictable_cache", lambda: False)
    monkeypatch.setattr(cache_mod, "cache", None)
    with pytest.raises(RuntimeError, match="ContextActor"):
        cache_mod.get_cache()


def test_a_worker_still_gets_its_durable_store(monkeypatch, tmp_path):
    """The guard is on the evictable cache only: a worker opens its durable
    store, where its machine configuration lives."""
    evictable = str(tmp_path / "evictable")
    monkeypatch.setenv("ASTROFLOW_MOCK_CACHE", evictable)
    monkeypatch.setattr(cache_mod, "_hosts_evictable_cache", lambda: False)
    monkeypatch.setattr(cache_mod, "cache", None)
    monkeypatch.setattr(cache_mod, "durable_cache", None)
    durable = cache_mod.get_durable_cache()
    assert durable.directory == evictable + "_durable"
    with pytest.raises(RuntimeError):
        cache_mod.get_cache()


def test_machine_role_lives_in_the_durable_store(test_context):
    from context import get_durable_cache
    from state.network_settings import mark_role_chosen, role_has_been_chosen, _ROLE_CHOSEN_KEY
    get_durable_cache().delete(_ROLE_CHOSEN_KEY)
    assert not role_has_been_chosen()
    mark_role_chosen()
    assert role_has_been_chosen()
    assert get_durable_cache()[_ROLE_CHOSEN_KEY] is True
