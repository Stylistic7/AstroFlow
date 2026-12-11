"""The batch forms of `or_equals` and `get` on the local (head-side) context."""
import context.cache as cache_mod
from context.context import LocalContext


def test_or_equals_many_merges_each_key_and_get_many_reads_them_in_order(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROFLOW_MOCK_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(cache_mod, "cache", None)             # a store opened earlier in this process is not this test's
    monkeypatch.setattr(cache_mod, "durable_cache", None)
    ctx = LocalContext()
    ctx.set(("decisions", "stack", "s1"), {"k0": "old"})
    ctx.or_equals_many({("decisions", "stack", "s1"): {"k1": 1}, ("decisions", "stack", "s2"): {"k2": 2}})
    assert ctx.get_many([("decisions", "stack", "s1"), ("decisions", "stack", "s2"), ("decisions", "stack", "s3")]) == [
        {"k0": "old", "k1": 1}, {"k2": 2}, None]
