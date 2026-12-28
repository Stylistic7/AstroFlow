"""`Quick Look (free tools only)`: the Siril pipeline without the steps
that need the RC Astro tools."""
from types import SimpleNamespace

import pipelines.framework as fw
from pipelines.registry import registered_pipeline_names


def test_quick_look_is_offered():
    assert "Quick Look (free tools only)" in registered_pipeline_names()


def test_without_separation_the_channels_are_merged_as_they_are(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("star separation was reached")
    monkeypatch.setattr(fw, "native_star_separation", never)

    class Merge:
        bxt = True
        def starless(self, mosaic, filter, viewbox, config, entries, polish):
            return [layer for _, _, layer, _ in entries]
        stars = never

    mosaic = SimpleNamespace(filters=("H",), strips=(("a", "b"),))
    channels = {("a", "H"): "channel a", ("b", "H"): "channel b"}
    starless, stars = fw.merged_channels(mosaic, {"a": "A", "b": "B"}, channels, None, None,
                                         merge=Merge(), separate=False)
    assert starless == {"H": ["channel a", "channel b"]}
    assert stars == {}
