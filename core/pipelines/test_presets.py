"""A preset is a pipeline with some processing parameters changed, offered
as a pipeline of its own; a pipeline under its plain name is untouched."""
import pytest

import pipelines.framework as fw
import pipelines.registry as registry
from decisions.settings import ProcessingConfig
from pipelines import presets
from pipelines.registry import discover_pipelines, get_pipeline, registered_pipeline_names, registered_pipelines
from mosaics.types import Mosaic
from stacks.composite_stack import Stack
from targets.types import Target

BASE = "Siril + GraXpert + OSS Mosaic"
GENTLE = {"nxt.denoise_intensity_hf": 0.5, "nxt.iterations": 1}


@pytest.fixture
def store(monkeypatch):
    held: dict = {}
    monkeypatch.setattr(presets, "stored", lambda: held)
    monkeypatch.setattr(registry, "_PRESETS", {})
    discover_pipelines()
    return held


def _add(store, label="gentle NXT", overrides=GENTLE, pipeline=BASE) -> str:
    name, preset = presets.create(pipeline, label, overrides, {n for n, _ in registry._REGISTRY})
    store[name] = preset
    return name


# ── parameters ───────────────────────────────────────────────────────────

def test_the_parameters_are_how_to_process_never_what():
    names = set(presets.parameters())
    assert {"background_pedestal", "background_extraction", "edge_erosion_px", "bxt.sharpen_stars",
            "sxt.overlap", "nxt.iterations", "tiling.overlap_px"} <= names
    assert not names & {"decisions", "calibration_stacks", "dust_epochs", "site_models",
                        "development_settings", "min_frames_in_stack"}
    assert presets.parameters()["bxt.sharpen_stars"] == ProcessingConfig().bxt.sharpen_stars


def test_changes_keep_only_what_differs_in_the_parameter_s_own_type():
    assert presets.changes({"nxt.iterations": 2, "bxt.sharpen_stars": 0.25}) == {}       # both the defaults
    assert presets.changes({"edge_erosion_px": 12, "nxt.frequency_scale": 4}) == {
        "edge_erosion_px": 12, "nxt.frequency_scale": 4.0}
    assert type(presets.changes({"nxt.frequency_scale": 4})["nxt.frequency_scale"]) is float


@pytest.mark.parametrize("overrides, wrong", [
    ({"nxt.strength": 0.5}, "'nxt.strength' is not a processing parameter"),
    ({"decisions": {}}, "'decisions' is not a processing parameter"),
    ({"nxt.iterations": 1.5}, "nxt.iterations takes a int"),
    ({"nxt.iterations": True}, "nxt.iterations takes a int"),
    ({"background_extraction": 0}, "background_extraction takes a bool"),
    ({"bxt.sharpen_stars": "0.3"}, "bxt.sharpen_stars takes a float"),
    ({"tiling.blend": 3}, "tiling.blend takes a str"),
])
def test_a_wrong_parameter_is_refused_by_name(overrides, wrong):
    with pytest.raises(ValueError, match=wrong):
        presets.changes(overrides)


def test_no_changes_is_the_same_config_and_a_change_moves_only_its_own_group():
    config = ProcessingConfig()
    assert presets.with_parameters(config, {}) is config
    changed = presets.with_parameters(config, presets.changes(GENTLE))
    assert (changed.nxt.denoise_intensity_hf, changed.nxt.iterations) == (0.5, 1)
    assert changed.nxt.denoise_color_hf == config.nxt.denoise_color_hf
    # Every other group is untouched, so the nodes keyed on them keep their keys.
    assert (changed.bxt, changed.sxt, changed.tiling) == (config.bxt, config.sxt, config.tiling)
    assert (hash(changed.bxt), hash(changed.sxt)) == (hash(config.bxt), hash(config.sxt))
    assert hash(changed.nxt) != hash(config.nxt)
    assert changed.background_pedestal == config.background_pedestal
    top = presets.with_parameters(config, {"background_extraction": False, "edge_erosion_px": 0})
    assert (top.background_extraction, top.edge_erosion_px, top.nxt) == (False, 0, config.nxt)


def test_a_name_means_one_set_of_values():
    a = presets.name_of(BASE, "gentle NXT", presets.changes(GENTLE))
    assert a == presets.name_of(BASE, "gentle NXT", presets.changes(dict(reversed(GENTLE.items()))))
    assert a.startswith(f"{BASE} [gentle NXT ") and a.endswith("]")
    assert a != presets.name_of(BASE, "gentle NXT", presets.changes({**GENTLE, "nxt.iterations": 3}))


@pytest.mark.parametrize("pipeline, label, overrides, wrong", [
    ("No Such Pipeline", "x", GENTLE, "no pipeline named"),
    (BASE, "  ", GENTLE, "needs a label"),
    (BASE, "a/b", GENTLE, "needs a label"),
    (BASE, "a [b]", GENTLE, "needs a label"),
    (BASE, "same", {"nxt.iterations": 2}, "nothing differs"),
])
def test_a_preset_that_cannot_be_made_says_why(store, pipeline, label, overrides, wrong):
    with pytest.raises(ValueError, match=wrong):
        _add(store, label, overrides, pipeline)


# ── a preset as a pipeline ───────────────────────────────────────────────

def test_a_preset_is_offered_for_everything_its_pipeline_processes(store):
    before = registered_pipeline_names()
    name = _add(store)
    assert registered_pipeline_names() == before | {name}
    offered = registered_pipelines()
    for cls in (Stack, Target, Mosaic):
        assert offered[(name, cls)]._pipeline_name == name
        assert get_pipeline(name, cls) is offered[(name, cls)]          # built once
        assert offered[(BASE, cls)] is registry._REGISTRY[(BASE, cls)]  # the pipeline itself is as it was


def test_a_preset_runs_its_pipeline_s_recipe_with_its_parameters(store, monkeypatch):
    seen = []
    monkeypatch.setattr(fw, "foreign_post_processed_master", lambda s, c, op: seen.append(c))
    monkeypatch.setattr(fw, "is_foreign", lambda s: True)
    name = _add(store)
    config = ProcessingConfig()
    get_pipeline(name, Stack)._function(object(), config)
    get_pipeline(BASE, Stack)._function(object(), config)
    assert (seen[0].nxt.denoise_intensity_hf, seen[0].nxt.iterations) == (0.5, 1)
    assert seen[0].bxt == config.bxt
    assert seen[1] is config                                            # the plain name: the very config given


def test_a_pipeline_under_its_plain_name_never_reads_the_presets(store, monkeypatch):
    monkeypatch.setattr(presets, "stored", lambda: (_ for _ in ()).throw(AssertionError("read")))
    assert get_pipeline(BASE, Mosaic) is registry._REGISTRY[(BASE, Mosaic)]


def test_a_deleted_preset_is_no_longer_a_pipeline(store):
    name = _add(store)
    assert get_pipeline(name, Mosaic)
    del store[name]
    assert name not in registered_pipeline_names()
    with pytest.raises(KeyError, match="No pipeline registered"):
        get_pipeline(name, Mosaic)


def test_two_presets_of_one_pipeline_stand_side_by_side(store):
    a = _add(store)
    b = _add(store, "no erosion", {"edge_erosion_px": 0})
    assert a != b and {a, b} <= registered_pipeline_names()
    assert get_pipeline(a, Mosaic) is not get_pipeline(b, Mosaic)
