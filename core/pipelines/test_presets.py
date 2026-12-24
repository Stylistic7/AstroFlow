"""Parameters belong to the tools; a pipeline offers those of the tools it
reaches; a cart entry that changes some runs a variant of its pipeline, and
a pipeline under its plain name is untouched."""
import ast
import dataclasses
from pathlib import Path

import pytest

import pipelines.framework as fw
import pipelines.registry as registry
from decisions.settings import ProcessingConfig
from decorators import node
from pipelines import parameters, presets
from pipelines.registry import discover_pipelines, get_pipeline, registered_pipeline_names, registered_pipelines
from mosaics.types import Mosaic
from stacks.composite_stack import Stack
from targets.types import Target

BASE = "Siril + GraXpert + OSS Mosaic"
GENTLE = {"nxt.denoise_intensity_hf": 0.5, "nxt.iterations": 1}
CORE = Path(__file__).resolve().parent.parent


@pytest.fixture
def store(monkeypatch):
    held: dict = {}
    monkeypatch.setattr(presets, "stored", lambda: held)
    monkeypatch.setattr(registry, "_PRESETS", {})
    discover_pipelines()
    return held


def _cart(store, overrides=GENTLE, pipeline=BASE) -> str:
    name, record = presets.variant(pipeline, overrides)
    store[name] = record
    return name


# ── the parameters themselves ────────────────────────────────────────────

def test_the_parameters_are_how_to_process_never_what():
    names = set(parameters.defaults())
    assert {"background_pedestal", "background_extraction", "edge_erosion_px", "bxt.sharpen_stars",
            "sxt.overlap", "nxt.iterations", "tiling.overlap_px"} <= names
    assert not names & {"decisions", "calibration_stacks", "dust_epochs", "site_models",
                        "development_settings", "min_frames_in_stack"}
    assert parameters.defaults()["bxt.sharpen_stars"] == ProcessingConfig().bxt.sharpen_stars
    assert set(parameters.defaults(["nxt"])) == {f"nxt.{f.name}" for f in dataclasses.fields(ProcessingConfig().nxt)}


def test_every_parameter_comes_with_help_and_numbers_with_a_range():
    for group in parameters.describe(parameters.GROUPS):
        assert group["title"] and group["parameters"], group
        for p in group["parameters"]:
            assert p["help"].endswith("."), p["name"]
            if isinstance(p["default"], bool) or isinstance(p["default"], str):
                continue
            assert p["low"] is not None and p["low"] <= p["default"], p["name"]
            assert p["high"] is None or p["default"] <= p["high"], p["name"]


def test_the_defaults_did_not_move_when_they_gained_help():
    c = ProcessingConfig()
    assert (c.bxt.sharpen_stars, c.bxt.sharpen_nonstellar, c.bxt.correct_only, c.bxt.ml_version, c.bxt.overlap) == (
        0.25, 0.90, False, 0, 0.2)
    assert (c.sxt.ml_version, c.sxt.overlap) == (0, 0.2)
    assert (c.nxt.denoise_intensity_hf, c.nxt.denoise_intensity_lf, c.nxt.denoise_color_hf, c.nxt.denoise_color_lf,
            c.nxt.frequency_scale, c.nxt.iterations, c.nxt.overlap) == (0.85, 0.60, 0.95, 1.00, 5.0, 2, 0.2)
    assert (c.tiling.overlap_px, c.tiling.blend) == (512, "hann")
    assert (c.edge_erosion_px, c.background_pedestal, c.background_extraction) == (10, 0.005, True)


def test_changes_keep_only_what_differs_in_the_parameter_s_own_type():
    assert parameters.changes({"nxt.iterations": 2, "bxt.sharpen_stars": 0.25}) == {}     # both the defaults
    assert parameters.changes({"edge_erosion_px": 12, "nxt.frequency_scale": 4}) == {
        "edge_erosion_px": 12, "nxt.frequency_scale": 4.0}
    assert type(parameters.changes({"nxt.frequency_scale": 4})["nxt.frequency_scale"]) is float


@pytest.mark.parametrize("overrides, wrong", [
    ({"nxt.strength": 0.5}, "'nxt.strength' is not a processing parameter"),
    ({"decisions": {}}, "'decisions' is not a processing parameter"),
    ({"nxt.iterations": 1.5}, "nxt.iterations takes a int"),
    ({"nxt.iterations": True}, "nxt.iterations takes a int"),
    ({"background_extraction": 0}, "background_extraction takes a bool"),
    ({"bxt.sharpen_stars": "0.3"}, "bxt.sharpen_stars takes a float"),
    ({"bxt.sharpen_stars": 0.9}, "bxt.sharpen_stars must be between 0.0 and 0.7"),
    ({"nxt.iterations": 0}, "nxt.iterations must be between 1 and 5"),
    ({"tiling.blend": "box"}, "tiling.blend is one of hann, edt"),
])
def test_a_wrong_parameter_is_refused_by_name(overrides, wrong):
    with pytest.raises(ValueError, match=wrong):
        parameters.changes(overrides)


def test_no_changes_is_the_same_config_and_a_change_moves_only_its_own_group():
    config = ProcessingConfig()
    assert parameters.with_parameters(config, {}) is config
    changed = parameters.with_parameters(config, parameters.changes(GENTLE))
    assert (changed.nxt.denoise_intensity_hf, changed.nxt.iterations) == (0.5, 1)
    assert changed.nxt.denoise_color_hf == config.nxt.denoise_color_hf
    # Every other group is untouched, so the nodes keyed on them keep their keys.
    assert (changed.bxt, changed.sxt, changed.tiling) == (config.bxt, config.sxt, config.tiling)
    assert (hash(changed.bxt), hash(changed.sxt)) == (hash(config.bxt), hash(config.sxt))
    assert hash(changed.nxt) != hash(config.nxt)
    top = parameters.with_parameters(config, {"background_extraction": False, "edge_erosion_px": 0})
    assert (top.background_extraction, top.edge_erosion_px, top.nxt) == (False, 0, config.nxt)


# ── a pipeline offers the parameters of the tools it reaches ─────────────

@node(parameters=("nxt",))
def _denoise(x: int) -> int:
    return x


@node(parameters=("bxt", "tiling"))
def _sharpen(x: int) -> int:
    return x


@node
def _plain(x: int) -> int:
    return x


def test_a_node_s_groups_are_noted_whenever_its_key_is_computed_and_only_while_asked():
    _denoise.call_key(1)                                        # nobody asking: nothing kept anywhere
    with parameters.recording() as read:
        assert read == set()
        _plain.call_key(1)
        assert read == set()
        _denoise.call_key(1)
        _sharpen.call_key(2)
    assert read == {"nxt", "bxt", "tiling"}
    with parameters.recording() as again:
        pass
    assert again == set()


def test_a_pipeline_offers_what_its_trace_reaches_in_the_panel_s_order():
    def recipe(entity, config):
        _sharpen(entity)
        return _denoise(_plain(entity))

    assert parameters.groups_read(recipe, 1, ProcessingConfig()) == ["bxt", "nxt", "tiling"]
    assert parameters.groups_read(lambda entity, config: _plain(entity), 1, ProcessingConfig()) == []


def test_a_group_the_pipeline_sets_itself_is_not_offered():
    def recipe(entity, config):
        parameters.fix(("bxt",))
        _sharpen(entity)
        return _denoise(entity)

    assert parameters.groups_read(recipe, 1, ProcessingConfig()) == ["nxt", "tiling"]
    parameters.fix(("nxt",))                                    # nobody asking: nothing kept
    assert parameters.groups_read(lambda entity, config: _denoise(entity), 1, ProcessingConfig()) == ["nxt"]


def test_the_pipelines_that_switch_background_extraction_off_do_not_offer_it(monkeypatch):
    import pipelines.framework as framework
    from stacks.composite_stack import Stack
    reads = []

    def master(stack, config):
        reads.append(config.background_extraction)
        parameters.note(("pedestal", "extraction"))

    monkeypatch.setattr(framework, "pipeline", lambda name, processes, home=None: (lambda fn: fn))
    off, *_ = framework.register("without", master, panel_graxpert=False)
    on, *_ = framework.register("with", master)
    assert parameters.groups_read(off, None, ProcessingConfig()) == ["pedestal"]
    assert parameters.groups_read(on, None, ProcessingConfig()) == ["pedestal", "extraction"]
    assert reads == [False, True]


_PARAMETER_OF = {"background_pedestal": "pedestal", "background_extraction": "extraction",
                 "edge_erosion_px": "placement", "bxt": "bxt", "sxt": "sxt", "nxt": "nxt", "tiling": "tiling"}


def _undeclared_readers() -> list[str]:
    """Nodes whose key reads a parameter (in their `cache_key_narrow`) without naming its group."""
    offenders = []
    for path in CORE.rglob("*.py"):
        if path.name.startswith("test_") or ".venv" in path.parts or "node_modules" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        functions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
        for fn in functions.values():
            for d in fn.decorator_list:
                if not (isinstance(d, ast.Call) and ast.unparse(d.func) == "node"):
                    continue
                keywords = {k.arg: k.value for k in d.keywords}
                narrow = functions.get(ast.unparse(keywords["cache_key_narrow"])) if "cache_key_narrow" in keywords else None
                if narrow is None:
                    continue
                read = {_PARAMETER_OF[a.attr] for a in ast.walk(narrow)
                        if isinstance(a, ast.Attribute) and ast.unparse(a.value) == "config" and a.attr in _PARAMETER_OF}
                declared = set(ast.literal_eval(keywords["parameters"])) if "parameters" in keywords else set()
                if not read <= declared:
                    offenders.append(f"{path.relative_to(CORE)}:{fn.lineno} {fn.name} reads {sorted(read - declared)}")
    return offenders


def test_every_node_that_keys_on_a_parameter_names_its_group():
    assert _undeclared_readers() == []


def test_the_groups_nodes_name_all_exist():
    named = set()
    for path in CORE.rglob("*.py"):
        if ".venv" in path.parts or "node_modules" in path.parts or path.name.startswith("test_"):
            continue
        text = path.read_text()
        if "parameters=(" not in text:
            continue
        for d in ast.walk(ast.parse(text)):
            if isinstance(d, ast.Call) and ast.unparse(d.func) == "node":
                for k in d.keywords:
                    if k.arg == "parameters":
                        named |= set(ast.literal_eval(k.value))
    assert named and named <= set(parameters.GROUPS)
    assert named == set(parameters.GROUPS)                      # and no group is offered by nothing


# ── a variant: a pipeline run with some parameters changed ───────────────

def test_a_variant_s_name_is_its_pipeline_and_a_digest_of_the_changes():
    assert presets.variant(BASE, {}) == (BASE, None)
    assert presets.variant(BASE, {"nxt.iterations": 2}) == (BASE, None)       # the default: no variant at all
    name, record = presets.variant(BASE, GENTLE)
    assert name.startswith(f"{BASE} [") and name.endswith("]") and len(name) == len(BASE) + 9
    assert record == {"pipeline": BASE, "parameters": parameters.changes(GENTLE)}
    assert name == presets.variant(BASE, dict(reversed(GENTLE.items())))[0]
    assert name != presets.variant(BASE, {**GENTLE, "nxt.iterations": 3})[0]


def test_a_variant_lives_as_long_as_a_cart_entry_names_it():
    a, ra = presets.variant(BASE, GENTLE)
    b, rb = presets.variant(BASE, {"edge_erosion_px": 0})
    cart = [("mosaic", "m1", a), ("mosaic", "m1", BASE), ("target", "t1", a)]
    assert presets.in_use({a: ra, b: rb}, cart) == {a: ra}
    assert presets.in_use({a: ra, b: rb}, []) == {}


def test_a_variant_runs_for_everything_its_pipeline_processes_and_is_not_listed(store):
    before = registered_pipeline_names()
    name = _cart(store)
    assert registered_pipeline_names() == before                # the cart menu lists pipelines, not variants
    offered = registered_pipelines()
    for cls in (Stack, Target, Mosaic):
        assert offered[(name, cls)]._pipeline_name == name
        assert get_pipeline(name, cls) is offered[(name, cls)]          # built once
        assert offered[(BASE, cls)] is registry._REGISTRY[(BASE, cls)]  # the pipeline itself is as it was


def test_a_variant_runs_its_pipeline_s_recipe_with_its_parameters(store, monkeypatch):
    seen = []
    monkeypatch.setattr(fw, "foreign_post_processed_master", lambda s, c, op: seen.append(c))
    monkeypatch.setattr(fw, "is_foreign", lambda s: True)
    name = _cart(store)
    config = ProcessingConfig()
    get_pipeline(name, Stack)._function(object(), config)
    get_pipeline(BASE, Stack)._function(object(), config)
    assert (seen[0].nxt.denoise_intensity_hf, seen[0].nxt.iterations) == (0.5, 1)
    assert seen[0].bxt == config.bxt
    assert seen[1] is config                                            # the plain name: the very config given


def test_a_pipeline_under_its_plain_name_never_reads_the_variants(store, monkeypatch):
    monkeypatch.setattr(presets, "stored", lambda: (_ for _ in ()).throw(AssertionError("read")))
    assert get_pipeline(BASE, Mosaic) is registry._REGISTRY[(BASE, Mosaic)]
    assert BASE in registered_pipeline_names()


def test_a_variant_no_cart_entry_names_is_no_longer_a_pipeline(store):
    name = _cart(store)
    assert get_pipeline(name, Mosaic)
    del store[name]
    with pytest.raises(KeyError, match="No pipeline registered"):
        get_pipeline(name, Mosaic)


def test_two_variants_of_one_pipeline_stand_side_by_side(store):
    a = _cart(store)
    b = _cart(store, {"edge_erosion_px": 0})
    assert a != b
    assert get_pipeline(a, Mosaic) is not get_pipeline(b, Mosaic)
