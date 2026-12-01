"""The dust record the publish wrap keeps beside a light master
(`products.audit`): the mote models and flat masters the producer was
handed, the model each run was calibrated with, and the reason for every
run that got none."""
from types import SimpleNamespace

from products.audit import MODELS_CARD, RUNS_CARD, dust_audit, dust_cards
from stacks.dust_epochs import Mote, MoteModel

EPOCH = MoteModel.of([Mote(100.0, 200.0, 48.0, (0.1, 0.08, 0.02))], epoch="rig/O:1", final=True, error=0.001)
EMPTY = MoteModel.of([], epoch="rig/O:0", final=True, error=0.0)
REFINED = MoteModel.of([Mote(100.25, 200.5, 46.0, tuple([0.11] * 20 + [0.0]), step=1.0)], epoch="rig/O:1", final=True, error=0.001, run="run-a")


def _run(frame):
    return SimpleNamespace(frames=(frame,), content_hash=f"run-{frame}")


def _flat(sid):
    return SimpleNamespace(filename=f"{sid}.xisf", header={"IMAGETYP": "Master Flat", "STBLHASH": sid})


DARK = SimpleNamespace(filename="dark.fits", header={"IMAGETYP": "Master dark", "STBLHASH": "dark1"})


def _args(stack, *inputs, table=True):
    by_frame = {"a": EPOCH, "b": EPOCH, "e": EMPTY}
    cal = {"sky1": SimpleNamespace(kind="sky"), "star1": SimpleNamespace(kind="star"), "real1": SimpleNamespace()}
    config = SimpleNamespace(
        get_dust_epochs=lambda: SimpleNamespace(model_for=lambda frames: by_frame.get(frames[0])) if table else None,
        get_calibration_stacks=lambda: cal)
    return (stack, config, DARK, *inputs)


def test_a_run_is_corrected_by_the_model_refined_for_it_on_a_sky_flat():
    stack = SimpleNamespace(image_type="light", contents={"r_a": _run("a"), "r_b": _run("b"), "r_d": _run("d"), "r_e": _run("e")})
    audit = dust_audit(_args(stack, _flat("sky1"), REFINED))
    assert audit["flats"] == [{"id": "sky1", "kind": "sky"}] and audit["models"] == [REFINED.summary()]
    assert audit["runs_total"] == 4 and audit["runs_corrected"] == 1
    runs = audit["runs"]
    assert runs["r_a"] == {"content_hash": "run-a", "model": REFINED.content_hash}
    assert runs["r_b"]["why"] == "no model refined for the run among the stack's inputs"
    assert runs["r_d"]["why"] == "the run has no dust map"
    assert runs["r_e"]["why"] == "the epoch has no motes"
    assert dust_cards(audit) == {MODELS_CARD: 1, RUNS_CARD: "1/4"}


def test_the_flat_kind_decides_the_reason():
    """A real flat and a star flat carry the lights' dust already; without
    any flat master there is nothing to fold a shadow into. A refined model
    among the inputs does not make such a run corrected."""
    stack = SimpleNamespace(image_type="light", contents={"r_a": _run("a")})
    for inputs, why in (((_flat("real1"), REFINED), "a real flat carries its own dust"),
                        ((_flat("sky1"), _flat("star1"), REFINED), "a star flat already holds the lights' dust"),
                        ((REFINED,), "no flat master among the stacking inputs")):
        audit = dust_audit(_args(stack, *inputs))
        assert audit["runs_corrected"] == 0 and audit["runs"]["r_a"]["why"] == why
    assert audit["flats"] == [] and dust_cards(audit) == {MODELS_CARD: 1, RUNS_CARD: "0/1"}


def test_the_epochs_own_model_does_not_count_as_a_refined_one():
    stack = SimpleNamespace(image_type="light", contents={"r_a": _run("a")})
    audit = dust_audit(_args(stack, _flat("sky1"), EPOCH))
    assert audit["runs_corrected"] == 0 and audit["runs"]["r_a"]["why"] == "no model refined for the run among the stack's inputs"


def test_no_table_yet_means_no_dust_map():
    stack = SimpleNamespace(image_type="light", contents={"r_a": _run("a")})
    assert dust_audit(_args(stack, _flat("sky1"), table=False))["runs"]["r_a"]["why"] == "the run has no dust map"


def test_only_light_stacks_with_a_config_get_a_record():
    flat_stack = SimpleNamespace(image_type="flat", contents={"r": _run("a")})
    assert dust_audit(_args(flat_stack, _flat("sky1"), REFINED)) is None
    light = SimpleNamespace(image_type="light", contents={"r": _run("a")})
    assert dust_audit((light, DARK)) is None                 # no config among the args
