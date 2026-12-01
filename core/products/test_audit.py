"""The dust record the publish wrap keeps beside a light master
(`products.audit`): the mote models the producer carried, the model each
run resolved to, and the reason for every run that got none."""
from types import SimpleNamespace

from products.audit import MODELS_CARD, RUNS_CARD, dust_audit, dust_cards
from stacks.dust_epochs import Mote, MoteModel
from stacks.types import FilenameDependency, StackIdDependency

MODEL = MoteModel.of([Mote(100.0, 200.0, 48.0, (0.1, 0.08, 0.02))], epoch="rig/O:1", final=True, error=0.001)
EMPTY = MoteModel.of([], epoch="rig/O:0", final=True, error=0.0)
REFINED = MoteModel.of([Mote(100.25, 200.5, 46.0, tuple([0.11] * 20 + [0.0]), step=1.0)], epoch="rig/O:1", final=True, error=0.001, run="run-sky")


def _run(frame, flat=None, external=False):
    deps = {"flat": StackIdDependency(flat)} if flat else ({"flat": FilenameDependency("/lights/MasterFlat.fit")} if external else {})
    return SimpleNamespace(frames=(frame,), dependencies=deps, content_hash=f"run-{frame}")


def _args(stack, *models, table=True):
    by_frame = {"sky": MODEL, "a": MODEL, "b": MODEL, "c": MODEL, "e": EMPTY, "f": MODEL, "g": MODEL}
    cal = {"sky1": SimpleNamespace(kind="sky"), "star1": SimpleNamespace(kind="star"), "real1": SimpleNamespace()}
    config = SimpleNamespace(
        get_dust_epochs=lambda: SimpleNamespace(model_for=lambda frames: by_frame.get(frames[0])) if table else None,
        get_calibration_stacks=lambda: cal)
    return (stack, config, SimpleNamespace(filename="dark.fits"), *models)


def test_every_run_resolves_to_its_model_or_a_reason():
    stack = SimpleNamespace(image_type="light", contents={
        "r_sky": _run("sky", "sky1"), "r_real": _run("b", "real1"), "r_star": _run("c", "star1"),
        "r_nomap": _run("d", "sky1"), "r_empty": _run("e", "sky1"), "r_ext": _run("f", external=True), "r_noflat": _run("g")})
    audit = dust_audit(_args(stack, REFINED))
    assert audit["models"] == [REFINED.summary()] and audit["runs_total"] == 7 and audit["runs_corrected"] == 1
    runs = audit["runs"]
    assert runs["r_sky"] == {"flat": "sky1", "flat_kind": "sky", "model": REFINED.content_hash}
    assert runs["r_real"]["why"] == "a real flat carries its own dust" and runs["r_real"]["model"] is None
    assert runs["r_star"]["why"] == "a star flat already holds the lights' dust"
    assert runs["r_nomap"]["why"] == "the run has no dust map"
    assert runs["r_empty"]["why"] == "the epoch has no motes"
    assert runs["r_ext"] == {"flat": None, "flat_kind": "external", "model": None, "why": "an external master flat carries its own dust"}
    assert runs["r_noflat"]["why"] == "no flat"
    assert dust_cards(audit) == {MODELS_CARD: 1, RUNS_CARD: "1/7"}


def test_a_model_the_stack_did_not_carry_is_not_claimed():
    """A sky-flat run whose epoch has motes but for which no refined model
    reached the stacker (`carries_motes` refused it: a star flat elsewhere
    in the plan) is recorded as uncorrected, with that reason — never as
    corrected; the epoch's own model among the inputs does not count."""
    stack = SimpleNamespace(image_type="light", contents={"r": _run("a", "sky1")})
    for args in (_args(stack), _args(stack, MODEL)):
        audit = dust_audit(args)
        assert audit["runs_corrected"] == 0
        assert audit["runs"]["r"]["why"] == "no model refined for the run among the stack's inputs (a star flat in its plan)"
    assert dust_cards(audit) == {MODELS_CARD: 1, RUNS_CARD: "0/1"}


def test_no_table_yet_means_no_dust_map():
    stack = SimpleNamespace(image_type="light", contents={"r": _run("a", "sky1")})
    assert dust_audit(_args(stack, MODEL, table=False))["runs"]["r"]["why"] == "the run has no dust map"


def test_only_light_stacks_with_a_config_get_a_record():
    flat_stack = SimpleNamespace(image_type="flat", contents={"r": _run("a")})
    assert dust_audit(_args(flat_stack, MODEL)) is None
    light = SimpleNamespace(image_type="light", contents={"r": _run("a")})
    assert dust_audit((light, SimpleNamespace(filename="x.fits"))) is None     # no config among the args
