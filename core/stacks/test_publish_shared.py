"""The masters a cluster stands behind in a shared output folder
(`stacks.publish_shared`): which ones, and what each says about itself."""
from pathlib import Path

from frozendict import frozendict

from decisions.decisions import DecisionKey, DecisionOverride, DecisionType, ObjectType
from file_io.sidecar import get_section
from stacks.publish_shared import lendable, withheld_stacks
from testing.shared_masters import declare_identity, describe_for_coadd, solved_master_metadata, write_shared_master

NO_CONCERNS = (lambda sid: [])


def test_a_master_is_lent_once_it_can_be_weighted_and_says_what_it_is(tmp_path):
    out = tmp_path / "out"
    m1 = write_shared_master(out / "post_stack_calibrate" / ("1" * 16 + ".fits"),
                             call_hash="1" * 16, stable_hash="s" * 16, observer="Stylistic7")
    ui_stacks = {"s" * 16: {"oldest_date": "2026-09-01 03:00:00", "newest_date": "2026-10-02 05:00:00",
                            "integration": 7200.0, "filenames": ["a", "b", "c", "d", "e", "f"]}}
    masters = [("s" * 16, "Siril", Path(m1.filename))]
    # The share gate first: a master with no measured PSF and no flux
    # calibration is not lent (metadata/share_gate.py says why) ...
    assert lendable(out, masters, ui_stacks, NO_CONCERNS) == []
    # ... and neither is one that does not say what it is (stacks/master_identity.py):
    # whoever received it could not key their work as we key ours.
    describe_for_coadd(Path(m1.filename))
    assert lendable(out, masters, ui_stacks, NO_CONCERNS) == []
    assert get_section(Path(m1.filename), "shared") is None
    declare_identity(Path(m1.filename))
    assert lendable(out, masters, ui_stacks, NO_CONCERNS) == ["post_stack_calibrate/" + "1" * 16 + ".fits"]
    shared = get_section(Path(m1.filename), "shared")
    assert shared["observer"] == "Stylistic7" and shared["integration_s"] == 7200.0 and shared["n_frames"] == 6
    assert shared["pipeline"] == "Siril" and shared["oldest_date"] == "2026-09-01 03:00:00"

    # Asked again, nothing is written.
    sidecar = Path(str(m1.filename) + ".json")
    before = sidecar.stat().st_mtime_ns
    assert lendable(out, masters, ui_stacks, NO_CONCERNS) == ["post_stack_calibrate/" + "1" * 16 + ".fits"]
    assert sidecar.stat().st_mtime_ns == before


def test_an_unstamped_master_or_one_outside_the_output_folder_is_not_lent(tmp_path):
    out = tmp_path / "out"
    meta = solved_master_metadata(out / "u.fits", call_hash="u" * 16, stable_hash="s" * 16)
    del meta.header["PIPEHASH"]
    write_shared_master(out / "u.fits", meta)
    assert lendable(out, [("s" * 16, "Siril", out / "u.fits")], {}, NO_CONCERNS) == []
    elsewhere = write_shared_master(tmp_path / "private" / "p.fits", call_hash="p" * 16, stable_hash="s" * 16)
    describe_for_coadd(Path(elsewhere.filename))
    declare_identity(Path(elsewhere.filename))
    assert lendable(out, [("s" * 16, "Siril", Path(elsewhere.filename))], {}, NO_CONCERNS) == []


def test_what_is_quarantined_or_kept_out_of_mosaics_stays_home():
    """A quarantine reaches the group only as a master that is not there."""
    from decisions.helpers import exclude
    from mosaics.identification import STANDALONE
    targets = {"t1": {"stack_ids": ["a", "b"]}, "t2": {"stack_ids": ["c"]}, "t3": {"stack_ids": ["d"]},
               "t4": {"stack_ids": ["e"]}}
    mosaics = {"m": {"target_ids": ["t2"]}}
    overrides = frozendict(
        exclude(DecisionKey.quarantine(ObjectType.STACK, "a"))
        | exclude(DecisionKey.quarantine(ObjectType.MOSAIC, "m"))
        | exclude(DecisionKey.quarantine(ObjectType.TARGET, "t3"))
        | {DecisionKey(DecisionType.MOSAIC_MEMBERSHIP, ObjectType.TARGET, "t4", "t4"): DecisionOverride(choice=STANDALONE)})
    assert withheld_stacks(mosaics, targets, overrides, lambda sid: None) == {"a", "c", "d", "e"}
    assert withheld_stacks(mosaics, targets, frozendict(), lambda sid: None) == set()


def test_the_stacks_of_what_is_carted_into_a_folder():
    from stacks.publish_shared import stacks_carted
    ui_targets = {"t1": {"stack_ids": ["s1", "s2"]}, "t2": {"stack_ids": ["s3"]}, "t3": {"stack_ids": ["s4"]}}
    ui_mosaics = {"m1": {"target_ids": ["t1", "t2"]}}
    assert stacks_carted([("mosaic", "m1")], ui_mosaics, ui_targets) == {"s1", "s2", "s3"}
    assert stacks_carted([("target", "t3"), ("stack", "s9")], ui_mosaics, ui_targets) == {"s4", "s9"}
    assert stacks_carted([], ui_mosaics, ui_targets) == set()


def test_a_master_the_share_gate_holds_back_is_lent_when_its_person_says_so(tmp_path):
    """The gate is a verdict, not a wall: lent anyway, the master's sidecar
    says which of the gate's reasons it was lent in spite of."""
    out = tmp_path / "out"
    name = "post_stack_calibrate/" + "1" * 16 + ".fits"
    m1 = write_shared_master(out / name, call_hash="1" * 16, stable_hash="s" * 16)
    describe_for_coadd(Path(m1.filename))
    declare_identity(Path(m1.filename))
    ui_stacks = {"s" * 16: {"filenames": ["a", "b", "c", "d", "e", "f"]}}
    masters = [("s" * 16, "Siril", Path(m1.filename))]
    no_flat = (lambda sid: [{"event": "Stacking with no flat master", "missing": {"flat": 1}}])

    assert lendable(out, masters, ui_stacks, no_flat) == []
    assert get_section(Path(m1.filename), "shared") is None
    assert lendable(out, masters, ui_stacks, no_flat, anyway={"t" * 16}) == [], "another stack's choice"
    assert lendable(out, masters, ui_stacks, no_flat, anyway={"s" * 16}) == [name]
    assert get_section(Path(m1.filename), "shared")["despite"] == ["flat"]
    # A master the gate lets go carries no such note, lent anyway or not.
    assert lendable(out, masters, ui_stacks, NO_CONCERNS, anyway={"s" * 16}) == [name]
    assert "despite" not in get_section(Path(m1.filename), "shared")
