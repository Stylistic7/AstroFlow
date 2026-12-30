"""The graph executor with a cart entry carted into a sharing folder
(`shared_output.session`, `shared_output.turns`, `shared_output.mirror`).
This process is cluster `a`; cluster `b` is played by writing into the
folder what `b` would."""
from pathlib import Path

import pytest

from context import context, get_cache
from dependency_graph import run_graph
from dependency_graph._subgraph_fixtures import build_pair, build_plain, build_scope, carted, executions, top
from shared_output import session
from shared_output.claims import Claims
from shared_output.folder import Install, SharedFolder
from shared_output.turns import Turns

ANA = Install("ana@example.org", "0.5")
BEN = Install("ben@example.org", "0.5")


OPS = ("_sc_source", "_sc_middle", "_sc_terminal")


@pytest.fixture
def out(test_context, monkeypatch, tmp_path):
    """The output folder, with the object `obj` carted into a sharing folder
    whose recipe is the pipeline `Recipe`."""
    context.output_dir = Path(context.output_dir).resolve()
    monkeypatch.setattr(session, "install", lambda: ANA)
    monkeypatch.setattr("state.network_settings.cluster_id", lambda: "a")
    context.sharing_folders, context.shared_cart, context.shopping_cart = [], {}, []
    monkeypatch.setattr(session, "_carried", lambda kind, name: {"name": name})     # a pipeline AstroFlow ships
    session.add(tmp_path / "share", ANA.email, "Recipe")
    session.cart(tmp_path / "share", "stack", "obj")
    return Path(context.output_dir)


@pytest.fixture
def share(out, tmp_path):
    return tmp_path / "share"


@pytest.fixture
def asked(monkeypatch):
    """Every unit the executor asks about, in order."""
    units = []
    ask = Turns.ask

    def spy(self, unit):
        units.append(unit)
        return ask(self, unit)
    monkeypatch.setattr(Turns, "ask", spy)
    return units


def _b(share) -> Claims:
    claims = Claims(SharedFolder(share / session.ROOT, "b", BEN), session.SETTLE_S, session.STALE_S, session.STUCK_S)
    claims.here()
    return claims


def _counts(out) -> tuple:
    return tuple(executions(out, op) for op in OPS)


def _forget(*folders):
    """Back to nothing made: no cache entries, no products in `folders`."""
    cache = get_cache()
    for key in list(cache):
        if isinstance(key, tuple) and str(key[0]).startswith("_sc_"):
            del cache[key]
    for folder in folders:
        for op in OPS:
            for f in (folder / op).glob("*"):
                f.unlink()


def _claims_left(share) -> list:
    return sorted(p.name for p in (share / session.ROOT / "claims").glob("*/*.json"))


def _images(folder) -> dict:
    """`{step: how many finished images of it the folder holds}`."""
    return {op: len(list((folder / op).glob("*.fits"))) for op in OPS if list((folder / op).glob("*.fits"))}


def test_what_is_carted_into_no_sharing_folder_asks_no_one_and_goes_nowhere(out, share, asked):
    run_graph(top(build_scope, 1, "a"))                                # no cart entry's work
    run_graph(carted(build_scope, 1, "b", object_id="another"))     # an entry carted into no folder
    run_graph(carted(build_scope, 1, "c", pipeline="Another"))      # the object, under another pipeline
    assert asked == [] and _images(share) == {}
    assert _counts(out) == (3, 3, 3), "each deletes its working images on finishing, the first step's too"


def test_alone_in_a_sharing_folder_everything_runs_and_its_products_are_copied_there(out, share, asked):
    _, stats = run_graph(carted(build_scope, 2, "a"))
    assert _counts(out) == (1, 1, 1) and stats.elsewhere == {}
    assert len(asked) == 1 and asked[0].startswith("build_scope-"), "the subgraph is one unit; its steps are not asked about"
    assert _claims_left(share) == []
    assert _images(share) == {"_sc_terminal": 1}, "the subgraph's interior is never copied"
    (image,) = (share / "_sc_terminal").glob("*.fits")
    assert image.read_bytes() == (out / "_sc_terminal" / image.name).read_bytes()
    from products.done_record import whole
    assert whole(image)


def test_steps_outside_a_subgraph_are_units_of_their_own(out, share, asked):
    run_graph(carted(build_plain, 3, "a"))
    assert _counts(out) == (1, 1, 1)
    assert sorted(u.split("-")[0] for u in asked) == ["_sc_middle", "_sc_source", "_sc_terminal"]
    assert _claims_left(share) == []
    assert _images(share) == {"_sc_source": 1, "_sc_middle": 1, "_sc_terminal": 1}


@pytest.mark.parametrize("builder", [build_scope, build_plain, build_pair])
def test_what_another_cluster_finished_is_taken_from_the_folder_and_not_made_again(out, share, asked, builder):
    """`build_pair` ends in a note on an image (a plate solution), as the
    star separation of a panel does: the image is what the folder holds,
    and the subgraph is nobody's turn either."""
    run_graph(carted(builder, 9, "a"))
    made = _counts(out)
    _forget(out)                        # as on a cluster that never made it
    del asked[:]
    _, stats = run_graph(carted(builder, 9, "a"))
    assert _counts(out) == made and stats.elsewhere == {}
    assert asked == [], "what is finished is nobody's turn"
    assert _images(out) == _images(share)


def test_a_product_made_before_its_object_was_carted_into_the_folder_is_copied_there(out, share):
    context.shared_cart = {}
    run_graph(carted(build_scope, 10, "a"))
    assert _images(share) == {}
    session.cart(share, "stack", "obj")
    run_graph(carted(build_scope, 10, "a"))
    assert _counts(out) == (1, 1, 1) and _images(share) == {"_sc_terminal": 1}


def test_a_subgraph_another_cluster_holds_is_left_to_it(out, share, asked):
    run_graph(carted(build_scope, 4, "a"))
    (unit,) = asked
    _forget(out, share)
    _b(share).claim(unit, 1)
    _, stats = run_graph(carted(build_scope, 4, "a"))
    assert _counts(out) == (1, 1, 1), "nothing of it ran here"
    assert stats.elsewhere == {unit: "b"}
    assert _claims_left(share) == ["b.json"]


def test_what_follows_a_step_held_elsewhere_waits_with_it(out, share, asked, monkeypatch):
    monkeypatch.setattr(session, "SETTLE_S", 2.0)
    run_graph(carted(build_plain, 5, "a"))
    middle = next(u for u in asked if u.startswith("_sc_middle-"))
    _forget(out, share)
    _b(share).claim(middle, 1)
    del asked[:]
    _, stats = run_graph(carted(build_plain, 5, "a"))
    assert _counts(out) == (2, 1, 1), "the step before it ran; it and the step after did not"
    assert stats.elsewhere == {middle: "b"}
    assert not any(u.startswith("_sc_terminal-") for u in asked), "what cannot run yet is not claimed"


def test_a_unit_whose_holder_has_stopped_is_taken_over(out, share, asked, monkeypatch):
    """What a run saw of a claim the next run still knows (`session.turns`):
    a claim seen once is somebody at work, and one whose beat has stood
    still from one run to a later one is nobody's."""
    import time
    run_graph(carted(build_scope, 6, "a"))
    (unit,) = asked
    _forget(out, share)
    _b(share).claim(unit, 1)                                # b claims it, and is not heard of again
    monkeypatch.setattr(session, "STALE_S", 2.0)
    _, stats = run_graph(carted(build_scope, 6, "a"))
    assert stats.elsewhere == {unit: "b"}, "a claim just seen is left to its holder"
    time.sleep(2.5)
    _, stats = run_graph(carted(build_scope, 6, "a"))
    assert _counts(out) == (2, 2, 2) and stats.elsewhere == {}
    assert _claims_left(share) == ["b.json"], "a's claim is withdrawn; b's is b's to remove"


def test_with_another_cluster_about_a_claim_settles_before_the_work_starts(out, share, asked, monkeypatch):
    import time
    monkeypatch.setattr(session, "SETTLE_S", 3.0)
    _b(share)                                             # b is up, and wants nothing of ours
    started = time.time()
    _, stats = run_graph(carted(build_scope, 7, "a"))
    assert _counts(out) == (1, 1, 1) and stats.elsewhere == {}
    assert time.time() - started >= 3.0
    assert len(set(asked)) == 1 and len(asked) >= 2, "asked, told to wait, asked again"
    assert _claims_left(share) == []


def test_a_claim_that_loses_while_it_settles_is_withdrawn(out, share, asked, monkeypatch):
    """Both clusters claimed before either saw the other's claim. Everyone
    works out the same holder; here `b` is made to outrank `a`."""
    monkeypatch.setattr(session, "SETTLE_S", 3.0)
    monkeypatch.setattr("shared_output.claims.rank", lambda unit, cluster: {"b": 0, "a": 1}[cluster])
    b = _b(share)
    ask = Turns.ask

    def b_claims_too(self, unit):
        answer = ask(self, unit)
        if isinstance(answer, float) and not (b._dir(unit) / "b.json").exists():
            b._write(unit, {"generation": 0, "beat": 0, "done": 0, "total": 1,
                            "manifest": b.folder.manifest().digest()})
        return answer
    monkeypatch.setattr(Turns, "ask", b_claims_too)
    _, stats = run_graph(carted(build_scope, 8, "a"))
    assert _counts(out) == (0, 0, 0)
    assert list(stats.elsewhere.values()) == ["b"]
    assert _claims_left(share) == ["b.json"]


def test_an_install_the_folder_was_not_made_with_leaves_it_alone(out, share, asked, monkeypatch):
    assert session.refusal(share) == []
    monkeypatch.setattr(session, "install", lambda: Install("", "0.5"))
    assert session.refusal(share) == ["give your email address to join this folder"]
    monkeypatch.setattr(session, "install", lambda: Install(ANA.email, "0.6"))
    assert session.refusal(share) == ["AstroFlow 0.6 here, 0.5 in the folder"]
    run_graph(carted(build_scope, 11, "a"))
    assert _counts(out) == (1, 1, 1), "it is still made, in this cluster's own output folder"
    assert asked == [] and _images(share) == {}


@pytest.mark.parametrize("how", ["gone", "half written", "two of them"])
def test_a_folder_whose_manifest_cannot_be_read_while_a_run_goes_on_does_not_stop_the_run(out, share, monkeypatch, how):
    """The manifest is one file that anyone may write over, through a sync
    tool: for a moment it is absent or half there, and two written at once
    stay two until a person keeps one. A run that meets that makes what it
    was going to make, and claims nothing in a folder without a rule."""
    from shared_output.folder import MANIFEST, read_json, write_json
    manifest = share / session.ROOT / MANIFEST
    asked, ask = [], Turns.ask

    def the_manifest_goes(self, unit):
        if not asked:
            if how == "gone":
                manifest.unlink()
            elif how == "half written":
                manifest.write_text(manifest.read_text()[:40])
            else:
                write_json(manifest.with_name("manifest (ben's conflicted copy 2026-12-30).json"),
                           {**read_json(manifest), "by": BEN.email})
        asked.append(unit)
        return ask(self, unit)
    monkeypatch.setattr(Turns, "ask", the_manifest_goes)
    _, stats = run_graph(carted(build_plain, 12, "a"))
    assert _counts(out) == (1, 1, 1) and stats.elsewhere == {}
    assert len(asked) == 3 and _claims_left(share) == []


def _as_b_made_it(image: Path, with_its_image: bool = True) -> None:
    """The product at `image` in the folder as cluster `b` left it, having
    made the same call with other bytes; or only b's sidecar, over the
    image that is there."""
    from file_io.sidecar import set_section
    from products.done_record import SECTION, checksum, record_of
    data = image.read_bytes()
    theirs = data[:-1] + bytes([data[-1] ^ 1])
    if with_its_image:
        image.write_bytes(theirs)
        set_section(image, SECTION, {**record_of(image, image.name.split(".")[0]), "by": "b"})
    else:
        import xxhash
        record = {**record_of(image, image.name.split(".")[0]), "by": "b", "checksum": xxhash.xxh64(theirs).hexdigest()}
        assert record["checksum"] != checksum(image)
        set_section(image, SECTION, record)


def test_a_product_another_cluster_also_made_is_taken_in_place_of_this_clusters_own(out, share):
    """Two clusters made one product before either saw the other's claim,
    and the folder kept the other's. This cluster's next run takes that one,
    so that both have the same image."""
    from products.done_record import made_by, whole
    run_graph(carted(build_plain, 14, "a"))
    (there,) = (share / "_sc_terminal").glob("*.fits")
    here = out / "_sc_terminal" / there.name
    _as_b_made_it(there)
    assert here.read_bytes() != there.read_bytes()
    run_graph(carted(build_plain, 14, "a"))
    assert here.read_bytes() == there.read_bytes() and whole(here) and made_by(here) == "b"
    assert _counts(out) == (1, 1, 1), "nothing was made again"


def test_this_clusters_image_under_another_clusters_sidecar_gets_its_own_sidecar_back(out, share):
    """A sync tool that met two clusters' copies of one product kept this
    cluster's image and the other's sidecar: nobody's finished product. The
    cluster whose image it is puts it right at its next run."""
    from products.done_record import made_by, whole
    run_graph(carted(build_plain, 15, "a"))
    (there,) = (share / "_sc_terminal").glob("*.fits")
    _as_b_made_it(there, with_its_image=False)
    assert not whole(there)
    run_graph(carted(build_plain, 15, "a"))
    assert whole(there) and made_by(there) == "a"
    assert there.read_bytes() == (out / "_sc_terminal" / there.name).read_bytes()
