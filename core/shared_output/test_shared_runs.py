"""The graph executor in an output folder shared with another cluster
(`shared_output.turns`, `shared_output.session`). This process is cluster
`a`; cluster `b` is played by writing into the folder what `b` would."""
from pathlib import Path

import pytest

from context import context, get_cache
from dependency_graph import run_graph
from dependency_graph._scratch_fixtures import build_plain, build_scope, executions, top
from file_io.scratch import wipe
from shared_output import session
from shared_output.claims import Claims
from shared_output.folder import Install, SharedFolder
from shared_output.turns import Turns

ANA = Install("ana@example.org", "0.5")
BEN = Install("ben@example.org", "0.5")


@pytest.fixture
def out(test_context, monkeypatch):
    context.output_dir = Path(context.output_dir).resolve()
    monkeypatch.setattr(session, "install", lambda: ANA)
    monkeypatch.setattr("state.network_settings.cluster_id", lambda: "a")
    context.sharing_email = ANA.email
    session.share(ANA.email)
    return Path(context.output_dir)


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


def _b(out) -> Claims:
    claims = Claims(SharedFolder(out / session.ROOT, "b", BEN), session.SETTLE_S, session.STALE_S, session.STUCK_S)
    claims.here()
    return claims


def _counts(out) -> tuple:
    return tuple(executions(out, op) for op in ("_sc_source", "_sc_middle", "_sc_terminal"))


def _forget(out):
    """Back to nothing made: no cache entries, no scratch, no products."""
    cache = get_cache()
    for key in list(cache):
        if isinstance(key, tuple) and str(key[0]).startswith("_sc_"):
            del cache[key]
    wipe()
    for op in ("_sc_source", "_sc_middle", "_sc_terminal"):
        for f in (out / op).glob("*"):
            f.unlink()


def _claims_left(out) -> list:
    return sorted(p.name for p in (out / session.ROOT / "claims").glob("*/*.json"))


def test_a_folder_that_is_not_shared_asks_no_one(test_context, asked):
    context.output_dir = Path(context.output_dir).resolve()
    run_graph(top(build_scope, 1, "a"))
    assert asked == [] and not (Path(context.output_dir) / session.ROOT).exists()


def test_alone_in_a_shared_folder_everything_runs_and_no_claim_is_left(out, asked):
    _, stats = run_graph(top(build_scope, 2, "a"))
    assert _counts(out) == (1, 1, 1) and stats.elsewhere == {}
    assert len(asked) == 1 and asked[0].startswith("build_scope-"), "the subgraph is one unit; its steps are not asked about"
    assert _claims_left(out) == []


def test_steps_outside_a_subgraph_are_units_of_their_own(out, asked):
    run_graph(top(build_plain, 3, "a"))
    assert _counts(out) == (1, 1, 1)
    assert sorted(u.split("-")[0] for u in asked) == ["_sc_middle", "_sc_source", "_sc_terminal"]
    assert _claims_left(out) == []


def test_a_subgraph_another_cluster_holds_is_left_to_it(out, asked):
    run_graph(top(build_scope, 4, "a"))
    (unit,) = asked
    _forget(out)
    _b(out).claim(unit, 1)
    _, stats = run_graph(top(build_scope, 4, "a"))
    assert _counts(out) == (1, 1, 1), "nothing of it ran here"
    assert stats.elsewhere == {unit: "b"}
    assert _claims_left(out) == ["b.json"]


def test_what_follows_a_step_held_elsewhere_waits_with_it(out, asked, monkeypatch):
    monkeypatch.setattr(session, "SETTLE_S", 2.0)
    run_graph(top(build_plain, 5, "a"))
    middle = next(u for u in asked if u.startswith("_sc_middle-"))
    _forget(out)
    _b(out).claim(middle, 1)
    del asked[:]
    _, stats = run_graph(top(build_plain, 5, "a"))
    assert _counts(out) == (2, 1, 1), "the step before it ran; it and the step after did not"
    assert stats.elsewhere == {middle: "b"}
    assert not any(u.startswith("_sc_terminal-") for u in asked), "what cannot run yet is not claimed"


def test_a_unit_whose_holder_has_stopped_is_taken_over(out, asked, monkeypatch):
    run_graph(top(build_scope, 6, "a"))
    (unit,) = asked
    _forget(out)
    _b(out).claim(unit, 1)
    monkeypatch.setattr(session, "STALE_S", 0.0)        # b's beat counts as long stopped
    _, stats = run_graph(top(build_scope, 6, "a"))
    assert _counts(out) == (2, 2, 2) and stats.elsewhere == {}
    assert _claims_left(out) == ["b.json"], "a's claim is withdrawn; b's is b's to remove"


def test_with_another_cluster_about_a_claim_settles_before_the_work_starts(out, asked, monkeypatch):
    import time
    monkeypatch.setattr(session, "SETTLE_S", 3.0)
    _b(out)                                             # b is up, and wants nothing of ours
    started = time.time()
    _, stats = run_graph(top(build_scope, 7, "a"))
    assert _counts(out) == (1, 1, 1) and stats.elsewhere == {}
    assert time.time() - started >= 3.0
    assert len(set(asked)) == 1 and len(asked) >= 2, "asked, told to wait, asked again"
    assert _claims_left(out) == []


def test_a_claim_that_loses_while_it_settles_is_withdrawn(out, asked, monkeypatch):
    """Both clusters claimed before either saw the other's claim. Everyone
    works out the same holder; here `b` is made to outrank `a`."""
    monkeypatch.setattr(session, "SETTLE_S", 3.0)
    monkeypatch.setattr("shared_output.claims.rank", lambda unit, cluster: {"b": 0, "a": 1}[cluster])
    b = _b(out)
    ask = Turns.ask

    def b_claims_too(self, unit):
        answer = ask(self, unit)
        if isinstance(answer, float) and not (b._dir(unit) / "b.json").exists():
            b._write(unit, {"generation": 0, "beat": 0, "done": 0, "total": 1,
                            "manifest": b.folder.manifest().digest()})
        return answer
    monkeypatch.setattr(Turns, "ask", b_claims_too)
    _, stats = run_graph(top(build_scope, 8, "a"))
    assert _counts(out) == (0, 0, 0)
    assert list(stats.elsewhere.values()) == ["b"]
    assert _claims_left(out) == ["b.json"]


def test_an_install_the_folder_was_not_made_with_may_not_write(out, monkeypatch):
    assert session.refusal() == []
    monkeypatch.setattr(session, "install", lambda: Install(ANA.email, "0.6"))
    assert session.refusal() == ["AstroFlow 0.6 here, 0.5 in the folder"]
    monkeypatch.setattr(session, "install", lambda: Install("", "0.5"))
    assert session.refusal() == ["this output folder is shared: give your email address to join it"]
