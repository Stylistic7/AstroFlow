"""`_overlay_durable_state` rewrites each node's state at serve time from
durable signals (on-disk output + the `node_status` record), and
`_strip_server_internal_fields` removes the server-only baked path.

We replace the module-level `context` with a fake (you can't monkeypatch the
LocalContext instance — its `__setattr__` writes attributes to the cache), so
the test needs no real context/cache/Ray. File presence is real (tmp_path).
"""
from web_server.backend import compute_graphs


class _FakeCtx:
    """Stand-in for `compute_graphs.context`; records which keys were read."""
    sharing_folders = None      # an install in no sharing folder

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.reads = []

    def get(self, key, default=None):
        self.reads.append(key)
        return self.outcomes.get(key, default)

    def __getitem__(self, key):
        return self.get(key)


def _build(tmp_path, monkeypatch):
    present = tmp_path / "present.fits"
    present.write_text("x")
    missing = str(tmp_path / "missing.fits")

    ctx = _FakeCtx({
        ("node_status", "reclaimed"): {"result_type": "ImageMetadata"},
        ("node_status", "failed"): {"result_type": "ValueError", "exception": "ValueError('boom')"},
        ("node_status", "skipped"): {"result_type": "SkippedType"},
        # "neverrun" intentionally absent -> get() returns None
    })
    monkeypatch.setattr(compute_graphs, "context", ctx)

    st = {
        "done@root": {"displayName": "stack_files_oss", "state": "NO_STATE_RUNTIME",
                      "options": {"expectedPath": str(present)}},
        "reclaimed@root": {"displayName": "place_image", "state": "NO_STATE_RUNTIME",
                           "options": {"expectedPath": missing}},
        "failed@root": {"displayName": "bxt_correct", "state": "NO_STATE_RUNTIME",
                        "options": {"expectedPath": missing}},
        "skipped@root": {"displayName": "sxt_stars", "state": "NO_STATE_RUNTIME",
                         "options": {"expectedPath": missing}},
        "neverrun@root": {"displayName": "hubble_image", "state": "NO_STATE_RUNTIME",
                          "options": {"expectedPath": missing}},
    }
    # A group over the reclaimed + never-run leaves (same dict objects, as the
    # real gather_state_from_visual builds groupMeta).
    st["grp"] = {"displayName": "color", "state": "NO_STATE_RUNTIME",
                 "groupMeta": {"reclaimed@root": st["reclaimed@root"],
                               "neverrun@root": st["neverrun@root"]}}
    return {"skeleton": [], "state": st}, ctx


def test_states_derived_from_disk_and_outcome(tmp_path, monkeypatch):
    snap, _ = _build(tmp_path, monkeypatch)
    compute_graphs._overlay_durable_state(snap)
    st = snap["state"]
    assert st["done@root"]["state"] == "SUCCEEDED"            # file present
    assert st["failed@root"]["state"] == "FAILED"
    assert st["skipped@root"]["state"] == "SKIPPED"
    assert st["neverrun@root"]["state"] == "NO_STATE_RUNTIME"
    # reclaimed: SUCCEEDED + the component's sanctioned "deleted" treatment
    r = st["reclaimed@root"]
    assert r["state"] == "SUCCEEDED"
    assert r["modifiers"] == ["deleted"]
    assert r["callout"] == "reclaimed"
    assert "reclaimed" in r["stateTooltip"]
    # group rolls up: reclaimed (done-like) + never-run -> partial -> RUNNING
    assert st["grp"]["state"] == "RUNNING"


def test_reads_only_node_status_and_skips_present_nodes(tmp_path, monkeypatch):
    snap, ctx = _build(tmp_path, monkeypatch)
    compute_graphs._overlay_durable_state(snap)
    # never touches a run's record (no logs loaded)
    assert ctx.reads and all(k[0] == "node_status" for k in ctx.reads)
    # the present-file node short-circuits before any lookup
    assert ("node_status", "done") not in ctx.reads
    # each canonical id read at most once (per-request memo)
    assert len(ctx.reads) == len(set(ctx.reads))


def test_present_node_clears_stale_reclaimed_decoration(tmp_path, monkeypatch):
    # A reused snapshot where a now-present node was reclaimed last render:
    # the overlay must strip the stale `deleted` decoration.
    snap, _ = _build(tmp_path, monkeypatch)
    snap["state"]["done@root"].update(
        modifiers=["deleted"], callout="reclaimed", stateTooltip="old")
    compute_graphs._overlay_durable_state(snap)
    d = snap["state"]["done@root"]
    assert d["state"] == "SUCCEEDED"
    assert "modifiers" not in d and "callout" not in d and "stateTooltip" not in d


def test_strip_removes_expected_path(tmp_path, monkeypatch):
    snap, _ = _build(tmp_path, monkeypatch)
    compute_graphs._overlay_durable_state(snap)
    out = compute_graphs._strip_server_internal_fields(snap)
    for meta in out["state"].values():
        assert "expectedPath" not in (meta.get("options") or {})


def test_slice_reconstructs_shared_group_definition():
    """A shared group (fan-in from >1 filter's merge) bakes its `definition`
    onto only one skeleton copy; the others are bare stubs. If the slice prunes
    the definition-bearing copy (its parent is a hidden filter), the surviving
    stub must still be expandable — reconstructed + sliced to visible children.
    """
    snap = {
        "skeleton": [
            {"id": "mergeS", "type": "execution", "next": [
                {"id": "color", "type": "group", "definition": [   # full copy (under S)
                    {"id": "bxtS", "type": "execution"},
                    {"id": "bxtH", "type": "execution"},
                    {"id": "hubble", "type": "execution"},
                ]},
            ]},
            {"id": "mergeH", "type": "execution", "next": [
                {"id": "color", "type": "group"},                  # bare stub (under H)
            ]},
        ],
        "state": {
            "mergeS": {"displayName": "merge", "filters": ["S"]},
            "mergeH": {"displayName": "merge", "filters": ["H"]},
            "color":  {"displayName": "color_post_process", "filters": []},
            "bxtS":   {"displayName": "bxt_correct", "filters": ["S"]},
            "bxtH":   {"displayName": "bxt_correct", "filters": ["H"]},
            "hubble": {"displayName": "hubble_image", "filters": []},
        },
    }
    out = compute_graphs._slice_workflow_graph_by_filter(snap, "H")
    ids = [e["id"] for e in out["skeleton"]]
    assert "mergeH" in ids and "mergeS" not in ids       # S-only parent pruned

    color = out["skeleton"][ids.index("mergeH")]["next"][0]
    assert color["id"] == "color"
    # the fix: the formerly-bare surviving group is expandable again...
    assert isinstance(color.get("definition"), list), "sliced group must expand"
    # ...pruned to visible children: H's bxt + the shared deliverable, not S's
    defids = {c["id"] for c in color["definition"]}
    assert defids == {"bxtH", "hubble"}, defids


def test_every_hierarchy_level_strips_server_fields(tmp_path, monkeypatch):
    """The stack and target routes returned the RAW snapshot — `filters` and
    `expectedPath` included — and the frontend's DagNode constructor rejects
    unknown keys; every target page in the cart errored (2026-09-20). One
    preparation for all three levels."""
    snap, ctx = _build(tmp_path, monkeypatch)
    for meta in snap["state"].values():
        meta["filters"] = ["H"]
    ctx.outcomes["workflow_graphs"] = {("target", "t1", "P"): snap}
    monkeypatch.setattr(compute_graphs, "_resolve_ref", lambda ref: ref)
    for level, oid in (("target", "t1"), ("stack", "s1")):
        ctx.outcomes["workflow_graphs"] = {(level, oid, "P"): snap}
        out = compute_graphs._workflow_graph([(level, oid)], "P")
        assert set(out) == {"skeleton", "state"} and out["state"]
        for meta in out["state"].values():
            assert "filters" not in meta and "expectedPath" not in (meta.get("options") or {})
        assert out["state"]["done@root"]["state"] == "SUCCEEDED", "durable overlay must have run"
    assert compute_graphs._workflow_graph([("target", "t1")], None) == compute_graphs._EMPTY_WORKFLOW_GRAPH


def test_filter_segment_slices_the_target_and_stack_routes(tmp_path, monkeypatch):
    """A stack page shows the slice of its mosaic's or target's graph that
    feeds its filter, so the target and stack routes take the same trailing
    filter segment the mosaic route always had: nodes of other filters go,
    shared ones stay, and the overlay has run before the slice."""
    snap, ctx = _build(tmp_path, monkeypatch)
    snap["state"]["done@root"]["filters"] = ["H"]
    snap["state"]["failed@root"]["filters"] = ["S"]
    snap["state"]["skipped@root"]["filters"] = []
    monkeypatch.setattr(compute_graphs, "_resolve_ref", lambda ref: ref)
    for level, oid in (("target", "t1"), ("stack", "s1")):
        ctx.outcomes["workflow_graphs"] = {(level, oid, "P"): snap}
        out = compute_graphs._workflow_graph([(level, oid)], "P", "H")
        assert "done@root" in out["state"] and "skipped@root" in out["state"]
        assert "failed@root" not in out["state"], "an S-only node is not in the H slice"
        assert out["state"]["done@root"]["state"] == "SUCCEEDED", "durable overlay must have run"
        assert all("filters" not in m for m in out["state"].values())
    ctx.outcomes["workflow_graphs"] = {("target", "t1", "P"): snap}
    whole = compute_graphs._workflow_graph([("target", "t1")], "P")
    assert "failed@root" in whole["state"], "no filter segment means the whole graph"


def test_a_deeper_object_gets_its_own_slice_of_the_cart_items_graph(tmp_path, monkeypatch):
    """A target or stack page asks for its cart item's graph with its own
    place in the hierarchy: only the nodes tagged with that object survive.
    The untagged ones, which feed no target or stack (the mosaic-wide merge
    among them), are left out, unlike a filter slice, where untagged means
    shared. A filter then cuts the object's slice again."""
    snap, ctx = _build(tmp_path, monkeypatch)
    st = snap["state"]
    st["done@root"].update(targets=["t1"], stacks=["s1"], filters=["H"])        # s1's own op
    st["failed@root"].update(targets=["t1"], stacks=["s2"], filters=["S"])      # t1's other stack
    st["skipped@root"].update(targets=["t2"], stacks=["s3"], filters=["H"])     # another panel
    st["neverrun@root"].update(targets=[], stacks=[], filters=[])              # the mosaic merge
    monkeypatch.setattr(compute_graphs, "_resolve_ref", lambda ref: ref)
    ctx.outcomes["workflow_graphs"] = {("mosaic", "m1", "P"): snap}

    whole = compute_graphs._workflow_graph([("mosaic", "m1")], "P")
    assert set(whole["state"]) >= {"done@root", "failed@root", "skipped@root", "neverrun@root"}

    target = compute_graphs._workflow_graph([("mosaic", "m1"), ("target", "t1")], "P")
    assert set(target["state"]) & {"done@root", "failed@root", "skipped@root", "neverrun@root"} \
        == {"done@root", "failed@root"}

    stack = compute_graphs._workflow_graph([("mosaic", "m1"), ("target", "t1"), ("stack", "s1")], "P")
    assert set(stack["state"]) & {"done@root", "failed@root", "skipped@root", "neverrun@root"} == {"done@root"}
    assert stack["state"]["done@root"]["state"] == "SUCCEEDED", "durable overlay must have run"
    assert all(k not in m for m in stack["state"].values() for k in ("filters", "targets", "stacks"))

    target_h = compute_graphs._workflow_graph([("mosaic", "m1"), ("target", "t1")], "P", "H")
    assert set(target_h["state"]) & {"done@root", "failed@root"} == {"done@root"}

    assert compute_graphs._workflow_graph([("mosaic", "m2"), ("target", "t1")], "P") \
        == compute_graphs._EMPTY_WORKFLOW_GRAPH, "no snapshot for the cart item at the head"


def test_graph_path_reads_the_page_hierarchy_then_pipeline_then_filter():
    parse = compute_graphs._parse_graph_path
    assert parse("mosaic/m/P") == ([("mosaic", "m")], "P", None)
    assert parse("mosaic/m/P/H") == ([("mosaic", "m")], "P", "H")
    assert parse("mosaic/m/target/t/stack/s/P") == ([("mosaic", "m"), ("target", "t"), ("stack", "s")], "P", None)
    assert parse("target/t/stack/s/P/O") == ([("target", "t"), ("stack", "s")], "P", "O")
    assert parse("mosaic/m") is None, "no pipeline"
    assert parse("mosaic/m/P/H/extra") is None
    assert parse("planet/x/P") is None


def test_a_hidden_entrys_visible_descendants_take_its_place():
    """An object's slice hides the skeleton's roots (the night-sky flats'
    integrations are nobody's), so a hidden entry's visible descendants are
    hoisted into its place; one the pruned structure keeps elsewhere is not
    hoisted a second time."""
    snap = {
        "skeleton": [
            {"id": "flat_int", "type": "execution", "next": [
                {"id": "gain", "type": "execution", "next": [
                    {"id": "integrate", "type": "execution", "next": [
                        {"id": "solve", "type": "execution"},
                    ]},
                ]},
                {"id": "other_gain", "type": "execution"},
            ]},
            {"id": "integrate", "type": "execution", "next": [{"id": "solve", "type": "execution"}]},
        ],
        "state": {
            "flat_int": {"displayName": "integrate_with_siril", "stacks": []},
            "gain": {"displayName": "fit_flat_gain", "stacks": ["s1"]},
            "integrate": {"displayName": "integrate_with_siril", "stacks": ["s1"]},
            "solve": {"displayName": "plate_solve_image", "stacks": ["s1"]},
            "other_gain": {"displayName": "fit_flat_gain", "stacks": ["s2"]},
        },
    }
    out = compute_graphs._slice_workflow_graph_by_object(snap, "stacks", "s1")
    roots = [e["id"] for e in out["skeleton"]]
    assert roots == ["gain", "integrate"], roots
    assert [e["id"] for e in out["skeleton"][0]["next"]] == ["integrate"], "the hoisted subtree keeps its own children"
    assert set(out["state"]) == {"gain", "integrate", "solve"}


def _planned_unit(tmp_path, terminal_on_disk: bool) -> dict:
    """A unit no pass launched (`visual_graph.Planned`): a working image
    feeding a terminal, and a step that writes no image."""
    terminal = tmp_path / "terminal.fits"
    if terminal_on_disk:
        terminal.write_text("x")
    steps = {
        "work@root": {"displayName": "place_image", "state": "NO_STATE_RUNTIME", "targets": [],
                      "options": {"expectedPath": str(tmp_path / "work.fits"), "run": "place_image/abc"}},
        "end@root": {"displayName": "merge_images_oss", "state": "NO_STATE_RUNTIME", "targets": [],
                     "options": {"expectedPath": str(terminal)}},
        "note@root": {"displayName": "channel_psf", "state": "NO_STATE_RUNTIME", "targets": [], "options": {}},
    }
    return {
        "skeleton": [{"id": "unit@root", "type": "group", "definition": [
            {"id": "work@root", "type": "execution", "next": [{"id": "end@root", "type": "execution"}]},
            {"id": "note@root", "type": "execution"}]}],
        "state": {"unit@root": {"displayName": "merge_scope", "state": "NO_STATE_RUNTIME", "subgraph": "planned",
                                "targets": ["t1"], "options": {"expectedPath": str(terminal)},
                                "groupMeta": steps}},
    }


def test_a_finished_unit_nobody_launched_shows_its_steps_done_and_its_working_images_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(compute_graphs, "context", _FakeCtx({}))
    snap = compute_graphs._overlay_durable_state(_planned_unit(tmp_path, terminal_on_disk=True))
    unit = snap["state"]["unit@root"]
    assert unit["state"] == "SUCCEEDED" and "modifiers" not in unit
    steps = unit["groupMeta"]
    assert steps["end@root"]["state"] == "SUCCEEDED" and "modifiers" not in steps["end@root"]
    assert steps["note@root"]["state"] == "SUCCEEDED"
    assert steps["work@root"]["state"] == "SUCCEEDED" and steps["work@root"]["modifiers"] == ["deleted"]
    assert "subgraph finished" in steps["work@root"]["stateTooltip"]


def test_a_unit_not_made_yet_shows_its_steps_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(compute_graphs, "context", _FakeCtx({}))
    snap = compute_graphs._overlay_durable_state(_planned_unit(tmp_path, terminal_on_disk=False))
    unit = snap["state"]["unit@root"]
    assert unit["state"] == "NO_STATE_RUNTIME"
    assert {m["state"] for m in unit["groupMeta"].values()} == {"NO_STATE_RUNTIME"}


def test_an_objects_slice_keeps_a_subgraph_whole_and_the_client_never_sees_the_mark(tmp_path):
    """The steps inside a subgraph are not entries of the snapshot's state,
    and carry no tag of the object: they come with their box or not at all."""
    snap = _planned_unit(tmp_path, terminal_on_disk=True)
    snap["state"]["other@root"] = {"displayName": "merge_scope", "state": "SUCCEEDED", "targets": ["t2"],
                                   "options": {}}
    snap["skeleton"].append({"id": "other@root", "type": "execution"})
    sliced = compute_graphs._slice_workflow_graph_by_object(snap, "targets", "t1")
    assert list(sliced["state"]) == ["unit@root"]
    assert sorted(sliced["state"]["unit@root"]["groupMeta"]) == ["end@root", "note@root", "work@root"]
    assert sliced["skeleton"] == [snap["skeleton"][0]]
    served = compute_graphs._strip_server_internal_fields(sliced)["state"]["unit@root"]
    assert "subgraph" not in served and "targets" not in served
    assert served["groupMeta"]["work@root"]["options"] == {"run": "place_image/abc"}


def test_other_peoples_work_is_tagged_with_who_made_it_or_is_making_it(tmp_path, monkeypatch):
    from file_io.sidecar import set_section
    from products.done_record import SECTION, record_of, sign

    def product(call, by):
        path = tmp_path / f"{call}.fits"
        path.write_bytes(call.encode() * 100)
        set_section(path, SECTION, record_of(path, call))
        if by:
            sign(path, by)
        return str(path)

    monkeypatch.setattr(compute_graphs, "context", _FakeCtx({
        ("node_status", "theirsnow"): {"result_type": "SkippedType"},
        ("node_status", "skipped"): {"result_type": "SkippedType"},
    }))
    missing = str(tmp_path / "missing.fits")
    st = {
        "mine@root": {"state": "NO_STATE_RUNTIME", "options": {"expectedPath": product("aaa", "me")}},
        "unsigned@root": {"state": "NO_STATE_RUNTIME", "options": {"expectedPath": product("bbb", None)}},
        "theirs@root": {"state": "NO_STATE_RUNTIME", "options": {"expectedPath": product("ccc", "ben")}},
        "theirsnow@root": {"state": "SKIPPED", "hasControlNode": True,
                           "options": {"expectedPath": missing, "elsewhere": "ben"}},
        "skipped@root": {"state": "SKIPPED", "options": {"expectedPath": missing}},
    }
    st["grp"] = {"state": "NO_STATE_RUNTIME", "groupMeta": {k: st[k] for k in ("mine@root", "theirsnow@root")}}
    snap = {"skeleton": [], "state": st}

    st["theirs@root"]["description"] = "Ha"
    for _ in range(2):                                          # served twice: marked once
        compute_graphs._overlay_durable_state(snap, ("me", {"ben": "ben@example.org"}))
    recoloured = {"name": "execution", "iconset": "cloud_ai", "color": compute_graphs._OTHERS_COLOUR}
    assert [st[k]["state"] for k in ("mine@root", "unsigned@root", "theirs@root")] == ["SUCCEEDED"] * 3
    assert "icon" not in st["mine@root"] and "icon" not in st["unsigned@root"]
    assert st["theirs@root"]["icon"] == recoloured and st["theirs@root"]["description"] == "Ha · ben@example.org"
    assert st["theirs@root"]["descriptionTooltip"] == "Ha · ben@example.org"
    assert "made by ben@example.org" in st["theirs@root"]["stateTooltip"]
    assert st["theirsnow@root"]["state"] == "RUNNING"
    assert st["theirsnow@root"]["icon"] == {**recoloured, "name": "group-generic"}      # a unit keeps a unit's icon
    assert st["theirsnow@root"]["description"] == "ben@example.org"
    assert st["skipped@root"]["state"] == "SKIPPED" and "icon" not in st["skipped@root"]
    assert st["grp"]["state"] == "RUNNING"                     # a unit somebody is making is work in progress

    # An entry in no sharing folder is drawn as before, and no sidecar is read for it.
    monkeypatch.setattr("products.done_record.made_by", lambda path: 1 / 0)
    for meta in st.values():
        meta.pop("icon", None), meta.pop("description", None)
    compute_graphs._overlay_durable_state(snap)
    assert all("icon" not in st[k] and "description" not in st[k] for k in st)
    assert st["theirsnow@root"]["state"] == "SKIPPED"
