"""What the steps before a master make is kept in the private folder
(`file_io.private`): never in the output folder, which may be shared
whole."""
from pathlib import Path

import pytest

from context import context
from dependency_graph import run_graph
from dependency_graph._subgraph_fixtures import (
    build_master, build_private_end, executions, master_plain, top,
)
from file_io.private import MARK, mark, private_root


def _files(root, op: str) -> list:
    return sorted((Path(root) / op).glob("*.fits"))


@pytest.fixture
def out(test_context):
    context.output_dir = Path(context.output_dir).resolve()
    context.private_dir = Path(context.private_dir).resolve()
    return Path(context.output_dir)


def test_a_private_step_writes_to_the_private_folder_and_what_follows_to_the_output_folder(out):
    run_graph(master_plain(1, "a"))
    assert len(_files(private_root(), "_sc_stack")) == 1
    assert not (out / "_sc_stack").exists()
    assert len(_files(out, "_sc_terminal")) == 1
    assert private_root() == Path(context.private_dir)


def test_a_private_image_is_made_once(out):
    run_graph(master_plain(2, "a"))
    run_graph(master_plain(2, "b"))
    assert executions(out, "_sc_stack") == 1 and executions(out, "_sc_terminal") == 2


def test_a_private_image_shown_to_the_user_outlives_the_subgraph_it_is_inside(out):
    run_graph(top(build_master, 3, "a"))
    assert len(_files(private_root(), "_sc_shown_stack")) == 1
    assert not (out / "_sc_shown_stack").exists()
    assert _files(out, "_sc_middle") == [], "the working image beside it is deleted"
    run_graph(top(build_master, 3, "b"))
    assert executions(out, "_sc_shown_stack") == 1


def test_a_subgraph_may_end_in_a_private_image(out):
    run_graph(top(build_private_end, 4, "a"))
    run_graph(top(build_private_end, 4, "a"))
    assert len(_files(private_root(), "_sc_stack")) == 1 and executions(out, "_sc_stack") == 1
    assert not (out / "_sc_stack").exists()


def test_private_images_moved_to_a_new_private_folder_are_used_as_they_are(out, tmp_path):
    run_graph(master_plain(5, "a"))
    moved = (tmp_path / "moved").resolve()
    Path(context.private_dir).rename(moved)
    context.private_dir = moved
    run_graph(master_plain(5, "b"))
    assert executions(out, "_sc_stack") == 1 and executions(out, "_sc_terminal") == 2
    assert len(_files(moved, "_sc_stack")) == 1


def test_a_folder_names_itself_once(tmp_path):
    assert mark(tmp_path) is None
    word = mark(tmp_path, make=True)
    assert word and mark(tmp_path) == word == mark(tmp_path, make=True)
    assert (tmp_path / MARK).read_text() == word


def test_a_step_on_a_worker_machine_asks_the_head_for_the_private_folder(monkeypatch):
    """A worker machine's own store is not the cluster's: asked, it had no
    such folder, and every trace that landed on the second Mac failed."""
    import sys
    for name in ("context", "context.context"):  # the package's `context` is the object
        monkeypatch.setattr(sys.modules[name], "local_context", {"private_dir": None})
    monkeypatch.setattr(sys.modules["context.context"], "on_diskcache_node", lambda: False)
    assert private_root() == Path(context.get("private_dir"))
