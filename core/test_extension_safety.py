"""What a user file reaches for, read from its source alone, and when the
registries may load it."""
import pytest

import extension_safety as es

STOCK_LIKE = '''"""My pipeline."""
from pipelines.framework import calibrated_master, register, stacked_master
from stacks.post_processing.graxpert_stack import post_stack_calibrate
from stacks.stacking.siril import integrate_with_siril
import numpy as np

PIPELINE = "Mine"

def raw_master(stack, config):
    return stacked_master(stack, config, integrate_with_siril)

def post_processed_master(stack, config):
    return calibrated_master(stack, config, raw_master, post_stack_calibrate)

for_stack, for_target, for_mosaic = register(PIPELINE, post_processed_master)
'''


def test_a_file_that_keeps_to_astroflow_and_numpy_reaches_for_nothing():
    v = es.classify(STOCK_LIKE)
    assert v.keeps_to_astroflow and v.reaches == () and v.error is None and len(v.hash) == 16
    # every AstroFlow package counts as the framework, with or without an __init__.py
    assert {"pipelines", "finishes", "stacks", "decisions", "mosaics"} <= es.ASTROFLOW_MODULES
    assert es.classify("import ray\nfrom decisions.settings import ProcessingConfig\n").keeps_to_astroflow


def test_each_capability_is_named_with_what_asked_for_it():
    v = es.classify("import subprocess, os\nfrom urllib.request import urlopen\nimport requests_cache\n"
                    "from pathlib import Path\nimport importlib\n"
                    "def f(p):\n    Path(p).write_text('x')\n    open(p)\n    exec('1')\n    subprocess.run(['ls'])\n")
    assert v.reaches == (
        "imports a package AstroFlow does not ship (requests_cache)",
        "loads code dynamically (exec(), importlib)",
        "reaches into the operating system or the interpreter (os)",
        "reads or writes files on its own (open(), ….write_text())",
        "runs other programs (subprocess, subprocess.run())",
        "uses the network (urllib)",
    )
    assert not v.keeps_to_astroflow


def test_a_neighbouring_file_is_named_as_unchecked_and_a_syntax_error_is_reported():
    assert es.classify("from . import helpers\n").reaches == ("imports a neighbouring file, which is not checked (.)",)
    v = es.classify("def f(:\n")
    assert v.error.startswith("line 1") and v.hash == "" and not v.keeps_to_astroflow


def test_the_hash_ignores_comments_and_formatting_but_not_code():
    a = es.classify("import subprocess\nsubprocess.run(['ls'])\n").hash
    b = es.classify("# a comment\nimport subprocess\n\nsubprocess.run( ['ls'] )\n").hash
    c = es.classify("import subprocess\nsubprocess.run(['rm'])\n").hash
    assert a == b != c


@pytest.fixture
def store(monkeypatch):
    class _Store(dict):
        def set(self, k, v): self[k] = v
        def delete(self, k): self.pop(k, None)
    s = _Store()
    monkeypatch.setattr(es, "_store", lambda: s)
    return s


def test_a_file_loads_when_it_keeps_to_astroflow_or_is_allowed_by_content_or_globally(tmp_path, store):
    safe = tmp_path / "safe.py"
    safe.write_text(STOCK_LIKE)
    unsafe = tmp_path / "unsafe.py"
    unsafe.write_text("import subprocess\n" + STOCK_LIKE)
    broken = tmp_path / "broken.py"
    broken.write_text("def f(:\n")
    assert es.may_load(safe)[1] is True
    verdict, ok = es.may_load(unsafe)
    assert ok is False and verdict.reaches == ("runs other programs (subprocess)",)
    assert es.may_load(broken)[1] is False
    es.set_allowed(verdict.hash, True)
    assert es.may_load(unsafe)[1] is True and es.is_allowed(verdict.hash)
    unsafe.write_text("import subprocess\nimport os\n" + STOCK_LIKE)      # an edit asks again
    assert es.may_load(unsafe)[1] is False
    es.set_allow_all(True)
    assert es.may_load(unsafe)[1] is True and es.allow_all()
    es.set_allow_all(False)
    es.set_allowed(verdict.hash, False)
    assert not es.is_allowed(verdict.hash)


def test_the_listing_status_and_the_held_back_row(tmp_path, store):
    f = tmp_path / "theirs.py"
    f.write_text('"""Somebody\'s pipeline.\n\nMore."""\nimport socket\n')
    status = es.file_status(f, builtin=False)
    assert status["reaches"] == ["uses the network (socket)"] and status["allowed"] is False
    assert es.file_status(f, builtin=True)["allowed"] is True
    row = es.gated_row(f, es.classify(f.read_text()))
    assert row["name"] == "theirs" and row["loaded"] is False and row["origin"] == "installed"
    assert row["description"] == "Somebody's pipeline." and row["location"] == str(f.resolve())
