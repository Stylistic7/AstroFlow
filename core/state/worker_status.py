"""What a worker is doing, for the Mac it runs on.

A worker has no dashboard, so the launcher's Dock menu (`app/AstroFlow.py`)
is where its owner looks. The state machine publishes one small JSON file in
the app's support folder at every turn of the join story — looking for a
head, found one, refused (and why), joined, left — and the launcher reads
it when it builds the menu. The head publishes nothing here.
"""
import json
import os
import time
from pathlib import Path

from base_path import app_support_dir

FILE_NAME = "worker_status.json"
STATES = ("searching", "found", "refused", "joined", "left")


def path() -> Path:
    return app_support_dir() / FILE_NAME


def publish(state: str, head: dict | None = None, problems: list[str] | tuple[str, ...] = ()) -> None:
    """`state` is one of `STATES`; `head` names the head as `{"host", "ip"}`
    once one is known; `problems` are the refusal's sentences. Written
    atomically: the launcher may read at any moment."""
    assert state in STATES, state
    data = {"state": state, "head": head, "problems": list(problems), "at": time.time()}
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}")
    tmp.write_text(json.dumps(data))
    tmp.replace(p)


def read() -> dict | None:
    try:
        return json.loads(path().read_text())
    except (OSError, ValueError):
        return None


def describe(status: dict | None) -> str:
    """One line for a menu, from a `publish`ed status (or none yet)."""
    if not status:
        return "Looking for a head on your network…"
    head = status.get("head") or {}
    who = head.get("host") or head.get("ip") or "the head"
    match status.get("state"):
        case "joined":
            return f"Joined {who}"
        case "refused":
            problems = status.get("problems") or ["could not join"]
            return f"Not joined: {problems[0]}"
        case "found":
            return f"Found {who}, joining…"
        case "left":
            return f"Left {who}; looking again…"
        case _:
            return "Looking for a head on your network…"
