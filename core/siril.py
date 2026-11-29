"""Siril's commands as functions on a master in a pipeline file.

    import siril

    def post_processed_master(stack, config):
        master = raw_master(stack, config)
        master = siril.subsky(master, "-rbf")
        master = siril.rmgreen(master)
        return master

Every command the installed Siril lists in `help` is a function here:
positional arguments are written as they are, keyword arguments become
Siril's `-name=value` options (`True` for a bare `-name`), so
`siril.subsky(master, "-rbf", samples=20)` is the line `subsky -rbf
-samples=20`, exactly as Siril's documentation writes it. A misspelt
command is refused where it is written, with the closest real ones. The
calls gather into one Siril session, run by `siril_session` when the
result is needed (`dependency_graph.deferred`); loading, saving and the
session's settings are its business, so those commands are not offered.
"""
from __future__ import annotations

import difflib

from siril_session import SESSION_COMMANDS, commands


def line(name: str, args: tuple, options: dict) -> str:
    """The command line `name` with `args` as written and `options` as
    `-key=value`, `-key` for True, nothing for False or None."""
    parts = [name, *(str(a) for a in args)]
    for key, value in options.items():
        if value is None or value is False:
            continue
        parts.append(f"-{key}" if value is True else f"-{key}={value}")
    return " ".join(parts)


def command(name: str):
    """The function for Siril command `name`."""
    def call(image, *args, **options):
        from dependency_graph.deferred import defer
        return defer("siril", image, line(name, args, options))
    call.__name__ = name
    call.__qualname__ = name
    call.__doc__ = f"Siril's `{name}` on a master, in the session the surrounding calls share."
    return call


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(name)
    if name in SESSION_COMMANDS:
        raise AttributeError(f"siril.{name}: the session loads, saves and sets itself up; a recipe does not")
    known = commands()
    if name not in known:
        close = difflib.get_close_matches(name, known, n=3)
        raise AttributeError(f"the installed Siril has no command {name!r}" + (f"; close: {', '.join(close)}" if close else ""))
    return command(name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | (commands() - SESSION_COMMANDS))
