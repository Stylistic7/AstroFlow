"""Worker-side head attachment: what a worker reads from the head over HTTP
before it joins, and what it tells the head when it cannot.

Code does NOT move through here — code moves via git, and the worker FENCES
on version equality before joining (`state_machine._join_head`). Nor do
disks: file sharing is the user's layer under AstroFlow, and the second
fence only checks that the head's folders read and write at the same paths
on this machine (`cluster_probe.folders_here`). A worker that fails either
fence posts a report the head's Folders and Third-Party Tools pages show,
because a message in a worker's own Terminal is one nobody is watching.

Everything here is worker-initiated. The head only *advertises* (via
zeroconf) its IP and its `cluster_version`; nothing in this module runs on
the head, and the head never reaches into a worker.
"""
import json
import time
import urllib.request

HTTP_PORT = 8000
# A refusal is retried every discovery tick; the tools' trials in its report
# (GraXpert's is a real background extraction) are redone no more often than this.
_TOOLS_REPORT_MAX_AGE_S = 600
_tools_report: tuple[float, dict] | None = None


def head_current_version(head_ip: str) -> str:
    """The SHA the head is running RIGHT NOW, read from its AUTHORITATIVE HTTP
    endpoint. Zeroconf only tells us the head's IP — a killed prior head can leave
    a GHOST zeroconf record advertising a stale SHA, so we never follow that TXT;
    we ask the live head directly. Empty/'dev'/'wt:...' when the head isn't running
    committed code."""
    url = f"http://{head_ip}:{HTTP_PORT}/api/cluster-version"
    # Generous timeout: mid-rebuild the head's web server is CPU-starved, so even
    # this trivial read can spike from ~ms to tens of seconds.
    with urllib.request.urlopen(url, timeout=90) as r:
        return json.loads(r.read()).get("cluster_version", "")


def head_node_settings(head_ip: str) -> dict:
    """The head's catalogue and tool settings (`node_settings`), which a
    worker keeps its own copy of."""
    with urllib.request.urlopen(f"http://{head_ip}:{HTTP_PORT}/api/node_settings", timeout=90) as r:
        return json.loads(r.read())


def head_folders(head_ip: str) -> dict:
    """The head's chosen folders (`/api/storage`): the paths this worker must
    see too, since every task it is handed names them."""
    with urllib.request.urlopen(f"http://{head_ip}:{HTTP_PORT}/api/storage", timeout=90) as r:
        return json.loads(r.read())


def refusal_report(reason: str, problems: list[str], folders: dict | None = None) -> dict:
    """What a refused worker tells the head: who it is (`describe_this_node`),
    why it did not join, the folders as it saw them, and its tools' trials."""
    from cluster_probe import describe_this_node
    from state.ray_control import get_ip
    return {**describe_this_node(), "ip": get_ip(), "reason": reason, "problems": problems,
            "folders": folders, "tools": _tools_for_report()}


def _tools_for_report() -> dict:
    global _tools_report
    if _tools_report is None or time.monotonic() - _tools_report[0] > _TOOLS_REPORT_MAX_AGE_S:
        from third_party_tools import check_this_mac
        _tools_report = (time.monotonic(), check_this_mac()["tools"])
    return _tools_report[1]


def report_to_head(head_ip: str, report: dict) -> None:
    """Best effort: a head that cannot be told is a head that cannot be
    joined either, and the refusal is already in this worker's log."""
    body = json.dumps(report).encode()
    request = urllib.request.Request(f"http://{head_ip}:{HTTP_PORT}/api/nodes/report", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(request, timeout=30).close()
    except Exception as e:
        print(f"### Could not report the refusal to the head ({e})")
