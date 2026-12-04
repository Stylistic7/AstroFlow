"""Every node's view of the setup, for the Folders and Third-Party Tools
pages and the drawer's badges.

* `GET /api/folders/cluster`: the chosen folders as every live node sees them
  (`cluster_probe.folders_here` on each), with the reports of workers that
  could not join.
* `POST /api/nodes/report`: a worker that refused to join says why — who it
  is, the folders as it saw them, its tools' trials. A report is kept ten
  minutes and dropped the moment its host is a live node.
* `GET /api/readiness`: the drawer's badges. One sentence per problem, under
  the entry that fixes it ("folders", "tools"), each entry with a level:
  "blocker" when nothing can run, "warning" when something is degraded,
  "unknown" while the first tools check is still running. The tools part
  reads the last cluster check (`/api/tools/check` stores it) and refreshes
  it in the background when it is older than an hour, because every check
  runs GraXpert on every node.
"""
import threading
import time
import diskcache  # type: ignore

from flask import Blueprint, abort, jsonify, request

from context import local_context as context

nodes_bp = Blueprint("nodes", __name__)

REPORT_MAX_AGE_S = 600
TOOLS_MAX_AGE_S = 3600
# The tools a node cannot do without: every pipeline solves, reads large
# images, extracts backgrounds and stacks with Siril. PixInsight and RC Astro
# only matter to the pipelines that use them.
REQUIRED_TOOLS = ("solve-field", "vips", "graxpert", "siril")
_refreshing = threading.Lock()


def _settings() -> dict:
    from web_server.backend.storage import _current
    return _current()


def fresh_reports(live_hosts: set[str], now: float | None = None) -> list[dict]:
    """The refusal reports still worth showing: recent, and from a host that
    is not a live node now."""
    now = time.time() if now is None else now
    reports = context.get("node_reports") or {}
    return sorted((r for host, r in reports.items()
                   if now - r.get("received", 0) < REPORT_MAX_AGE_S and host not in live_hosts),
                  key=lambda r: r.get("host", ""))


@nodes_bp.route("/api/nodes/report", methods=["POST"])
def post_report():
    body = request.get_json(silent=True) or {}
    host = str(body.get("host") or "").strip()
    if not host:
        abort(400, description="a report names its host")
    reports = dict(context.get("node_reports") or {})
    reports[host] = {**body, "host": host, "received": time.time()}
    context["node_reports"] = reports
    return jsonify({"kept": host})


def _probe_folders(settings: dict) -> list[dict]:
    from cluster_probe import folders_here, on_every_node
    if not settings["output_dir"] or not settings["input_dirs"]:
        return []
    # A folder check is a few directory listings, each bounded on the node;
    # the drawer polls this, so a quiet node costs seconds, not minutes.
    return on_every_node(folders_here, settings, timeout_s=30)


def _hosts(nodes: list[dict]) -> set[str]:
    return {(n.get("node") or {}).get("host") for n in nodes if (n.get("node") or {}).get("host")}


@nodes_bp.route("/api/folders/cluster", methods=["GET"])
def folders_cluster():
    settings = _settings()
    nodes = _probe_folders(settings)
    return jsonify({"folders": settings, "nodes": nodes, "reports": fresh_reports(_hosts(nodes))})


@nodes_bp.route("/api/nodes/reports", methods=["GET"])
def reports():
    """The refusal reports, for the Third-Party Tools page: a host the last
    tools check reached is a live node and no longer listed."""
    tools = last_tools_check()
    return jsonify({"reports": fresh_reports(_hosts(tools["nodes"]) if tools else set())})


def store_tools_check(nodes: list[dict]) -> None:
    context["tools_check"] = {"at": time.time(), "nodes": nodes}


def last_tools_check() -> dict | None:
    return context.get("tools_check")


def _refresh_tools_in_background() -> None:
    """One refresh at a time per process, and none while another process's
    refresh is under way (the start time is shared through the context)."""
    started = context.get("tools_check_started") or 0
    if time.time() - started < 300 or not _refreshing.acquire(blocking=False):
        return
    context["tools_check_started"] = time.time()

    def run():
        try:
            from third_party_tools import check_cluster
            store_tools_check(check_cluster())
        except Exception as e:
            print(f"### The background tools check failed: {e}")
        finally:
            _refreshing.release()

    threading.Thread(target=run, name="tools-check", daemon=True).start()


def _name(node: dict) -> str:
    return (node.get("node") or {}).get("host") or node.get("ip") or "a node"


def summarize(settings: dict, folder_nodes: list[dict], reports: list[dict],
              tools_nodes: list[dict] | None, refdata: dict | None, tool_names: dict[str, str]) -> dict:
    """The badges: {"folders": {"level", "items"}, "tools": {"level", "items"}},
    `items` one sentence each, `level` the worst of "ok", "warning",
    "blocker", or "unknown" when the tools have not been checked yet.

    Most installations are one Mac: a sentence then names the folder or the
    tool alone. Machines are named only when there is more than one to tell
    apart, including a worker that has not joined."""
    several = len(folder_nodes) > 1 or len(tools_nodes or []) > 1 or bool(reports)

    def where(node: dict) -> str:
        return f" on {_name(node)}" if several else ""

    folders: list[tuple[str, str]] = []
    if not settings["output_dir"] or not settings["input_dirs"]:
        folders.append(("blocker", "Choose a raw data folder and an output folder: nothing is scanned until both are set"))
    for n in folder_nodes:
        if n.get("error"):
            folders.append(("warning", f"{_name(n)} did not answer the folder check: {n['error']}"))
            continue
        for check in [*n["input_dirs"], *([n["output_dir"]] if n.get("output_dir") else []), *n["shared_dirs"]]:
            if not check["ok"]:
                folders.append(("blocker", f"{check['path']}{where(n)}: {check['problem']}"))
    for r in reports:
        for problem in r.get("problems") or []:
            folders.append(("blocker", f"{r.get('host')} has not joined the cluster. {problem}"))
    # The output volume's free-space floor (`cache.disk_guard`), as the head
    # sees the volume: the run loop pauses below it.
    head = next((n for n in folder_nodes if n.get("head") and n.get("output_dir")), None)
    if head is not None:
        from cache import disk_guard
        verdict = disk_guard.readiness(head["output_dir"].get("free_gb"))
        if verdict is not None:
            folders.append((verdict[0], f"{head['output_dir']['path']}{where(head)}: {verdict[1]}"))

    tools: list[tuple[str, str]] = []
    if tools_nodes is None:
        tools.append(("unknown", "Trying every tool…"))
    else:
        for n in [*tools_nodes, *[{"node": {"host": r.get("host")}, "tools": r.get("tools")} for r in reports]]:
            if n.get("error"):
                tools.append(("warning", f"{_name(n)} did not answer the tools check: {n['error']}"))
                continue
            for key, result in (n.get("tools") or {}).items():
                if result["ok"]:
                    continue
                first_line = str(result["detail"]).strip().splitlines()[0] if result["detail"] else ""
                name = tool_names.get(key, key)
                if key in REQUIRED_TOOLS:
                    tools.append(("blocker", f"{name}{where(n)}: {first_line}"))
                else:
                    tools.append(("warning", f"{name}{where(n)} is not working (only its pipelines need it): {first_line}"))
    if refdata and not refdata.get("complete"):
        missing = sum(f.get("missing_bytes", 0) for f in refdata.get("folders", {}).values())
        tools.append(("warning", f"Reference data still arriving: {missing / 1e9:.1f} GB to come before frames can be solved"))

    def entry(items):
        order = {"ok": 0, "unknown": 1, "warning": 2, "blocker": 3}
        level = max((lvl for lvl, _ in items), key=order.get, default="ok")
        return {"level": level, "items": [text for _, text in items]}
    return {"folders": entry(folders), "tools": entry(tools)}


@nodes_bp.route("/api/readiness", methods=["GET"])
def readiness():
    from refdata.fetch import status as refdata_status
    from third_party_tools import TOOLS
    settings = _settings()
    folder_nodes = _probe_folders(settings)
    try:
        tools = last_tools_check()
    except diskcache.Timeout:
        # A big commit holds the shared cache's lock past the web worker's
        # 15 s budget. The drawer polls again in 30 s: say so, no traceback.
        return jsonify({"error": "The cache is busy; ask again shortly"}), 503
    if tools is None or time.time() - tools["at"] > TOOLS_MAX_AGE_S:
        _refresh_tools_in_background()
    try:
        refdata = refdata_status()
    except Exception:
        refdata = None
    return jsonify(summarize(settings, folder_nodes, fresh_reports(_hosts(folder_nodes)),
                             tools["nodes"] if tools else None, refdata, {t.key: t.name for t in TOOLS}))
