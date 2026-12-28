"""Smoke-checks an installed AstroFlow over its API: the release it runs, the
bundled tools, and a pass over its own library and cart.

    smoke_check.py BASE_URL SHA

Standard library only (the Mac's /usr/bin/python3 runs it). Exits non-zero
naming the first thing that is wrong. Used by app/release.sh.
"""
import json
import sys
import time
import urllib.parse
import urllib.request

BUNDLED = ("solve-field", "vips", "graxpert")
DONE = {"SUCCEEDED", "SKIPPED", "RECLAIMED"}
# The ops that call a tool the user installs. On a machine whose tools check
# reports the tool missing they fail and the nodes behind them never run; the
# check expects exactly that there, and nothing else.
TOOL_OPS = {"bxt_channel": "rc-astro", "sxt_channel": "rc-astro"}


def get(url, method="GET", timeout=60):
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait(what, probe, seconds, every=10):
    end = time.time() + seconds
    while time.time() < end:
        try:
            got = probe()
            if got:
                return got
        except (OSError, ValueError):
            pass
        time.sleep(every)
    sys.exit(f"FAIL: {what} within {seconds // 60} min")


def main(base, sha):
    wait(f"the app answering as {sha[:8]}",
         lambda: get(f"{base}/api/cluster-version")["cluster_version"] == sha, 900)
    print(f"ok  running {sha[:8]}")

    # A new install's first checks are slow (the Windows VM's virus scanner reads
    # every fresh file): a node that did not answer in time, or a carried tool
    # whose trial ran out of time, is asked again, and the last answer is what fails.
    failed = []

    def checked():
        nodes = get(f"{base}/api/tools/check", "POST", 600).get("nodes")
        failed[:] = [f"{node['node']['host']}: {node['error']}" for node in nodes if "tools" not in node]
        failed.extend(f"{name} on {node['node']['host']}: {node['tools'][name]['detail']}"
                      for node in nodes if "tools" in node for name in BUNDLED if not node["tools"][name]["ok"])
        return None if failed or not nodes else nodes

    end = time.time() + 900
    while not (tools := checked()):
        if time.time() > end:
            sys.exit("FAIL: the tools check, after 15 min: " + "; ".join(failed))
        time.sleep(10)
    for node in tools:
        for name in BUNDLED:
            print(f"ok  {name}: {node['tools'][name]['detail']}")

    cart = get(f"{base}/api/shopping_cart")
    if not cart:
        sys.exit("FAIL: the cart is empty, so no pipeline would run: give the VM a library and a cart")
    # A cart item naming a pipeline this release does not have runs nothing,
    # while the graph page still serves the snapshot an earlier release stored
    # for it, which would pass for a run.
    pipelines = {p["name"] for p in get(f"{base}/api/pipelines")["pipelines"]}
    for kind, ident, pipeline in cart:
        if pipeline not in pipelines:
            sys.exit(f"FAIL: the cart's {kind} {ident[:8]} names a pipeline this release lacks: {pipeline}")

    def remaining():   # None until the first pass reports
        totals = get(f"{base}/api/compute_graph/status").get("_totals")
        return None if totals is None else totals["remaining_number"]

    def idle():   # a pass has reported, is done, and is still done a minute later
        if remaining() != 0:
            return False
        time.sleep(60)
        return remaining() == 0
    wait("the graph going idle", idle, 3600, every=20)
    missing = {name for node in tools for name, t in node["tools"].items() if not t["ok"]}
    for kind, ident, pipeline in cart:
        graph = get(f"{base}/api/workflow_graph/{kind}/{ident}/{urllib.parse.quote(pipeline)}",
                    timeout=300)
        states = graph.get("state") or {}
        # A subgraph reports its members inside itself: a tool missing there
        # shows as a failed group at this level and a failed op within.
        todo = list(states.values())
        while todo:
            for nid, member in (todo.pop().get("groupMeta") or {}).items():
                if nid not in states:
                    states[nid] = member
                    todo.append(member)
        succ, members, holder = edges(graph.get("skeleton") or [])
        by_state = {}
        for nid, v in states.items():
            by_state.setdefault(v["state"], set()).add(nid)
        counts = {s: len(ids) for s, ids in by_state.items()}
        failed = by_state.get("FAILED", set())
        ops = failed - set(members)   # the nodes themselves; a group fails with a member
        stopped = {states[nid]["displayName"] for nid in ops}
        wanted = {TOOL_OPS.get(op) for op in stopped}
        reached = behind(ops, succ, members, holder)
        unexplained = (set(counts) - DONE - {"FAILED", "NO_STATE_RUNTIME"}
                       or wanted - missing
                       or {g for g in failed - ops if not members[g] & (ops | reached)}
                       or by_state.get("NO_STATE_RUNTIME", set()) - reached)
        if not states or unexplained:
            sys.exit(f"FAIL: {kind} {ident} {pipeline}: {counts}, failed {sorted(stopped)}, "
                     f"tools missing {sorted(missing)}")
        note = (f"; without {', '.join(sorted(wanted))} the pass stops at {', '.join(sorted(stopped))}, "
                f"with {counts.get('NO_STATE_RUNTIME', 0)} nodes behind" if ops else "")
        print(f"ok  {kind} {ident[:8]} {pipeline}: {counts}{note}")


def edges(skeleton):
    """The skeleton's `next` edges as successors per id, the members of each
    group, and each member's group."""
    succ, members, holder = {}, {}, {}

    def visit(entries, group):
        for e in entries:
            nid = e["id"]
            if group:
                members.setdefault(group, set()).add(nid)
                holder[nid] = group
            nxt = e.get("next") or []
            succ.setdefault(nid, set()).update(n["id"] for n in nxt)
            visit(nxt, group)
            visit(e.get("definition") or [], nid)
    visit(skeleton, None)
    return succ, members, holder


def behind(failed, succ, members, holder):
    """The ids reachable from `failed`: a group's successors follow its
    members, and a group reached as a successor stands for its members."""
    seen, todo = set(), list(failed)
    while todo:
        nid = todo.pop()
        if nid in seen:
            continue
        seen.add(nid)
        todo.extend(succ.get(nid, ()))
        todo.extend(members.get(nid, ()))
        if nid in holder:
            todo.extend(succ.get(holder[nid], ()))
    return seen - set(failed)

if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), sys.argv[2])
