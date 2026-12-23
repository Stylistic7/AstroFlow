"""Per-node network/Ray infrastructure settings.

Deliberately separate from `decisions.settings.Settings`, which feeds the
compute-graph cache key. These are runtime knobs (which interface to bind
Ray to, whether this machine runs the head) — they don't affect any
science output, and putting them in the hashed Settings would invalidate
every cached stack on a network change.

Persisted as a single diskcache entry under `cache["network_settings"]`.
"""
import socket
import uuid
from dataclasses import dataclass, replace
from typing import Optional

import psutil

from context import cache_for


_CACHE_KEY = "network_settings"
# Whether the user has explicitly picked this Mac's role (head/worker) at least
# once. Kept as its own key (not a NetworkSettings field) so the first-run
# dialog logic doesn't depend on the dataclass shape. Absent → never chosen.
_ROLE_CHOSEN_KEY = "role_chosen"


def role_has_been_chosen() -> bool:
    return bool(cache_for(_ROLE_CHOSEN_KEY).get(_ROLE_CHOSEN_KEY, False))


def mark_role_chosen() -> None:
    cache_for(_ROLE_CHOSEN_KEY)[_ROLE_CHOSEN_KEY] = True


@dataclass(frozen=True)
class NetworkSettings:
    ray_head_node_enabled: bool = True
    cluster_interface: Optional[str] = None  # interface name (e.g. "en6"); None = auto-detect
    # Opt-in: deploy the head's live working tree to the WHOLE cluster (a
    # `wt:<hash>` snapshot) instead of the committed HEAD. The cluster still
    # runs identical code; it's just not reproducible from git, so it's off by
    # default. See state.code_version.
    uncommitted: bool = False
    # This cluster's name in a shared output folder (`shared_output`): every
    # file the cluster writes there carries it. Assigned when the machine is
    # made a head, so a new head is a new cluster; a worker has none, it
    # works under its head's.
    cluster_id: Optional[str] = None


def get_network_settings() -> NetworkSettings:
    stored = cache_for(_CACHE_KEY).get(_CACHE_KEY)
    if isinstance(stored, NetworkSettings):
        return stored
    return NetworkSettings()


def set_network_settings(ns: NetworkSettings) -> None:
    cache_for(_CACHE_KEY)[_CACHE_KEY] = ns


def update_network_settings(**fields) -> NetworkSettings:
    current = get_network_settings()
    ns = replace(current, **fields)
    if not ns.ray_head_node_enabled:
        ns = replace(ns, cluster_id=None)
    elif ns.cluster_id is None or not current.ray_head_node_enabled:
        ns = replace(ns, cluster_id=uuid.uuid4().hex)
    set_network_settings(ns)
    return ns


def cluster_id() -> str:
    """The id of the cluster this head leads. A head that has been one since
    before ids existed gets its id the first time it is asked."""
    ns = get_network_settings()
    assert ns.ray_head_node_enabled, "a worker has no cluster id of its own"
    return ns.cluster_id or update_network_settings().cluster_id


def resolve_interface_ip(interface_name: Optional[str]) -> Optional[str]:
    """Resolve `interface_name` to its current IPv4 address.

    Returns None when `interface_name` is None — caller should fall
    back to OS auto-detection. Raises ValueError if the interface is
    named but missing or has no IPv4 (e.g., link is down). Failing
    loud beats silently binding to the wrong NIC.
    """
    if interface_name is None:
        return None
    addrs = psutil.net_if_addrs()
    if interface_name not in addrs:
        raise ValueError(
            f"cluster_interface={interface_name!r} not found. "
            f"Available: {sorted(addrs.keys())}"
        )
    for addr in addrs[interface_name]:
        if addr.family == socket.AF_INET:
            return addr.address
    raise ValueError(
        f"cluster_interface={interface_name!r} has no IPv4 address. "
        "Is the link up?"
    )
