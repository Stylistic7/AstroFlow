"""A cluster's id in a shared output folder is assigned when a machine is
made a head: a new head is a new cluster, and a worker has none."""
import pytest

from state import network_settings
from state.network_settings import NetworkSettings, cluster_id, get_network_settings, update_network_settings


@pytest.fixture(autouse=True)
def store(monkeypatch):
    held: dict = {}
    monkeypatch.setattr(network_settings, "cache_for", lambda key: held)
    return held


def test_a_head_from_before_ids_existed_gets_one_when_asked_and_keeps_it():
    assert get_network_settings().cluster_id is None
    first = cluster_id()
    assert len(first) == 32 and int(first, 16) >= 0
    assert cluster_id() == first
    assert get_network_settings().cluster_id == first


def test_other_settings_changes_leave_the_id_alone():
    first = cluster_id()
    update_network_settings(cluster_interface="en6")
    update_network_settings(ray_head_node_enabled=True)         # the launcher says so on every start
    assert cluster_id() == first


def test_a_machine_made_a_worker_loses_its_id_and_made_a_head_again_is_a_new_cluster():
    first = cluster_id()
    assert update_network_settings(ray_head_node_enabled=False).cluster_id is None
    with pytest.raises(AssertionError, match="worker"):
        cluster_id()
    again = update_network_settings(ray_head_node_enabled=True).cluster_id
    assert again and again != first


def test_settings_stored_before_the_field_existed_still_load(store):
    old = NetworkSettings()
    object.__delattr__(old, "cluster_id")                       # as an old pickle restores it
    store[network_settings._CACHE_KEY] = old
    assert get_network_settings().cluster_id is None
    assert cluster_id()
