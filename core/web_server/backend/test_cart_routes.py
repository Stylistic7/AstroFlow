"""The cart routes: one request for one object, and one request for the whole
All-Sky Image (`sky/sky/<pipeline>`), which is every filter's sky at once.
No app context, no Ray:

    PYTHONPATH=. pytest --noconftest web_server/backend/test_cart_routes.py
"""
from types import SimpleNamespace

import pytest

PIPELINE = "Siril + OSS Mosaic (no per-panel GraXpert)"


@pytest.fixture
def cart(monkeypatch):
    import web_server.backend.app as backend
    store = SimpleNamespace(shopping_cart=[("mosaic", "m1", PIPELINE)], skies={"sky-H": None, "sky-O": None})
    monkeypatch.setattr(backend, "context", store)
    restarts = []
    monkeypatch.setattr("state.actor.state", SimpleNamespace(drain_and_restart=lambda: restarts.append(1)))
    monkeypatch.setattr("web_server.backend.announcer.announce", lambda *a, **k: None)
    return SimpleNamespace(store=store, restarts=restarts, client=backend.app.test_client())


def test_the_sky_is_carted_and_uncarted_whole_in_one_request(cart):
    url = f"/api/shopping_cart/sky/sky/{PIPELINE}"
    assert cart.client.post(url).status_code == 204
    assert cart.store.shopping_cart == [("mosaic", "m1", PIPELINE), ("sky", "sky-H", PIPELINE), ("sky", "sky-O", PIPELINE)]
    assert cart.restarts == [1], "one request, one restart"
    assert cart.client.post(url).status_code == 204
    assert len(cart.store.shopping_cart) == 3 and cart.restarts == [1], "already there: nothing written, no restart"
    assert cart.client.delete(url).status_code == 204
    assert cart.store.shopping_cart == [("mosaic", "m1", PIPELINE)]


def test_one_object_is_one_entry(cart):
    assert cart.client.post(f"/api/shopping_cart/target/t1/{PIPELINE}").status_code == 204
    assert cart.store.shopping_cart[-1] == ("target", "t1", PIPELINE)
    assert cart.client.delete(f"/api/shopping_cart/mosaic/m1/{PIPELINE}").status_code == 204
    assert cart.store.shopping_cart == [("target", "t1", PIPELINE)]
