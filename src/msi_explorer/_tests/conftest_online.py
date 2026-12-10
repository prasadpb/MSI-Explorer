"""Shared helpers for the online-search tests (no network, ever)."""
import json
import os

import pytest

from msi_explorer import _online_db as db

FIXTURES = os.path.join(os.path.dirname(__file__), "data", "online",
                        "recorded.json")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import socket
    import urllib.request

    def blocked(*a, **k):
        raise AssertionError("network access attempted in a test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)


def recorded_fetch():
    """Fetch callable replaying responses recorded by tools/record_fixtures."""
    store = json.load(open(FIXTURES, encoding="utf-8"))

    def fetch(url, data=None):
        key = f"{url}\n{data or ''}"
        if key not in store:
            raise db.SourceError(f"no recorded response for {key[:120]}")
        r = store[key]
        return db.Response(r["text"], r["retrieved"])

    return fetch
