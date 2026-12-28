from collections import OrderedDict

import pytest


@pytest.fixture(autouse=True)
def isolate_snapshots(monkeypatch):
    """Keep each test's market data and model results local to that test."""
    import app

    monkeypatch.setattr(app, "snapshots", OrderedDict())
