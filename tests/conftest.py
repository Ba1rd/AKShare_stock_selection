from collections import OrderedDict

import pytest


@pytest.fixture(autouse=True)
def isolate_snapshots(monkeypatch):
    """Keep each test's market data and model results local to that test."""
    import app

    monkeypatch.setattr(app, "snapshots", OrderedDict())
    monkeypatch.setattr(app, "references", OrderedDict())
    # 旧网页缓存测试仅模拟个股接口，新加的指数与基金也必须保持离线。
    import market
    monkeypatch.setattr(app, "load_context", lambda end, mode: market.load_context(end, "demo"))
