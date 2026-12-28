import json

import pandas as pd
import pytest

import study_data as sd


def quote(code, end_date):
    f = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2026-12-28"]),
        "open": [3, 4], "close": [3.1415, 4.12345], "high": [4, 5], "low": [1, 2],
        "volume": [300, 400],
    })
    f.attrs.update(source="测试", stale=False)
    return f


def test_snapshot_is_local_roundtrip_and_detects_missing_changed_or_extra_inputs(tmp_path, monkeypatch):
    import market
    monkeypatch.setattr(market, "fetch_reference", quote)
    monkeypatch.setattr(market, "fetch_daily", quote)
    sd.capture(tmp_path)
    spec = sd.read_manifest(tmp_path)
    assert len(spec["series"]) == 29
    assert spec["series"]["510500"]["source"] == "测试"
    data = sd.read_series(tmp_path, "000001", spec)
    assert data.close.tolist() == [3.1415, 4.12345]
    assert data.date.iloc[0] == pd.Timestamp("2024-01-02")
    (tmp_path / "000001.csv").write_text("bad", encoding="utf8")
    with pytest.raises(ValueError, match="000001"):
        sd.read_series(tmp_path, "000001", spec)
    del spec["series"]["510300"]
    (tmp_path / "manifest.json").write_text(json.dumps(spec), encoding="utf8")
    with pytest.raises(ValueError):
        sd.read_manifest(tmp_path)


def test_snapshot_requires_all_series_and_no_stale_data(tmp_path, monkeypatch):
    import market

    def stale(code, end_date):
        frame = quote(code, end_date)
        frame.attrs.update(stale=True)
        return frame

    monkeypatch.setattr(market, "fetch_reference", stale)
    monkeypatch.setattr(market, "fetch_daily", stale)
    with pytest.raises(ValueError, match="滞后"):
        sd.capture(tmp_path)
    assert not (tmp_path / "manifest.json").exists()
