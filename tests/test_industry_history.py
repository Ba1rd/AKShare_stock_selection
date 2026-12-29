"""防止用当期或未来行业分类回填过去信号。"""
from types import SimpleNamespace

import numpy as np
import pytest


def test_update_applies_after_publication_and_absence_clears_old_membership(tmp_path):
    from research.rotation.industry_history import memberships
    source = tmp_path / "history.csv"
    source.write_text(
        "published,symbol,code,industry\n"
        "2024-01-02,000001,66,货币金融服务\n"
        "2024-01-02,000002,70,房地产业\n"
        "2024-01-05,000001,67,资本市场服务\n", encoding="utf8")
    tape = SimpleNamespace(dates=("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"),
                           symbols=("000002", "000001", "000003"))
    result = memberships(tape, source)
    assert result.shape == (5, 3)
    assert result.tolist() == [
        ["", "", ""], ["", "", ""], ["房地产业", "货币金融服务", ""],
        ["房地产业", "货币金融服务", ""], ["", "资本市场服务", ""]]


@pytest.mark.parametrize("bad", ["2024-01-02,000001,66,货币金融服务",
                                 "2024-01-02,000002,66,资本市场服务",
                                 "2024-02-31,000002,70,房地产业",
                                 "2024-01-02,2,70,房地产业",
                                 "2024-01-02,000002,70,"])
def test_invalid_publications_rejected(tmp_path, bad):
    from research.rotation.industry_history import memberships
    source = tmp_path / "bad.csv"
    source.write_text("published,symbol,code,industry\n2024-01-02,000001,66,货币金融服务\n"
                      + bad + "\n", encoding="utf8")
    with pytest.raises(ValueError):
        memberships(SimpleNamespace(dates=("2024-01-03",), symbols=("000001",)), source)


def test_frozen_publications_match_original_stock_identifier_and_pool():
    from research.rotation.industry_history import memberships
    from research.rotation.universe import read_pool
    symbols = tuple(read_pool().symbol)
    tape = SimpleNamespace(dates=("2023-12-29", "2024-02-19", "2024-04-08", "2024-10-08",
                                  "2025-04-21", "2025-10-09", "2026-04-07", "2026-09-30",
                                  "2026-10-09"), symbols=symbols)
    m = memberships(tape)
    assert np.count_nonzero(m, axis=1).tolist() == [1958, 2140, 2150, 2145, 2143, 2137, 2134, 2134, 2131]
    assert (m[:, symbols.index("000001")] == "货币金融服务").all()
    assert m[-2, symbols.index("300114")] == "计算机、通信和其他电子设备制造业"
    assert m[-1, symbols.index("300114")] == "铁路、船舶、航空航天和其他运输设备制造业"
