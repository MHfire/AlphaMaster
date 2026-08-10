"""训练产物命名规则（utils.naming）单测。"""
from __future__ import annotations

from pathlib import Path

import pytest

from utils import naming


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("600028", ("SH", "600028")),      # 沪市主板
        ("688111", ("SH", "688111")),      # 科创板
        ("510300", ("SH", "510300")),      # 沪市 ETF
        ("002080", ("SZ", "002080")),      # 深市中小板
        ("300750", ("SZ", "300750")),      # 创业板
        ("399006", ("SZ", "399006")),      # 深证指数
        ("430047", ("BJ", "430047")),      # 北交所
        ("sh002080", ("SZ", "002080")),    # 代码本身无歧义时纠正错误前缀
        ("000001", ("SZ", "000001")),      # 歧义代码无前缀默认深市
        ("sh000001", ("SH", "000001")),    # 歧义代码前缀优先
        ("EURUSD", None),
        ("US30.cash", None),
        ("12345", None),
    ],
)
def test_resolve_ashare_market(symbol: str, expected: tuple[str, str] | None) -> None:
    assert naming.resolve_ashare_market(symbol) == expected


def test_canonical_symbol_adds_exchange_prefix_and_is_filename_safe() -> None:
    assert naming.canonical_symbol("600028") == "SH600028"
    assert naming.canonical_symbol("sz000001") == "SZ000001"
    assert naming.canonical_symbol("EURUSD") == "EURUSD"
    assert naming.canonical_symbol("US30.cash") == "US30_cash"


@pytest.mark.parametrize(
    ("timeframe", "expected"),
    [("15min", "M15"), ("m15", "M15"), ("1h", "H1"), ("H4", "H4"), ("", None), ("bogus", None)],
)
def test_normalize_timeframe(timeframe: str, expected: str | None) -> None:
    assert naming.normalize_timeframe(timeframe) == expected


def test_artifact_key_degrades_without_timeframe() -> None:
    assert naming.artifact_key("600028", "M15") == "SH600028_M15"
    assert naming.artifact_key("US30.cash", "H1") == "US30_cash_H1"
    assert naming.artifact_key("600028", None) == "SH600028"
    assert naming.artifact_key("forex", "bogus") == "forex"


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("SH600028_M15", ("SH600028", "M15")),
        ("US30_cash_H1", ("US30_cash", "H1")),
        ("EURUSD", ("EURUSD", None)),
        ("group_forex", ("group_forex", None)),
    ],
)
def test_parse_artifact_key(stem: str, expected: tuple[str, str | None]) -> None:
    assert naming.parse_artifact_key(stem) == expected


@pytest.mark.parametrize("timeframe", ["M15", "H1", "D1"])
def test_artifact_key_round_trip(timeframe: str) -> None:
    key = naming.artifact_key("600028", timeframe)
    assert naming.parse_artifact_key(key) == ("SH600028", timeframe)


def test_filename_builders() -> None:
    assert naming.strategy_filename("600028", "M15") == "best_SH600028_M15.json"
    assert naming.checkpoint_filename("600028", "M15", 60) == "ckpt_SH600028_M15_step_0060.pt"
    assert naming.checkpoint_pattern("600028", "M15") == "ckpt_SH600028_M15_step_*.pt"
    assert naming.history_filename("600028", "M15") == "training_history_SH600028_M15.json"
    assert (
        naming.export_filename("600028", "M15", 60, 2.4264)
        == "strategy_SH600028_M15_step0060_score2.4264.json"
    )
    assert naming.export_filename("600028", "M15", 60) == "strategy_SH600028_M15_step0060.json"


def test_legacy_names_cover_dot_safe_variant() -> None:
    assert naming.legacy_strategy_filenames("600028") == ["best_600028.json"]
    assert naming.legacy_checkpoint_patterns("US30.cash") == [
        "ckpt_US30.cash_step_*.pt",
        "ckpt_US30_cash_step_*.pt",
    ]


def test_timeframe_from_mt5() -> None:
    assert naming.timeframe_from_mt5(16385) == "H1"
    assert naming.timeframe_from_mt5(15) == "M15"
    assert naming.timeframe_from_mt5(None) is None
    assert naming.timeframe_from_mt5(12345) is None


def test_find_checkpoints_prefers_new_names(tmp_path: Path) -> None:
    (tmp_path / "ckpt_600028_step_0020.pt").write_bytes(b"legacy")
    new = tmp_path / "ckpt_SH600028_M15_step_0040.pt"
    new.write_bytes(b"new")

    found = naming.find_checkpoints(tmp_path, "600028", "M15")
    assert found == [new]


def test_find_checkpoints_falls_back_to_legacy_and_sorts_by_step(tmp_path: Path) -> None:
    for step in (20, 100, 60):
        (tmp_path / f"ckpt_600028_step_{step:04d}.pt").write_bytes(b"legacy")

    found = naming.find_checkpoints(tmp_path, "600028", "M15")
    assert [naming.step_from_checkpoint_name(p) for p in found] == [20, 60, 100]


def test_find_strategy_and_history_fall_back_to_legacy(tmp_path: Path) -> None:
    legacy_strategy = tmp_path / "best_600028.json"
    legacy_strategy.write_text("{}", encoding="utf-8")
    legacy_history = tmp_path / "training_history_600028.json"
    legacy_history.write_text("{}", encoding="utf-8")

    assert naming.find_strategy_file(tmp_path, "600028", "M15") == legacy_strategy
    assert naming.find_history_file(tmp_path, "600028", "M15") == legacy_history

    new_strategy = tmp_path / "best_SH600028_M15.json"
    new_strategy.write_text("{}", encoding="utf-8")
    assert naming.find_strategy_file(tmp_path, "600028", "M15") == new_strategy

    assert naming.find_strategy_file(tmp_path, "600028", "M15", include_legacy=False) == new_strategy
    assert naming.find_history_file(tmp_path, "600028", "M15", include_legacy=False) is None


def test_tongdaxin_market_mapping_matches_naming() -> None:
    from web.data_sources.tongdaxin_source import _parse_market

    assert _parse_market("600028") == (1, "600028")
    assert _parse_market("sh002080") == (0, "002080")
    assert _parse_market("000001") == (0, "000001")
    assert _parse_market("sh000001") == (1, "000001")
