"""同一代码不同周期的训练产物必须互相隔离（策略/检查点/训练曲线/导出名）。

改造前所有产物只按代码命名，先训 M15 再训 H1 会续到错误的检查点并覆盖同一份
best_600028.json。这里用伪造产物覆盖写入命名与读取链路，避免跑真实训练。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_core.engine import _strategy_file_for_symbol
from utils.naming import (
    artifact_key,
    checkpoint_filename,
    export_filename,
    find_checkpoints,
    find_history_file,
    find_strategy_file,
    history_filename,
    strategy_filename,
)
from web import progress as P

SYMBOL = "600028"


def _write_artifacts(root: Path, timeframe: str, steps: tuple[int, ...], score: float) -> None:
    (root / "checkpoints").mkdir(exist_ok=True)
    (root / "strategies").mkdir(exist_ok=True)
    for step in steps:
        (root / "checkpoints" / checkpoint_filename(SYMBOL, timeframe, step)).write_bytes(b"x")
    (root / "strategies" / strategy_filename(SYMBOL, timeframe)).write_text(
        json.dumps(
            {
                "symbol": SYMBOL,
                "timeframe": timeframe,
                "formula": [1, 2, 3],
                "best_score": score,
                "mode": "parquet_file",
            }
        ),
        encoding="utf-8",
    )
    (root / history_filename(SYMBOL, timeframe)).write_text(
        json.dumps({"step": list(range(steps[-1]))}), encoding="utf-8"
    )


@pytest.fixture
def two_timeframes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _write_artifacts(tmp_path, "M15", (20, 40), 2.4264)
    _write_artifacts(tmp_path, "H1", (20,), 1.1)
    monkeypatch.setattr(P, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(P, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(P, "STRATEGIES_DIR", tmp_path / "strategies")
    return tmp_path


@pytest.mark.parametrize(
    "builder",
    [
        lambda tf: strategy_filename(SYMBOL, tf),
        lambda tf: checkpoint_filename(SYMBOL, tf, 20),
        lambda tf: history_filename(SYMBOL, tf),
        lambda tf: export_filename(SYMBOL, tf, 20, 1.5),
        lambda tf: _strategy_file_for_symbol(SYMBOL, tf),
    ],
)
def test_write_side_names_differ_per_timeframe(builder) -> None:
    assert builder("M15") != builder("H1")
    assert artifact_key(SYMBOL, "M15") in str(builder("M15"))


def test_checkpoints_are_disjoint(two_timeframes: Path) -> None:
    ckpt_dir = two_timeframes / "checkpoints"
    m15 = {p.name for p in find_checkpoints(ckpt_dir, SYMBOL, "M15")}
    h1 = {p.name for p in find_checkpoints(ckpt_dir, SYMBOL, "H1")}
    assert len(m15) == 2
    assert len(h1) == 1
    assert not m15 & h1


def test_strategy_and_history_are_separate(two_timeframes: Path) -> None:
    s_m15 = find_strategy_file(two_timeframes / "strategies", SYMBOL, "M15")
    s_h1 = find_strategy_file(two_timeframes / "strategies", SYMBOL, "H1")
    assert s_m15 is not None and s_h1 is not None and s_m15 != s_h1
    assert json.loads(s_m15.read_text(encoding="utf-8"))["best_score"] == 2.4264
    assert json.loads(s_h1.read_text(encoding="utf-8"))["best_score"] == 1.1

    h_m15 = find_history_file(two_timeframes, SYMBOL, "M15")
    h_h1 = find_history_file(two_timeframes, SYMBOL, "H1")
    assert h_m15 is not None and h_h1 is not None and h_m15 != h_h1


def test_progress_reads_per_timeframe(two_timeframes: Path) -> None:
    m15 = P.get_symbol_progress(SYMBOL, timeframe="M15")
    h1 = P.get_symbol_progress(SYMBOL, timeframe="H1")
    assert (m15.current_step, m15.best_score) == (40, 2.4264)
    assert (h1.current_step, h1.best_score) == (20, 1.1)
    assert m15.checkpoint_path != h1.checkpoint_path


def test_list_strategies_reports_both_keys(two_timeframes: Path) -> None:
    rows = P.list_strategies()
    assert {r["key"] for r in rows} == {"SH600028_M15", "SH600028_H1"}
    assert {r["timeframe"] for r in rows} == {"M15", "H1"}
    assert {r["symbol"] for r in rows} == {SYMBOL}


def test_export_names_differ_per_timeframe(two_timeframes: Path) -> None:
    m15 = P.build_strategy_export_filename(SYMBOL, 40, 2.4264, timeframe="M15")
    h1 = P.build_strategy_export_filename(SYMBOL, 20, 1.1, timeframe="H1")
    assert "SH600028_M15" in m15
    assert "SH600028_H1" in h1
    assert m15 != h1


def test_legacy_artifacts_still_readable(tmp_path: Path) -> None:
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "strategies").mkdir()
    (tmp_path / "checkpoints" / f"ckpt_{SYMBOL}_step_0060.pt").write_bytes(b"x")
    (tmp_path / "strategies" / f"best_{SYMBOL}.json").write_text(
        json.dumps({"symbol": SYMBOL, "timeframe": "M15", "best_score": 9.9}),
        encoding="utf-8",
    )
    (tmp_path / f"training_history_{SYMBOL}.json").write_text(
        '{"step": [0]}', encoding="utf-8"
    )

    ckpts = find_checkpoints(tmp_path / "checkpoints", SYMBOL, "M15")
    assert [p.name for p in ckpts] == [f"ckpt_{SYMBOL}_step_0060.pt"]
    strategy = find_strategy_file(tmp_path / "strategies", SYMBOL, "M15")
    assert strategy is not None and strategy.name == f"best_{SYMBOL}.json"
    history = find_history_file(tmp_path, SYMBOL, "M15")
    assert history is not None and history.name == f"training_history_{SYMBOL}.json"


def test_unknown_timeframe_falls_back_to_newest_strategy(tmp_path: Path) -> None:
    """周期判定不出来时也要能找到策略，否则导出/回测会误报"未训练"。"""
    (tmp_path / "strategies").mkdir()
    _write_artifacts(tmp_path, "M15", (20,), 2.0)
    assert find_strategy_file(tmp_path / "strategies", SYMBOL, None) == (
        tmp_path / "strategies" / strategy_filename(SYMBOL, "M15")
    )


def test_explicit_timeframe_never_crosses_over(tmp_path: Path) -> None:
    (tmp_path / "strategies").mkdir()
    _write_artifacts(tmp_path, "M15", (20,), 2.0)
    assert find_strategy_file(tmp_path / "strategies", SYMBOL, "H1") is None


def test_group_strategies_are_not_picked_up(tmp_path: Path) -> None:
    strategies = tmp_path / "strategies"
    strategies.mkdir()
    (strategies / "best_group_forex.json").write_text("{}", encoding="utf-8")
    assert find_strategy_file(strategies, SYMBOL, None) is None


def test_new_names_take_priority_over_legacy(tmp_path: Path) -> None:
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / f"ckpt_{SYMBOL}_step_0060.pt").write_bytes(b"x")
    new_name = checkpoint_filename(SYMBOL, "M15", 80)
    (tmp_path / "checkpoints" / new_name).write_bytes(b"x")

    ckpts = find_checkpoints(tmp_path / "checkpoints", SYMBOL, "M15")
    assert [p.name for p in ckpts] == [new_name]
