"""Strategy JSON inspection for the web UI."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from data_pipeline.parquet_manager import inspect_parquet_file
from model_core.vocab import VOCAB_VERSION
from utils.naming import (
    export_glob,
    find_strategy_file,
    legacy_strategy_filenames,
    parse_artifact_key,
    strategy_filename,
)
from web.progress import (
    STRATEGIES_DIR,
    _decode_formula,
    _load_checkpoint_meta,
    _load_strategy,
    checkpoint_glob,
)
from web.settings import load_settings

_BEST_NAME_RE = re.compile(r"^best_(.+)\.json$", re.IGNORECASE)
_STRATEGY_EXPORT_RE = re.compile(
    r"^strategy_(.+)_step(\d+)(?:_score([\d.]+))?\.json$",
    re.IGNORECASE,
)


def strategy_path_for_symbol(symbol: str, timeframe: str | None = None) -> Path:
    """新命名的策略文件路径（写入用）。"""
    return STRATEGIES_DIR / strategy_filename(symbol, timeframe)


def existing_strategy_path(symbol: str, timeframe: str | None = None) -> Path | None:
    """已存在的策略文件（读取用）：新命名优先，其次旧命名。"""
    return find_strategy_file(STRATEGIES_DIR, symbol, timeframe)


def symbol_timeframe_from_strategy_path(path: Path) -> tuple[str | None, str | None]:
    """从文件名解析 (品种, 周期)；文件名不含周期时周期为 None。

    文件名做过安全化（"." → "_"），需要原始品种名时应以 JSON 的 symbol 字段为准。
    """
    name = path.name
    for regex in (_BEST_NAME_RE, _STRATEGY_EXPORT_RE):
        m = regex.match(name)
        if m:
            symbol, timeframe = parse_artifact_key(m.group(1))
            return (symbol or None), timeframe
    return None, None


def symbol_from_strategy_path(path: Path) -> str | None:
    return symbol_timeframe_from_strategy_path(path)[0]


def _resolve_data_file_for_symbol(
    symbol: str,
    data_file: str | None,
    *,
    data_file_hint: str | None = None,
) -> tuple[str | None, str | None]:
    """Fill missing strategy data_file from training settings / job hint."""
    sym = (symbol or "").strip()
    if data_file:
        p = Path(str(data_file))
        if p.exists():
            try:
                info = inspect_parquet_file(str(p.resolve()))
                if not sym or info.get("symbol") == sym:
                    return str(p.resolve()), info.get("timeframe")
            except Exception:
                return str(p.resolve()), None

    for candidate in (data_file_hint, load_settings().get("last_data_file") or ""):
        path = str(candidate or "").strip()
        if not path:
            continue
        p = Path(path)
        if not p.exists():
            continue
        try:
            info = inspect_parquet_file(str(p.resolve()))
        except Exception:
            continue
        if sym and info.get("symbol") != sym:
            continue
        return str(p.resolve()), info.get("timeframe")
    return data_file, None


def _apply_data_file_fallback(
    payload: dict[str, Any],
    *,
    data_file_hint: str | None = None,
) -> dict[str, Any]:
    symbol = str(payload.get("symbol") or "").strip()
    data_file, timeframe = _resolve_data_file_for_symbol(
        symbol,
        payload.get("data_file"),
        data_file_hint=data_file_hint,
    )
    if data_file:
        payload["data_file"] = data_file
    if timeframe and not payload.get("timeframe"):
        payload["timeframe"] = timeframe
    if data_file and not payload.get("mode"):
        payload["mode"] = "parquet_file"
    return payload


def _calibration_summary(calibration: Any) -> dict[str, Any] | None:
    """把校准表压成前端够用的几个数，完整分档留给实时信号自己去读。

    列表页只需要回答「这条策略能不能输出概率、样本够不够」，
    把十档明细一并塞进每次列表响应纯属浪费。
    """
    if not isinstance(calibration, dict):
        return None
    bins = calibration.get("bins") or []
    if not bins:
        return None
    return {
        "n_bins": len(bins),
        "n_samples": calibration.get("n_samples"),
        # 走出有效波动的样本数与占比：prob_up 是在这部分样本上算的条件概率
        "n_move": calibration.get("n_move"),
        "move_rate": calibration.get("move_rate"),
        "base_rate": calibration.get("base_rate"),
        "horizon": calibration.get("horizon"),
        # 中性带倍数，0 或缺失表示这是引入中性带之前的旧表（prob_up 为无条件概率）
        "deadzone_atr": calibration.get("deadzone_atr") or 0.0,
        # 表态覆盖率：实时端只在因子落进两端各 coverage/2 时才给方向。
        # 缺失表示这是引入弃权之前的旧表，实时端对每根 bar 都会表态。
        "coverage": calibration.get("coverage"),
        # 训练中途建的表随时会被更好的公式顶掉，跑满训练后才是最终版
        "is_final": bool(calibration.get("is_final")),
    }


def inspect_strategy_file(
    path: str,
    *,
    data_file_hint: str | None = None,
) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在: {p}")

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"无法解析策略 JSON: {exc}") from exc

    name_symbol, name_timeframe = symbol_timeframe_from_strategy_path(p)
    if isinstance(data, list):
        formula = data
        symbol = name_symbol
        best_score = None
        vocab_version = "legacy"
    elif isinstance(data, dict):
        formula = data.get("formula")
        symbol = data.get("symbol") or name_symbol
        best_score = data.get("best_score")
        vocab_version = data.get("vocab_version")
    else:
        raise ValueError("策略文件格式无效")

    if not formula:
        raise ValueError("策略文件缺少 formula 字段")

    formula_decoded = None
    timeframe = None
    data_file = None
    mode = None
    calibration = None
    if isinstance(data, dict):
        formula_decoded = data.get("formula_decoded") or _decode_formula(formula)
        timeframe = data.get("timeframe")
        data_file = data.get("data_file")
        mode = data.get("mode")
        calibration = data.get("calibration")
    if not timeframe:
        timeframe = name_timeframe

    data_file, tf_fallback = _resolve_data_file_for_symbol(
        symbol or "",
        data_file,
        data_file_hint=data_file_hint,
    )
    if tf_fallback and not timeframe:
        timeframe = tf_fallback

    data_file_exists = bool(data_file) and Path(str(data_file)).exists()

    return {
        "strategy_file": str(p.resolve()),
        "filename": p.name,
        "symbol": symbol or "",
        "timeframe": timeframe,
        "data_file": data_file,
        "data_file_exists": data_file_exists,
        "mode": mode,
        "best_score": best_score,
        "vocab_version": vocab_version,
        "formula_decoded": formula_decoded,
        "calibration": _calibration_summary(calibration),
        "valid": True,
        "message": "",
    }


def resolve_strategy_file(
    saved_path: str,
    train_symbol: str | None = None,
    train_timeframe: str | None = None,
) -> str:
    """优先使用已保存路径；否则回退到训练品种 + 周期对应的 best_{产物键}.json。"""
    if saved_path:
        p = Path(saved_path)
        if p.exists():
            return str(p.resolve())

    if train_symbol:
        default = existing_strategy_path(train_symbol, train_timeframe)
        if default is not None:
            return str(default.resolve())

    return saved_path or ""


def _step_from_export_name(path: Path) -> int:
    m = _STRATEGY_EXPORT_RE.match(path.name)
    if not m:
        return 0
    try:
        return int(m.group(2))
    except (TypeError, ValueError):
        return 0


def sync_best_strategy_for_symbol(
    symbol: str,
    *,
    timeframe: str | None = None,
    data_file_hint: str | None = None,
) -> dict[str, Any] | None:
    """在策略文件与检查点中选出最高分策略，写入 strategies/best_{产物键}.json。"""
    candidates: list[tuple[float, list[int], int]] = []

    strat = _load_strategy(symbol, timeframe)
    if timeframe is None and strat:
        timeframe = strat.get("timeframe")
    if strat and strat.get("formula") and strat.get("best_score") is not None:
        step = int(strat.get("train_step") or strat.get("current_step") or 0)
        candidates.append((float(strat["best_score"]), strat["formula"], step))

    for ckpt_path in checkpoint_glob(symbol, timeframe):
        meta = _load_checkpoint_meta(ckpt_path)
        score = meta.get("best_score")
        formula = meta.get("best_formula")
        if score is None or not formula:
            continue
        candidates.append((float(score), formula, int(meta.get("step") or 0)))

    for path in STRATEGIES_DIR.glob(export_glob(symbol, timeframe)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        formula = data.get("formula")
        score = data.get("best_score")
        if not formula or score is None:
            continue
        candidates.append((float(score), formula, _step_from_export_name(path)))

    if not candidates:
        existing = existing_strategy_path(symbol, timeframe)
        if existing is not None:
            return inspect_strategy_file(str(existing.resolve()))
        return None

    best_score, best_formula, best_step = max(candidates, key=lambda row: row[0])
    out_path = strategy_path_for_symbol(symbol, timeframe)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vocab_version": VOCAB_VERSION,
        "symbol": symbol,
        "formula": best_formula,
        "best_score": best_score,
        "formula_decoded": _decode_formula(best_formula),
        "train_step": best_step,
    }
    if timeframe:
        payload["timeframe"] = timeframe
    if strat:
        for key in ("timeframe", "data_file", "mode", "train_steps"):
            if strat.get(key) is not None:
                payload[key] = strat[key]
        # 校准表的分档绑定具体公式。若这次选出的最优公式来自检查点或导出文件
        # （与策略文件里的不是同一条），旧表就对不上号，宁可不带也不能误用。
        cal = strat.get("calibration")
        if cal and strat.get("formula") == best_formula:
            payload["calibration"] = cal
    payload = _apply_data_file_fallback(payload, data_file_hint=data_file_hint)
    # 周期缺失时 payload 里可能补出周期，据此把文件写到正确的产物键上
    out_path = strategy_path_for_symbol(symbol, payload.get("timeframe") or timeframe)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _drop_superseded_legacy_strategy(symbol, out_path, best_score)
    return inspect_strategy_file(str(out_path.resolve()), data_file_hint=data_file_hint)


def _drop_superseded_legacy_strategy(
    symbol: str,
    out_path: Path,
    best_score: float,
) -> None:
    """删除内容已并入新命名文件的旧命名策略，避免策略列表出现重复项。"""
    for name in legacy_strategy_filenames(symbol):
        legacy = STRATEGIES_DIR / name
        if not legacy.is_file() or legacy.resolve() == out_path.resolve():
            continue
        try:
            old = json.loads(legacy.read_text(encoding="utf-8"))
            old_score = old.get("best_score") if isinstance(old, dict) else None
            if old_score is not None and float(old_score) > float(best_score):
                continue
            legacy.unlink()
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            continue
