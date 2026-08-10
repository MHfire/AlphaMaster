"""把旧命名的训练产物迁移到「交易所 + 代码 + 周期」新命名。

旧命名只按品种区分（best_600028.json / ckpt_600028_step_0060.pt），同一代码
换周期训练会互相覆盖。本脚本按品种配套推断周期后重命名为产物键命名：

    strategies/best_600028.json          → strategies/best_SH600028_M15.json
    checkpoints/ckpt_600028_step_0060.pt → checkpoints/ckpt_SH600028_M15_step_0060.pt
    training_history_600028.json         → training_history_SH600028_M15.json
    training_time_600028.json            → training_time_SH600028_M15.json
    logs/train_600028_20260810_035631.log→ logs/train_SH600028_M15_20260810_035631.log

周期来源依次为：--timeframe 覆盖参数、配套 best_*.json 的 timeframe 字段、
该策略 data_file 的 parquet 文件名。都判定不出来时跳过并告警。

用法:
    python scripts/migrate_artifact_naming.py                 # 预演（默认）
    python scripts/migrate_artifact_naming.py --apply          # 实际重命名
    python scripts/migrate_artifact_naming.py --symbol 600028 --timeframe M15 --apply
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.naming import (  # noqa: E402
    CANONICAL_TIMEFRAMES,
    artifact_key,
    normalize_timeframe,
    parse_artifact_key,
)

STRATEGIES_DIR = ROOT / "strategies"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

# 分组策略不参与迁移：它们不按单品种 + 周期命名
_SKIP_STEMS = {"group", "index", "precious_metals", "forex", "metals_comm"}


@dataclass
class Rename:
    src: Path
    dst: Path

    @property
    def rel_src(self) -> str:
        return str(self.src.relative_to(ROOT)).replace("\\", "/")

    @property
    def rel_dst(self) -> str:
        return str(self.dst.relative_to(ROOT)).replace("\\", "/")


def _is_group_name(stem_symbol: str) -> bool:
    lowered = stem_symbol.lower()
    return lowered in _SKIP_STEMS or lowered.startswith("group_")


def _legacy_symbols() -> list[str]:
    """扫描出所有仍是旧命名（不带周期后缀）的品种。"""
    found: dict[str, None] = {}

    for path in sorted(STRATEGIES_DIR.glob("best_*.json")):
        symbol, timeframe = parse_artifact_key(path.stem.replace("best_", "", 1))
        if timeframe or _is_group_name(symbol):
            continue
        found.setdefault(symbol, None)

    for path in sorted(CHECKPOINT_DIR.glob("ckpt_*_step_*.pt")):
        stem = path.name.split("_step_")[0].replace("ckpt_", "", 1)
        symbol, timeframe = parse_artifact_key(stem)
        if timeframe or _is_group_name(symbol):
            continue
        found.setdefault(symbol, None)

    for path in sorted(ROOT.glob("training_history_*.json")):
        symbol, timeframe = parse_artifact_key(
            path.stem.replace("training_history_", "", 1)
        )
        if timeframe or _is_group_name(symbol):
            continue
        found.setdefault(symbol, None)

    return list(found)


def _timeframe_for(symbol: str, override: str | None) -> tuple[str | None, str]:
    """返回 (周期, 来源说明)。"""
    if override:
        tf = normalize_timeframe(override)
        if tf:
            return tf, "--timeframe"
        return None, f"--timeframe {override!r} 无法识别"

    strategy = STRATEGIES_DIR / f"best_{symbol}.json"
    if strategy.is_file():
        try:
            data = json.loads(strategy.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            data = {}
        if isinstance(data, dict):
            tf = normalize_timeframe(data.get("timeframe"))
            if tf:
                return tf, f"{strategy.name} 的 timeframe 字段"
            data_file = str(data.get("data_file") or "").strip()
            if data_file:
                tf = _timeframe_from_parquet_name(Path(data_file).stem)
                if tf:
                    return tf, f"data_file 文件名 {Path(data_file).name}"

    return None, "无 best_*.json / data_file 可推断，请用 --timeframe 指定"


def _timeframe_from_parquet_name(stem: str) -> str | None:
    for token in reversed(stem.split("_")):
        tf = normalize_timeframe(token)
        if tf:
            return tf
    return None


def _plan_for_symbol(symbol: str, timeframe: str) -> list[Rename]:
    key = artifact_key(symbol, timeframe)
    plan: list[Rename] = []

    strategy = STRATEGIES_DIR / f"best_{symbol}.json"
    if strategy.is_file():
        plan.append(Rename(strategy, STRATEGIES_DIR / f"best_{key}.json"))

    for path in sorted(CHECKPOINT_DIR.glob(f"ckpt_{symbol}_step_*.pt")):
        step_part = path.name.split("_step_", 1)[1]
        plan.append(Rename(path, CHECKPOINT_DIR / f"ckpt_{key}_step_{step_part}"))

    for prefix in ("training_history", "training_time"):
        path = ROOT / f"{prefix}_{symbol}.json"
        if path.is_file():
            plan.append(Rename(path, ROOT / f"{prefix}_{key}.json"))

    for path in sorted(STRATEGIES_DIR.glob(f"strategy_{symbol}_step*.json")):
        suffix = path.name.split(f"strategy_{symbol}_", 1)[1]
        plan.append(Rename(path, STRATEGIES_DIR / f"strategy_{key}_{suffix}"))

    if LOG_DIR.is_dir():
        for path in sorted(LOG_DIR.glob(f"train_{symbol}_*.log")):
            suffix = path.name.split(f"train_{symbol}_", 1)[1]
            plan.append(Rename(path, LOG_DIR / f"train_{key}_{suffix}"))

    return plan


def _apply(plan: list[Rename]) -> tuple[int, int]:
    done = failed = 0
    renamed: list[Rename] = []
    for item in plan:
        if item.dst.exists():
            print(f"  [跳过] 目标已存在: {item.rel_dst}")
            failed += 1
            continue
        try:
            item.dst.parent.mkdir(parents=True, exist_ok=True)
            item.src.rename(item.dst)
            renamed.append(item)
            done += 1
        except OSError as exc:
            print(f"  [失败] {item.rel_src}: {exc}")
            failed += 1
    _rewrite_log_refs(renamed)
    return done, failed


def _rewrite_log_refs(renamed: list[Rename]) -> None:
    """把 training_time_*.json 里记录的日志路径同步成新名。

    训练时长按 log_path 去重，路径不同步会让重命名后的日志被当成新会话再统计一遍。
    """
    log_map = {
        item.rel_src: item.rel_dst
        for item in renamed
        if item.src.parent == LOG_DIR and item.src.suffix == ".log"
    }
    if not log_map:
        return

    for path in sorted(ROOT.glob("training_time_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        sessions = data.get("sessions") if isinstance(data, dict) else None
        if not isinstance(sessions, list):
            continue
        touched = 0
        for row in sessions:
            if not isinstance(row, dict):
                continue
            old = str(row.get("log_path") or "").replace("\\", "/")
            new = log_map.get(old)
            if new:
                row["log_path"] = new
                touched += 1
        if touched:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"  [更新] {path.name} 中 {touched} 条日志路径")


def main() -> int:
    parser = argparse.ArgumentParser(description="迁移训练产物命名（交易所 + 代码 + 周期）")
    parser.add_argument("--symbol", action="append", help="只迁移指定品种，可重复")
    parser.add_argument(
        "--timeframe",
        help=f"强制指定周期（{'/'.join(CANONICAL_TIMEFRAMES)}），无法自动推断时使用",
    )
    parser.add_argument("--apply", action="store_true", help="实际执行重命名（默认仅预演）")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印重命名清单（默认行为，与 --apply 互斥）",
    )
    args = parser.parse_args()
    if args.apply and args.dry_run:
        parser.error("--apply 与 --dry-run 不能同时使用")

    symbols = args.symbol or _legacy_symbols()
    if not symbols:
        print("没有需要迁移的旧命名产物。")
        return 0

    total: list[Rename] = []
    skipped: list[str] = []

    for symbol in symbols:
        timeframe, source = _timeframe_for(symbol, args.timeframe)
        if not timeframe:
            skipped.append(f"{symbol}: {source}")
            continue
        plan = _plan_for_symbol(symbol, timeframe)
        if not plan:
            continue
        print(f"\n[{symbol}] → {artifact_key(symbol, timeframe)}（周期来源: {source}）")
        for item in plan:
            print(f"  {item.rel_src}\n    → {item.rel_dst}")
        total.extend(plan)

    print(f"\n共 {len(total)} 个文件待重命名。")
    for line in skipped:
        print(f"[警告] 跳过 {line}")

    if not args.apply:
        print("这是预演（dry-run）。确认无误后加 --apply 执行。")
        return 0

    done, failed = _apply(total)
    print(f"已重命名 {done} 个文件，失败/跳过 {failed} 个。")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
