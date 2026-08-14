"""
download_baostock_klines.py — 从 BaoStock 导出 A 股后复权 K 线

输出格式与项目其余 parquet 一致：
    {code}_{period}.parquet
    列: time, open, high, low, close, tick_volume
    time 为真实 Unix 秒（int64）

周期映射（后缀由 utils.naming.TIMEFRAME_ALIASES 解析）:
    5min -> M5, 15min -> M15, 30min -> M30, 60min -> H1, daily -> D1

为什么用 BaoStock 而非东方财富做后复权：实测东方财富 fqt=2 的后复权序列
并非原始价格的纯乘法缩放（复权因子在窗口内持续漂移，离散度 ~9e-2），
而 BaoStock adjustflag=1 的后复权 / 东方财富不复权 = 严格常数（离散 3.7e-16）。
故训练底座取 BaoStock 后复权，实时最新段取东方财富不复权再乘常数因子对齐。

时间戳约定：
  - 分钟线用 bar 收盘时刻（与东方财富分钟线一致，实测两家时间戳可逐根对齐）
  - 日线用当日 00:00 北京时间（与东方财富日线一致）
  - 一律写真实 Unix 秒，不再除以 1000。旧导出工具曾把秒除以 1000 存整数，
    精度退化到 1000 秒，而 ParquetDataManager.load() 按 time 去重，
    导致 5min 数据 66.7%、15min 数据 7.6% 被静默丢弃。

用法:
    python download_baostock_klines.py --symbols 600028 --timeframes 15min,60min,daily
    python download_baostock_klines.py --symbols 600028,000001 --out D:\\Code\\A-shareMarketData\\parquet_hfq\\stocks
    python download_baostock_klines.py --symbols-file codes.txt --resume
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import baostock as bs
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from utils.naming import resolve_ashare_market

DEFAULT_OUT = Path(r"D:\Code\A-shareMarketData\parquet_hfq\stocks")

CST = timezone(timedelta(hours=8))

# BaoStock 分钟线最早约 2020-01-02；日线可回溯到 1990。起始日给足即可。
DEFAULT_START = "1990-01-01"

# 周期后缀 → BaoStock frequency
TIMEFRAMES: dict[str, str] = {
    "5min": "5",
    "15min": "15",
    "30min": "30",
    "60min": "60",
    "daily": "d",
}

# adjustflag: 1=后复权, 2=前复权, 3=不复权
ADJUST_HFQ = "1"

_COLUMNS = ["time", "open", "high", "low", "close", "tick_volume"]

_MINUTE_FIELDS = "date,time,open,high,low,close,volume"
_DAILY_FIELDS = "date,open,high,low,close,volume"


class BaostockError(RuntimeError):
    """BaoStock 查询失败。"""


def to_bs_code(symbol: str) -> str:
    """600028 → sh.600028；000001 → sz.000001。"""
    market = resolve_ashare_market(symbol)
    if not market:
        raise ValueError(f"无法识别 A 股代码: {symbol}")
    prefix, pure = market
    if prefix == "BJ":
        raise ValueError(f"BaoStock 不提供北交所数据: {symbol}")
    return f"{prefix.lower()}.{pure}"


def _minute_ts(raw: str) -> int:
    """BaoStock 分钟线 time 字段 20260803094500000 → bar 收盘时刻 Unix 秒。"""
    dt = datetime(
        year=int(raw[0:4]), month=int(raw[4:6]), day=int(raw[6:8]),
        hour=int(raw[8:10]), minute=int(raw[10:12]), second=int(raw[12:14]),
        tzinfo=CST,
    )
    return int(dt.timestamp())


def _daily_ts(raw: str) -> int:
    """BaoStock 日线 date 字段 2026-08-03 → 当日 00:00 北京时间 Unix 秒。"""
    y, m, d = raw.split("-")
    return int(datetime(int(y), int(m), int(d), tzinfo=CST).timestamp())


def fetch_klines(symbol: str, period: str, start: str, end: str) -> pd.DataFrame:
    """拉取单个品种/周期的后复权 K 线，返回规范化 DataFrame。"""
    frequency = TIMEFRAMES[period]
    is_daily = frequency == "d"
    fields = _DAILY_FIELDS if is_daily else _MINUTE_FIELDS

    rs = bs.query_history_k_data_plus(
        to_bs_code(symbol), fields,
        start_date=start, end_date=end,
        frequency=frequency, adjustflag=ADJUST_HFQ,
    )
    if rs.error_code != "0":
        raise BaostockError(f"{rs.error_code}: {rs.error_msg}")

    records: list[dict] = []
    while rs.next():
        row = dict(zip(rs.fields, rs.get_row_data()))
        # 停牌日 BaoStock 返回空串价格，直接跳过
        if not row.get("close"):
            continue
        try:
            ts = _daily_ts(row["date"]) if is_daily else _minute_ts(row["time"])
            records.append(
                {
                    "time": ts,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "tick_volume": int(float(row["volume"] or 0)),
                }
            )
        except (ValueError, KeyError):
            continue

    if not records:
        return pd.DataFrame(columns=_COLUMNS)

    df = pd.DataFrame(records)
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return df.astype(
        {
            "time": "int64",
            "open": "float32",
            "high": "float32",
            "low": "float32",
            "close": "float32",
            "tick_volume": "int64",
        }
    )


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def fmt_range(df: pd.DataFrame) -> str:
    if df.empty:
        return "无数据"
    t0 = datetime.fromtimestamp(int(df["time"].iloc[0]), tz=CST).strftime("%Y-%m-%d")
    t1 = datetime.fromtimestamp(int(df["time"].iloc[-1]), tz=CST).strftime("%Y-%m-%d")
    return f"{t0} ~ {t1}"


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {"done": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"done": []}


def parse_symbols(args: argparse.Namespace) -> list[str]:
    if args.symbols_file:
        text = Path(args.symbols_file).read_text(encoding="utf-8")
        codes = [ln.strip() for ln in text.splitlines()]
    else:
        codes = [s.strip() for s in (args.symbols or "").split(",")]
    out = [c for c in codes if c and not c.startswith("#")]
    if not out:
        raise SystemExit("未指定品种：用 --symbols 或 --symbols-file")
    return out


def run(symbols: list[str], periods: list[str], out_dir: Path,
        start: str, end: str, resume: bool) -> None:
    manifest_path = out_dir / "baostock_download_manifest.json"
    manifest = load_manifest(manifest_path)
    done: set[str] = set(manifest.get("done") or []) if resume else set()

    total = len(symbols) * len(periods)
    finished = ok = skipped = failed = 0

    logger.info(f"输出目录: {out_dir}")
    logger.info(f"品种 {len(symbols)} 个 × 周期 {len(periods)} 个 = {total} 个任务")
    logger.info(f"区间 {start} ~ {end}，复权方式: 后复权 (adjustflag=1)")

    for symbol in symbols:
        for period in periods:
            finished += 1
            key = f"{symbol}_{period}"
            tag = f"[{finished}/{total}] {key}"

            if key in done:
                skipped += 1
                logger.info(f"{tag} 已完成，跳过")
                continue

            try:
                df = fetch_klines(symbol, period, start, end)
            except (BaostockError, ValueError) as exc:
                failed += 1
                logger.error(f"{tag} 失败: {exc}")
                continue

            if df.empty:
                failed += 1
                logger.warning(f"{tag} 无数据")
                continue

            path = out_dir / f"{symbol}_{period}.parquet"
            save_parquet(df, path)
            ok += 1
            logger.success(f"{tag} {len(df)} 根 | {fmt_range(df)} → {path.name}")

            done.add(key)
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps({"done": sorted(done)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    logger.info(f"完成: 成功 {ok} / 跳过 {skipped} / 失败 {failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="从 BaoStock 导出 A 股后复权 K 线")
    parser.add_argument("--symbols", help="逗号分隔的股票代码，如 600028,000001")
    parser.add_argument("--symbols-file", help="每行一个代码的文本文件")
    parser.add_argument(
        "--timeframes", default="15min,60min,daily",
        help=f"逗号分隔的周期，可选 {','.join(TIMEFRAMES)}（默认 15min,60min,daily）",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录")
    parser.add_argument("--start", default=DEFAULT_START, help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default="", help="结束日期 YYYY-MM-DD（默认今天）")
    parser.add_argument("--resume", action="store_true", help="跳过 manifest 中已完成的任务")
    args = parser.parse_args()

    periods = [p.strip() for p in args.timeframes.split(",") if p.strip()]
    unknown = [p for p in periods if p not in TIMEFRAMES]
    if unknown:
        raise SystemExit(f"未知周期 {unknown}，可选: {','.join(TIMEFRAMES)}")

    symbols = parse_symbols(args)
    end = args.end or datetime.now(CST).strftime("%Y-%m-%d")

    lg = bs.login()
    if lg.error_code != "0":
        raise SystemExit(f"BaoStock 登录失败: {lg.error_code} {lg.error_msg}")
    try:
        run(symbols, periods, Path(args.out), args.start, end, args.resume)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
