"""东方财富数据源（A 股，后复权口径）。

东方财富的分钟线只保留约 31 个交易日（实测 5min=1488 / 15min=496 / 30min=248 /
60min=124 根），而实盘信号需要 800 根（特征 warm-up 360 + 因子滚动归一化窗口
500，见 strategy_manager.live_signal._min_bars）。所以本数据源不是单纯的 HTTP
拉取，而是「本地后复权 parquet 作历史底座 + 东方财富补最新段」的拼接源：

    parquet(BaoStock 后复权，覆盖到导出日) ─┐
                                            ├─→ 统一后复权尺度的连续序列
    东方财富(不复权，覆盖最近 31 个交易日) ─┘

为什么最新段取「不复权」再自己缩放，而不是直接用东方财富的后复权：
实测东方财富 fqt=2 的后复权序列并非原始价格的纯乘法缩放，复权因子在窗口内
持续漂移（离散度约 9e-2）；而它的不复权价格与 BaoStock 逐根完全一致（离散度
0），且 BaoStock 后复权 / 东方财富不复权 = 严格常数（离散度 3.7e-16）。故用
重叠区实测出的常数因子把不复权段抬到后复权尺度，拼接点可做到机器精度连续。

parquet 由 download_baostock_klines.py 导出。因东方财富只回溯 31 个交易日，
parquet 超过这个时长未重导就会与最新段失去重叠，此时明确报错而非静默错配。
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

from utils.naming import resolve_ashare_market
from web.data_sources.base import Bar, DataSource, DataSourceUnavailable

_CST = timezone(timedelta(hours=8))

# 项目周期 → (东方财富 klt, parquet 文件后缀)
_TF: dict[str, tuple[str, str]] = {
    "5m": ("5", "5min"),
    "15m": ("15", "15min"),
    "30m": ("30", "30min"),
    "1h": ("60", "60min"),
    "1d": ("101", "daily"),
}

# A 股午后收盘时刻，用于判断当日的日线 bar 是否已收盘
_SESSION_CLOSE = (15, 0)

# 重叠区比值离散度超过此值，说明区间内发生过除权，缩放因子不再是常数
_RATIO_DISPERSION_WARN = 1e-3

# 计算缩放因子时取重叠区末尾多少根（贴近拼接点，保证拼接处连续）
_RATIO_TAIL = 20

_PRESETS = ["600028", "600519", "000001", "300750", "601318", "000858"]


def _hfq_dir() -> Path:
    from config import Config
    return Path(getattr(Config, "HFQ_PARQUET_DIR", r"D:\Code\A-shareMarketData\parquet_hfq\stocks"))


def _pure_code(symbol: str) -> str:
    """600028 / SH600028 → 600028。"""
    market = resolve_ashare_market(symbol)
    if not market:
        raise DataSourceUnavailable(f"无法识别 A 股代码: {symbol}")
    return market[1]


class EastMoneySource(DataSource):
    kind = "eastmoney"
    label = "东方财富"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # {(code, period): (mtime, bars)} —— parquet 底座缓存，按文件 mtime 失效
        self._hist_cache: dict[tuple[str, str], tuple[float, list[Bar]]] = {}

    # ── 接口实现 ─────────────────────────────────────────────

    def available(self) -> tuple[bool, str]:
        try:
            import curl_cffi  # noqa: F401
        except ImportError:
            try:
                import requests  # noqa: F401
            except ImportError:
                return (False, "未安装 curl_cffi 或 requests：pip install curl_cffi")
        d = _hfq_dir()
        if not d.is_dir():
            return (False, f"后复权数据目录不存在: {d}（先跑 download_baostock_klines.py）")
        n = len(list(d.glob("*.parquet")))
        if n == 0:
            return (False, f"{d} 下没有 parquet（先跑 download_baostock_klines.py）")
        return (True, f"后复权口径 · 本地 {n} 个数据文件 + 东方财富最新段")

    def supported_timeframes(self) -> list[str]:
        return list(_TF.keys())

    def preset_symbols(self) -> list[str]:
        """优先列出本地已有后复权数据的品种（只有它们能凑够 800 根）。"""
        d = _hfq_dir()
        if not d.is_dir():
            return list(_PRESETS)
        codes = sorted({p.stem.rsplit("_", 1)[0] for p in d.glob("*.parquet")})
        return codes[:50] if codes else list(_PRESETS)

    def fetch_bars(
        self, symbol: str, timeframe: str, n: int, drop_forming: bool = True
    ) -> list[Bar]:
        if timeframe not in _TF:
            raise DataSourceUnavailable(f"东方财富源不支持周期 {timeframe}")
        code = _pure_code(symbol)

        hist = self._load_history(code, timeframe)
        recent = self._fetch_recent(code, timeframe)
        bars = self._splice(hist, recent, code, timeframe)

        if drop_forming:
            bars = self._drop_forming(bars, timeframe)
        return bars[-n:]

    # ── 本地后复权底座 ───────────────────────────────────────

    def _load_history(self, code: str, timeframe: str) -> list[Bar]:
        period = _TF[timeframe][1]
        path = _hfq_dir() / f"{code}_{period}.parquet"
        if not path.exists():
            raise DataSourceUnavailable(
                f"缺少后复权数据 {path.name}；请先运行："
                f"python download_baostock_klines.py --symbols {code} --timeframes {period}"
            )

        mtime = path.stat().st_mtime
        key = (code, period)
        with self._lock:
            cached = self._hist_cache.get(key)
            if cached and cached[0] == mtime:
                return cached[1]

        import pandas as pd

        df = pd.read_parquet(path)
        vol_col = "tick_volume" if "tick_volume" in df.columns else "volume"
        df = df.sort_values("time").drop_duplicates("time", keep="last")
        bars = [
            Bar(
                ts=int(r.time),
                open=float(r.open),
                high=float(r.high),
                low=float(r.low),
                close=float(r.close),
                volume=float(getattr(r, vol_col)),
            )
            for r in df.itertuples(index=False)
        ]
        with self._lock:
            self._hist_cache[key] = (mtime, bars)
        return bars

    # ── 东方财富最新段（不复权）─────────────────────────────

    def _fetch_recent(self, code: str, timeframe: str) -> list[Bar]:
        from web.data_sources import _eastmoney_api as api

        klt = _TF[timeframe][0]
        try:
            if timeframe == "1d":
                rows = api.fetch_stock_daily_recent(code, n=1200, adjust="none")
            else:
                now = datetime.now(_CST)
                start = (now - timedelta(days=90)).strftime("%Y-%m-%d %H:%M:%S")
                rows = api.fetch_stock_minute(
                    code, period=klt,
                    start_date=start,
                    end_date=now.strftime("%Y-%m-%d %H:%M:%S"),
                    adjust="none",
                )
        except api.EastMoneyError as exc:
            # 东方财富不可用时退化为「只用本地底座」，由上层判断 bar 数是否够
            raise DataSourceUnavailable(f"东方财富行情获取失败: {exc}") from exc

        out: list[Bar] = []
        for r in rows:
            dt = r["time"]
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_CST)
            out.append(
                Bar(
                    ts=int(dt.timestamp()),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    volume=float(r["volume"]),
                )
            )
        out.sort(key=lambda b: b.ts)
        return out

    # ── 拼接 ─────────────────────────────────────────────────

    @staticmethod
    def _splice(
        hist: list[Bar], recent: list[Bar], code: str, timeframe: str
    ) -> list[Bar]:
        """把不复权的最新段抬到后复权尺度后接到底座末尾。"""
        if not hist:
            raise DataSourceUnavailable(f"{code} 本地后复权数据为空")
        if not recent:
            return hist

        hist_map = {b.ts: b for b in hist}
        overlap = [b for b in recent if b.ts in hist_map]
        if not overlap:
            last_local = datetime.fromtimestamp(hist[-1].ts, _CST).strftime("%Y-%m-%d")
            first_em = datetime.fromtimestamp(recent[0].ts, _CST).strftime("%Y-%m-%d")
            raise DataSourceUnavailable(
                f"{code} 本地后复权数据已过期（截至 {last_local}，"
                f"东方财富最早只到 {first_em}，两者无重叠）。请重新导出："
                f"python download_baostock_klines.py --symbols {code} "
                f"--timeframes {_TF[timeframe][1]}"
            )

        # 缩放因子只取贴近拼接点的一小段：复权因子在除权日会变，只有拼接点当时
        # 的因子才能保证接缝连续。整个重叠区的离散度不可用作判据——日线重叠区
        # 长达数年，必然跨多次除权。
        tail = overlap[-_RATIO_TAIL:]
        ratios = [hist_map[b.ts].close / b.close for b in tail if b.close > 0]
        if not ratios:
            raise DataSourceUnavailable(f"{code} 重叠区价格无效，无法对齐复权尺度")

        k_price = median(ratios)
        disp = (max(ratios) - min(ratios)) / k_price
        if disp > _RATIO_DISPERSION_WARN:
            # 这一小段内就发生了除权，中位数会混进除权前后两个因子。
            # 拼接点当根的因子才是接缝处该用的那个。
            k_price = ratios[-1]
            from loguru import logger

            logger.warning(
                f"[东方财富] {code} {timeframe} 拼接点邻近 {len(tail)} 根内发生除权"
                f"（因子离散 {disp:.2e}），改用拼接点当根因子 {k_price:.6f}；"
                f"建议重新导出后复权数据以消除追加段的除权跳空"
            )

        # 成交量单位不同（BaoStock 记「股」，东方财富记「手」，相差 100 倍）；
        # 复权不改成交量，故该比值不受除权影响
        vol_ratios = [
            hist_map[b.ts].volume / b.volume for b in tail if b.volume > 0
        ]
        k_vol = median(vol_ratios) if vol_ratios else 100.0

        cut = hist[-1].ts
        appended = [
            Bar(
                ts=b.ts,
                open=b.open * k_price,
                high=b.high * k_price,
                low=b.low * k_price,
                close=b.close * k_price,
                volume=b.volume * k_vol,
            )
            for b in recent
            if b.ts > cut
        ]
        return hist + appended

    # ── 收盘判定 ─────────────────────────────────────────────

    @staticmethod
    def _drop_forming(bars: list[Bar], timeframe: str) -> list[Bar]:
        """剔除仍在形成中的 bar。

        分钟线的 ts 是收盘时刻，未收盘即 ts > now。日线的 ts 是当日 00:00，
        无法用同一判据，需单独比对当日收盘时刻。
        """
        if not bars:
            return bars
        now = datetime.now(_CST)
        if timeframe == "1d":
            close_today = now.replace(
                hour=_SESSION_CLOSE[0], minute=_SESSION_CLOSE[1],
                second=0, microsecond=0,
            )
            out = list(bars)
            while out:
                d = datetime.fromtimestamp(out[-1].ts, _CST).date()
                if d > now.date() or (d == now.date() and now < close_today):
                    out.pop()
                    continue
                break
            return out

        now_ts = int(time.time())
        out = list(bars)
        while out and out[-1].ts > now_ts:
            out.pop()
        return out
