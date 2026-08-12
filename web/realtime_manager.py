"""实时信号引擎：多品种 / 多周期并发调度。

- 每个「监控项」= (数据源, 品种, 周期, 策略因子)。
- 后台线程按周期自适应节奏轮询，出现新 bar 才重算，信号取最后已收盘 bar。
- 共享 (源,品种,周期) 的 K 线抓取结果做短 TTL 缓存，避免重复请求。
- 监控清单持久化到 web_settings，重启恢复。
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any

from model_core.vocab import VOCAB_VERSION
from strategy_manager.live_signal import evaluate_signal, min_exposure
from web.data_sources.base import bars_to_raw_dict
from web.data_sources.factory import SOURCE_KINDS, get_source
from web.settings import load_settings, save_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 每个周期的轮询节奏（秒）
_CADENCE = {
    "1m": 15, "5m": 30, "15m": 45, "30m": 60,
    "1h": 60, "4h": 120, "1d": 300, "1w": 600, "1M": 600,
}
# K 线周期长度（秒）；用于推算「下一根已收盘 bar」时间
_TF_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
    "1M": 2592000,  # 近似 30 天
}
_DEFAULT_CADENCE = 60
_N_BARS = 3500                # 每次拉取的历史 bar 数（喂给特征引擎，需 ≥ Config.MIN_BARS=3000）
_HISTORY_LEN = 60             # 保留的信号强度历史点数（供 sparkline）
_VALID_KINDS = {k for k, _ in SOURCE_KINDS}

_CST = timezone(timedelta(hours=8))

# bar.ts 语义为「收盘时刻」的数据源。其余源（MT5 / OKX / TradingView）的 ts 是
# 开盘时刻，收盘要再加一个 period。搞反会让倒计时整体偏移一根 bar。
_TS_IS_CLOSE_SOURCES = frozenset({"eastmoney", "tongdaxin", "domestic_futures"})
# 交易时段按 A 股连续竞价（09:30-11:30 / 13:00-15:00）推算的源
_ASHARE_SOURCES = frozenset({"eastmoney", "tongdaxin"})
# 统计 bars_per_day 时按北京时间分日的源；其余按 UTC
_CST_MARKET_SOURCES = frozenset({"eastmoney", "tongdaxin", "domestic_futures"})

# A 股连续竞价的两段，(起点时/分, 时长秒)；分钟 bar 的合法收盘时刻由此枚举
_ASHARE_SESSIONS = ((9, 30, 7200), (13, 0, 7200))
_ASHARE_DAILY_CLOSE = (15, 0)


def _cadence_for(tf: str) -> int:
    return _CADENCE.get(tf, _DEFAULT_CADENCE)


def _bars_per_day(bars: list, source: str, sample: int = 300) -> float | None:
    """从真实 K 线数出「一个交易日几根 bar」，供前端把 horizon 换算成白话时间。

    不硬编码各市场的交易时段表：A 股 1h 实际每天只有 4 根（10:30/11:30/14:00/
    15:00），按 24h 折算会把「未来 10 根」说成 10 小时，与实际的 2.5 个交易日
    差一倍以上。直接按日期分组计数最稳，换市场也不用改表。

    首尾两日通常被 sample 截断或尚未走完，取中间各日的中位数。
    """
    if not bars:
        return None
    tz = _CST if source in _CST_MARKET_SOURCES else timezone.utc
    counts: dict[Any, int] = {}
    order: list[Any] = []
    for b in bars[-sample:]:
        d = datetime.fromtimestamp(int(b.ts), tz).date()
        if d not in counts:
            counts[d] = 0
            order.append(d)
        counts[d] += 1
    if not order:
        return None
    if len(order) <= 2:
        return float(counts[order[0]])
    return float(median(counts[d] for d in order[1:-1]))


def _ashare_session_closes(day, period_s: int) -> list[int]:
    """某个交易日内所有合法的分钟 bar 收盘时刻（Unix 秒，升序）。

    period_s=3600 得 10:30/11:30/14:00/15:00，与东方财富返回的 60min 序列一致。
    """
    out: list[int] = []
    for hh, mm, span in _ASHARE_SESSIONS:
        base = datetime(day.year, day.month, day.day, hh, mm, tzinfo=_CST)
        for i in range(1, span // period_s + 1):
            out.append(int((base + timedelta(seconds=period_s * i)).timestamp()))
    return sorted(out)


def _ashare_next_minute_close(after_ts: int, period_s: int, limit_days: int = 8) -> int | None:
    """A 股分钟线：after_ts 之后的第一个合法收盘时刻，自动跳过午休与周末。"""
    if period_s <= 0 or period_s > 7200:
        return None
    after_dt = datetime.fromtimestamp(after_ts, _CST)
    for i in range(limit_days):
        d = (after_dt + timedelta(days=i)).date()
        if d.weekday() >= 5:
            continue
        for cts in _ashare_session_closes(d, period_s):
            if cts > after_ts:
                return cts
    return None


def _ashare_next_daily_close(after_ts: int, limit_days: int = 8) -> int | None:
    """A 股日线：after_ts 之后的第一个 15:00 收盘（跳过周末）。"""
    after_dt = datetime.fromtimestamp(after_ts, _CST)
    for i in range(limit_days):
        d = (after_dt + timedelta(days=i)).date()
        if d.weekday() >= 5:
            continue
        cts = int(datetime(
            d.year, d.month, d.day,
            _ASHARE_DAILY_CLOSE[0], _ASHARE_DAILY_CLOSE[1], tzinfo=_CST,
        ).timestamp())
        if cts > after_ts:
            return cts
    return None


def _next_bar_close_at(
    last_bar_ts: int | None,
    timeframe: str,
    now: float | None = None,
    source: str | None = None,
) -> int | None:
    """根据最后已收盘 bar 的时间戳，推算下次收盘（即下次信号更新）的 Unix 秒。

    bar.ts 的语义按源区分（见 _TS_IS_CLOSE_SOURCES）：东方财富等源的分钟线 ts
    就是收盘时刻，日线 ts 是当日 00:00；MT5 / OKX 等源的 ts 是开盘时刻。把后者
    的口径套到前者上，倒计时会整体提前一根 bar——例如 11:30 收盘的 H1 会被算成
    12:30 再判断，而 A 股那时正在午休，真正的下一根要等到 14:00。

    A 股源还要按连续竞价时段推算，跳过午休与周末，否则倒计时会指向 12:00 这种
    根本不会收盘的时刻。

    若最后一根已收盘 bar 已过时太久，视为休市/断档，返回 None，避免在周末等时段
    虚构「几分钟后更新」的倒计时。阈值取 max(2×period, 7200)（至少 2 小时），
    确保跨过 A 股/期货午休而不误报休市。

    返回值可能早于 now（轮询还没追上刚收盘的那根 bar），此时前端显示
    「即将重新判断…」，收到新 bar 后自然推进。
    """
    if last_bar_ts is None:
        return None
    period = _TF_SECONDS.get(timeframe)
    if not period:
        return None
    now_i = int(now if now is not None else time.time())
    last_ts = int(last_bar_ts)
    ashare = source in _ASHARE_SOURCES
    minute_tf = timeframe not in ("1d", "1w", "1M")

    # 最后一根已收盘 bar 的收盘时刻
    if ashare and not minute_tf:
        # 日线 ts 是当日 00:00，实际收盘在当日 15:00
        day = datetime.fromtimestamp(last_ts, _CST)
        last_close = int(day.replace(
            hour=_ASHARE_DAILY_CLOSE[0], minute=_ASHARE_DAILY_CLOSE[1],
            second=0, microsecond=0,
        ).timestamp())
    elif source in _TS_IS_CLOSE_SOURCES:
        last_close = last_ts
    else:
        last_close = last_ts + period

    tolerance = max(period * 2, 7200)
    # 仍未到收盘（常见于数据源时钟快于本机、或未剔除形成中 bar）
    if last_close > now_i:
        return last_close
    # 正常交易中：上一根收盘距今至多 tolerance 秒
    if now_i - last_close > tolerance:
        return None

    if ashare:
        return (
            _ashare_next_minute_close(last_close, period) if minute_tf
            else _ashare_next_daily_close(last_close)
        )

    nxt = last_close + period
    while nxt <= now_i:
        nxt += period
        if nxt - last_close > tolerance:
            return None
    return nxt


def _ensure_closed_bars(bars: list, timeframe: str, now: float | None = None) -> list:
    """按本机时钟剔掉时间戳仍在未来的 K 线（双保险，防数据源时钟偏快）。

    各数据源的 fetch_bars(drop_forming=True) 已负责剔除「正在形成」的 bar；
    这里只删 ts > now 的明显异常 bar（数据源时钟偏快导致返回了未来 bar）。

    不再用 `ts + period > now` 判断：该式假设 ts=开盘时刻，对 A 股日线（15:00
    收盘但 period 按 86400 秒算）会在收盘当晚误删当天已收盘 bar——因为
    ts+86400 落到次日，恒大于当晚的 now。改用 ts>now 后，已收盘 bar 的 ts
    必然 <= now，不会被误删；而真正未收盘/未来的 bar 由各源 drop_forming 处理。
    """
    if not bars:
        return bars
    now_i = int(now if now is not None else time.time())
    out = list(bars)
    while out and int(out[-1].ts) > now_i:
        out.pop()
    return out


def _bin_profile(calibration: dict[str, Any] | None) -> list[dict[str, float]] | None:
    """抽出各档的 (区间, 上涨概率, 有效波动率) 摘要，供前端画分布条。

    每策略只解析一次：档位是训练产物，运行期不变，不必每轮下发完整校准表。
    """
    if not calibration:
        return None
    out = []
    for b in calibration.get("bins") or []:
        try:
            out.append({
                "lo": float(b["lo"]),
                "hi": float(b["hi"]),
                "prob_up": float(b["prob_up"]),
                "move_rate": float(b.get("move_rate", 1.0)),
            })
        except (KeyError, TypeError, ValueError):
            return None
    return out or None


def _load_strategy_meta(path: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"formula": data, "vocab_version": "legacy", "symbol": None,
                "timeframe": None, "best_score": None, "calibration": None,
                "bin_profile": None}
    cal = data.get("calibration")
    cal = cal if isinstance(cal, dict) and cal.get("bins") else None
    return {
        "formula": data.get("formula"),
        "vocab_version": data.get("vocab_version"),
        "symbol": data.get("symbol"),
        "timeframe": data.get("timeframe"),
        "best_score": data.get("best_score"),
        # 「因子值 → 上涨概率」映射表，训练末尾生成；老策略文件没有这个字段，
        # 此时实时页只能给仓位口径，不报概率。
        "calibration": cal,
        "bin_profile": _bin_profile(cal),
    }


@dataclass
class WatchTask:
    id: str
    source: str
    symbol: str
    timeframe: str
    strategy_file: str
    strategy_name: str
    formula: list[int]
    vocab_version: str | None
    strategy_symbol: str | None
    strategy_timeframe: str | None
    best_score: float | None
    cadence_s: int
    # 概率校准表；None 表示该策略训练时没生成，实时只能给仓位口径
    calibration: dict[str, Any] | None = None
    # 各档摘要（静态，训练产物），供前端画因子位置分布条
    bin_profile: list[dict[str, float]] | None = None
    # 运行时状态
    state: str = "pending"          # pending|ok|insufficient|error
    direction: str | None = None
    prob_up: float | None = None
    prob_samples: int | None = None
    prob_reliable: bool = False
    # 该档历史上真的走出有效波动的比例；conditional 标记 prob_up 是否为
    # 「有效波动条件下」的概率（取决于策略训练时有没有开中性带）
    move_rate: float | None = None
    conditional: bool = False
    # 无条件三分结局（涨 / 跌 / 基本不动），三者之和为 1
    p_up: float | None = None
    p_down: float | None = None
    p_flat: float | None = None
    # 该档历史平均未来收益（对数）与全样本上涨基准率
    mean_ret: float | None = None
    base_rate: float | None = None
    # 因子是否进入训练时会表态的极端区间；未进入时一律观望（旧校准表恒为 True）
    in_call_zone: bool = True
    # 距表态门槛还差多少，以及需要往哪个方向走
    call_gap: float | None = None
    call_gap_side: str | None = None
    edge_lo: float | None = None
    edge_hi: float | None = None
    # 因子落在第几档 / 共几档
    bin_index: int | None = None
    n_bins: int | None = None
    coverage: float | None = None
    horizon: int | None = None
    # 一个交易日几根 bar，用于把 horizon 换算成白话时间窗
    bars_per_day: float | None = None
    strength: float | None = None
    position: float | None = None
    factor_value: float | None = None
    bars_used: int | None = None
    last_bar_ts: int | None = None
    updated_at: float | None = None
    message: str = ""
    warn: str = ""
    next_due: float = 0.0
    history: deque = field(default_factory=lambda: deque(maxlen=_HISTORY_LEN))

    def to_public(self) -> dict[str, Any]:
        now = time.time()
        next_close = _next_bar_close_at(
            self.last_bar_ts, self.timeframe, now, source=self.source
        )
        live = next_close is not None
        return {
            "id": self.id,
            "source": self.source,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "strategy_name": self.strategy_name,
            "strategy_symbol": self.strategy_symbol,
            "strategy_timeframe": self.strategy_timeframe,
            "best_score": self.best_score,
            "state": self.state,
            "direction": self.direction,
            "prob_up": self.prob_up,
            "prob_samples": self.prob_samples,
            "prob_reliable": self.prob_reliable,
            "move_rate": self.move_rate,
            "conditional": self.conditional,
            "p_up": self.p_up,
            "p_down": self.p_down,
            "p_flat": self.p_flat,
            "mean_ret": self.mean_ret,
            "base_rate": self.base_rate,
            "in_call_zone": self.in_call_zone,
            "call_gap": self.call_gap,
            "call_gap_side": self.call_gap_side,
            "edge_lo": self.edge_lo,
            "edge_hi": self.edge_hi,
            "bin_index": self.bin_index,
            "n_bins": self.n_bins,
            "bin_profile": self.bin_profile,
            "coverage": self.coverage,
            "horizon": self.horizon,
            "bars_per_day": self.bars_per_day,
            "has_calibration": self.calibration is not None,
            "strength": self.strength,
            "position": self.position,
            "factor_value": self.factor_value,
            "bars_used": self.bars_used,
            "last_bar_ts": self.last_bar_ts,
            "session_live": live,
            "next_bar_close_at": next_close,
            "seconds_to_next": (
                max(0, int(next_close - now)) if next_close is not None else None
            ),
            "updated_at": self.updated_at,
            "message": self.message,
            "tv_blocked": self.message == "TV_CONNECTIVITY_BLOCKED",
            "warn": self.warn,
            "threshold": min_exposure(),
            "history": list(self.history),
            # history 里存的是概率还是强度，取决于策略有没有校准表
            "history_kind": "prob" if self.prob_up is not None else "strength",
        }

    def persist_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "strategy_file": self.strategy_file,
        }


class RealtimeManager:
    def __init__(self) -> None:
        self._tasks: dict[str, WatchTask] = {}
        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rt")
        self._inflight: set[str] = set()
        self._inflight_lock = threading.Lock()
        # K线缓存：(kind,symbol,tf) -> (monotonic_ts, bars)
        self._bar_cache: dict[tuple[str, str, str], tuple[float, list]] = {}
        self._loaded = False
        self._tv_blocked_until = 0.0

    # ── 持久化 ──────────────────────────────────────────────────────────
    def load_persisted(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        watches = load_settings().get("realtime_watches") or []
        for w in watches:
            try:
                self._add_task_internal(
                    w["source"], w["symbol"], w["timeframe"], w["strategy_file"],
                    persist=False,
                )
            except Exception:
                continue
        if self._tasks:
            self._ensure_thread()

    def _persist(self) -> None:
        save_settings({"realtime_watches": [t.persist_dict() for t in self._tasks.values()]})

    # ── 增删 ────────────────────────────────────────────────────────────
    def add_watch(self, source: str, symbol: str, timeframe: str, strategy_file: str) -> dict[str, Any]:
        task = self._add_task_internal(source, symbol, timeframe, strategy_file, persist=True)
        self._ensure_thread()
        return task.to_public()

    def _add_task_internal(
        self, source: str, symbol: str, timeframe: str, strategy_file: str, persist: bool
    ) -> WatchTask:
        source = (source or "").strip()
        symbol = (symbol or "").strip()
        timeframe = (timeframe or "").strip()
        if source not in _VALID_KINDS:
            raise ValueError(f"未知数据源: {source}")
        if not symbol:
            raise ValueError("请填写品种")
        src = get_source(source)
        if timeframe not in src.supported_timeframes():
            raise ValueError(f"{src.label} 不支持周期 {timeframe}")

        path = strategy_file
        if not Path(path).is_absolute():
            path = str((PROJECT_ROOT / path).resolve())
        if not Path(path).exists():
            raise ValueError(f"策略文件不存在: {strategy_file}")
        meta = _load_strategy_meta(path)
        if not meta.get("formula"):
            raise ValueError("策略文件缺少 formula")

        name = Path(path).stem
        task_id = f"{source}:{symbol}:{timeframe}:{name}"

        warn = ""
        if meta.get("vocab_version") and meta["vocab_version"] not in (VOCAB_VERSION, "legacy"):
            warn = f"词表版本不符（{meta['vocab_version']} vs {VOCAB_VERSION}），信号可能失真"
        elif meta.get("symbol") and meta["symbol"] != symbol:
            warn = f"该因子为 {meta['symbol']} 训练，跨品种运行仅供参考"
        elif not meta.get("calibration"):
            warn = "该策略没有概率校准表（训练时未生成），只能给因子强度，无法给上涨概率"

        task = WatchTask(
            id=task_id,
            source=source,
            symbol=symbol,
            timeframe=timeframe,
            strategy_file=path,
            strategy_name=name,
            formula=[int(t) for t in meta["formula"]],
            vocab_version=meta.get("vocab_version"),
            strategy_symbol=meta.get("symbol"),
            strategy_timeframe=meta.get("timeframe"),
            best_score=meta.get("best_score"),
            cadence_s=_cadence_for(timeframe),
            calibration=meta.get("calibration"),
            bin_profile=meta.get("bin_profile"),
            warn=warn,
            next_due=0.0,
        )
        with self._lock:
            self._tasks[task_id] = task
            if persist:
                self._persist()
        return task

    def remove_watch(self, task_id: str) -> bool:
        with self._lock:
            existed = self._tasks.pop(task_id, None) is not None
            if existed:
                self._persist()
        return existed

    def clear(self) -> None:
        with self._lock:
            self._tasks.clear()
            self._persist()

    # ── 状态 ────────────────────────────────────────────────────────────
    def status(self) -> dict[str, Any]:
        with self._lock:
            watches = [t.to_public() for t in self._tasks.values()]
        nearest = None
        for w in watches:
            s = w.get("seconds_to_next")
            if s is None:
                continue
            if nearest is None or s < nearest:
                nearest = s
        return {
            "running": self._running,
            "count": len(watches),
            "watches": watches,
            "server_time": time.time(),
            "nearest_seconds_to_next": nearest,
        }

    # ── 调度线程 ────────────────────────────────────────────────────────
    def start(self) -> None:
        self._ensure_thread()

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._running and self._thread and self._thread.is_alive():
                return
            self._running = True
            self._thread = threading.Thread(target=self._loop, name="realtime", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _loop(self) -> None:
        while self._running:
            try:
                self._tick()
            except Exception:
                pass
            time.sleep(1.5)

    def _tick(self) -> None:
        now = time.monotonic()
        with self._lock:
            due = [t for t in self._tasks.values() if now >= t.next_due]
        for task in due:
            with self._inflight_lock:
                if task.id in self._inflight:
                    continue
                self._inflight.add(task.id)
            # 预置下次到期，避免重复提交
            task.next_due = now + task.cadence_s
            self._executor.submit(self._evaluate_task, task)

    def _get_bars(self, source: str, symbol: str, timeframe: str):
        """带短 TTL 缓存的 K 线抓取（同一 源/品种/周期 的多因子复用）。"""
        key = (source, symbol, timeframe)
        ttl = max(10.0, _cadence_for(timeframe) * 0.8)
        now = time.monotonic()
        cached = self._bar_cache.get(key)
        if cached and (now - cached[0]) < ttl:
            return cached[1]
        src = get_source(source)
        bars = src.fetch_bars(symbol, timeframe, _N_BARS, drop_forming=True)
        bars = _ensure_closed_bars(bars, timeframe)
        self._bar_cache[key] = (now, bars)
        return bars

    def _evaluate_task(self, task: WatchTask) -> None:
        try:
            bars = self._get_bars(task.source, task.symbol, task.timeframe)
            if not bars:
                self._set_error(task, "未获取到 K 线")
                return
            last_ts = bars[-1].ts
            # 是否换到了新的一根 bar：信号本身对同一批 bar 是确定性的，只有换 bar
            # 才会产出新的点位。history 据此去重，否则轮询节奏会把同一个值灌满
            # 整条序列，走势图退化成一条直线。
            is_new_bar = last_ts != task.last_bar_ts
            raw = bars_to_raw_dict(bars)
            result = evaluate_signal(task.formula, raw, calibration=task.calibration)

            task.state = result.get("state", "error")
            task.message = result.get("message", "")
            task.bars_used = result.get("bars_used", len(bars))
            task.last_bar_ts = last_ts
            task.bars_per_day = _bars_per_day(bars, task.source)
            task.updated_at = time.time()
            if task.state == "ok":
                new_dir = result["direction"]
                prev_dir = task.direction
                task.direction = new_dir
                task.prob_up = result.get("prob_up")
                task.prob_samples = result.get("prob_samples")
                task.prob_reliable = bool(result.get("prob_reliable"))
                task.move_rate = result.get("move_rate")
                task.conditional = bool(result.get("conditional"))
                task.p_up = result.get("p_up")
                task.p_down = result.get("p_down")
                task.p_flat = result.get("p_flat")
                task.mean_ret = result.get("mean_ret")
                task.base_rate = result.get("base_rate")
                task.in_call_zone = result.get("in_call_zone", True)
                task.call_gap = result.get("call_gap")
                task.call_gap_side = result.get("call_gap_side")
                task.edge_lo = result.get("edge_lo")
                task.edge_hi = result.get("edge_hi")
                task.bin_index = result.get("bin_index")
                task.n_bins = result.get("n_bins")
                task.coverage = result.get("coverage")
                task.horizon = result.get("horizon")
                task.strength = result["strength"]
                task.position = result["position"]
                task.factor_value = result["factor_value"]
                # 有概率就画概率曲线，没有才退回强度，避免两种量纲混在同一条线上
                if is_new_bar or not task.history:
                    task.history.append(
                        round(task.prob_up, 4) if task.prob_up is not None
                        else round(result["strength"], 4)
                    )
                # 已有上次方向且发生转折时推飞书（首次算出方向不打扰）
                if prev_dir and new_dir and prev_dir != new_dir:
                    try:
                        from web.feishu_notify import notify_direction_flip

                        notify_direction_flip(
                            symbol=task.symbol,
                            timeframe=task.timeframe,
                            strategy_name=task.strategy_name,
                            prev_direction=prev_dir,
                            new_direction=new_dir,
                            strength=task.strength,
                            factor_value=task.factor_value,
                            prob_up=task.prob_up,
                            prob_samples=task.prob_samples,
                            horizon=task.horizon,
                            move_rate=task.move_rate,
                            conditional=task.conditional,
                            in_call_zone=task.in_call_zone,
                            coverage=task.coverage,
                        )
                    except Exception:
                        pass
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if task.source == "tradingview":
                try:
                    from web.data_sources.tradingview_connectivity import (
                        TV_CONNECTIVITY_BLOCKED,
                        check_tradingview_connectivity,
                    )

                    now_m = time.monotonic()
                    if now_m < self._tv_blocked_until:
                        msg = TV_CONNECTIVITY_BLOCKED
                    else:
                        ok, _detail = check_tradingview_connectivity(
                            timeout_s=12.0, max_attempts=1, retry_delay_s=0.0
                        )
                        if not ok:
                            self._tv_blocked_until = now_m + 120.0
                            msg = TV_CONNECTIVITY_BLOCKED
                        else:
                            self._tv_blocked_until = 0.0
                except Exception:
                    pass
            self._set_error(task, msg)
        finally:
            with self._inflight_lock:
                self._inflight.discard(task.id)

    def _set_error(self, task: WatchTask, message: str) -> None:
        task.state = "error"
        task.message = message
        task.updated_at = time.time()


realtime_manager = RealtimeManager()
