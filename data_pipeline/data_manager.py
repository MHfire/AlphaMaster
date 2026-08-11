"""
data_pipeline/data_manager.py — 多品种数据管理模块

负责从 MT5DataFetcher 加载多品种 OHLCV 数据，执行时间轴对齐，
构建 raw_dict、target_ret 张量，并委托 MT5FeatureEngineer 生成特征张量。
数据缓存在内存中，通过 reload() 刷新。
"""

from __future__ import annotations

import pandas as pd
import torch
from loguru import logger

from config import Config
from data_pipeline.fetcher import MT5DataFetcher


def target_horizon() -> int:
    """读取预测跨度（bar 数）。唯一真源是 ModelConfig.TARGET_HORIZON。

    延迟导入 + 兜底，避免 data_pipeline 在缺少 torch 扩展或独立测试场景下
    因 model_core 导入链失败而整个不可用。
    """
    try:
        from model_core.config import ModelConfig
        return max(1, int(ModelConfig.TARGET_HORIZON))
    except Exception:  # noqa: BLE001
        return 1


def deadzone_params() -> tuple[float, int]:
    """读取有效波动中性带参数 (ATR 倍数, ATR 窗口)。

    与 target_horizon() 同样延迟导入 + 兜底：model_core 不可用时返回倍数 0，
    即不启用中性带，data_pipeline 仍可独立工作。
    """
    try:
        from model_core.config import ModelConfig
        return (
            max(0.0, float(ModelConfig.FORECAST_DEADZONE_ATR)),
            max(2, int(ModelConfig.FORECAST_ATR_WINDOW)),
        )
    except Exception:  # noqa: BLE001
        return 0.0, 14


class MT5DataManager:
    """多品种数据管理器。

    用法：
        with MT5DataFetcher() as fetcher:
            mgr = MT5DataManager(fetcher)
            mgr.load()
            tensor = mgr.feat_tensor   # [N, 6, T]
            ret    = mgr.target_ret    # [N, T]

    Args:
        fetcher: 已连接的 MT5DataFetcher 实例（可通过上下文管理器或
                 手动调用 connect() 确保已连接）。
    """

    def __init__(self, fetcher: MT5DataFetcher) -> None:
        self._fetcher = fetcher

        # 缓存状态
        self._symbols: list[str] = []          # 有效品种列表（>= MIN_BARS）
        self._raw_dict: dict | None = None     # {field: Tensor[N, T]}
        self._target_ret: torch.Tensor | None = None  # [N, T]
        self._target_mask: torch.Tensor | None = None  # [N, T] bool，有效波动

    # ──────────────────────────────────────────────────────────────────────
    # 公开方法
    # ──────────────────────────────────────────────────────────────────────

    def load(self, symbols: list[str] | None = None) -> None:
        """加载指定品种（默认 Config.SYMBOLS）的 OHLCV 数据到内存。

        - 遍历 Config.SYMBOLS，调用 fetcher.fetch() 获取每个品种数据。
        - 排除 bars < Config.MIN_BARS 的品种并记录 WARNING。
        - 对剩余品种做时间轴对齐（时间戳并集 + forward-fill）。
        - 构建 raw_dict 和 target_ret 并缓存。

        Raises:
            ValueError: 所有品种均不满足 MIN_BARS 要求时抛出。
        """
        symbol_list = list(symbols) if symbols is not None else list(Config.SYMBOLS)
        logger.info(
            f"Loading data for {len(symbol_list)} symbols: {symbol_list}"
        )

        # ── 步骤 1：拉取原始数据 ────────────────────────────────────────
        raw_dfs: dict[str, pd.DataFrame] = {}
        for symbol in symbol_list:
            df = self._fetcher.fetch(symbol, Config.TIMEFRAME, Config.BARS_COUNT)
            if len(df) < Config.MIN_BARS:
                logger.warning(
                    f"Symbol '{symbol}' has only {len(df)} bars "
                    f"(< MIN_BARS={Config.MIN_BARS}). Excluding."
                )
                continue
            raw_dfs[symbol] = df

        if not raw_dfs:
            raise ValueError(
                "No valid symbols loaded: all symbols have fewer than "
                f"{Config.MIN_BARS} bars."
            )

        self._symbols = list(raw_dfs.keys())
        logger.info(
            f"Valid symbols ({len(self._symbols)}): {self._symbols}"
        )

        # ── 步骤 2：时间轴对齐 ────────────────────────────────────────
        aligned = self._align_timelines(raw_dfs)

        # ── 步骤 3：构建 raw_dict ─────────────────────────────────────
        self._raw_dict = self._build_raw_dict(aligned)

        # ── 步骤 4：计算 target_ret 与有效波动掩码 ─────────────────────
        horizon = target_horizon()
        self._target_ret = self._compute_target_ret(
            self._raw_dict["open"], horizon=horizon
        )
        self._target_mask = self._compute_move_mask(
            self._raw_dict, self._target_ret, horizon=horizon
        )

        keep = float(self._target_mask.float().mean().item())
        logger.info(
            f"Data loaded. raw_dict shape: N={len(self._symbols)}, "
            f"T={self._raw_dict['open'].shape[1]}, "
            f"有效波动样本 {keep * 100:.1f}%"
        )

    def reload(self) -> None:
        """刷新缓存：清空当前缓存并重新从 MT5 加载。"""
        logger.info("Reloading data from MT5...")
        self._symbols = []
        self._raw_dict = None
        self._target_ret = None
        self._target_mask = None
        self.load()

    # ──────────────────────────────────────────────────────────────────────
    # 属性
    # ──────────────────────────────────────────────────────────────────────

    @property
    def raw_dict(self) -> dict:
        """返回 OHLCV 原始张量字典。

        Returns:
            dict，键为 "open"、"high"、"low"、"close"、"volume"，
            每个值为形状 [N, T] 的 torch.Tensor（float32）。

        Raises:
            RuntimeError: 未调用 load() 时访问此属性。
        """
        self._ensure_loaded()
        return self._raw_dict  # type: ignore[return-value]

    @property
    def feat_tensor(self) -> torch.Tensor:
        """返回特征张量，形状 [N, F, T]（F=6）。

        委托 MT5FeatureEngineer.compute_features(raw_dict) 计算。
        使用懒导入避免循环依赖；若 model_core.features 尚未创建，
        返回全零占位张量。

        Raises:
            RuntimeError: 未调用 load() 时访问此属性。
        """
        self._ensure_loaded()
        raw = self._raw_dict  # type: ignore[assignment]

        try:
            from model_core.features import MT5FeatureEngineer  # lazy import
            # 因果安全：MT5FeatureEngineer._robust_norm 已改为滚动因果实现，
            # 全量序列传入不引入 look-ahead 泄露
            return MT5FeatureEngineer.compute_features(raw)
        except ImportError:
            # model_core/features.py 尚未在任务 5.1 中创建
            logger.warning(
                "model_core.features not found (task 5.1 not yet implemented). "
                "Returning zero placeholder feat_tensor."
            )
            n = len(self._symbols)
            t = raw["open"].shape[1]
            f = Config.INPUT_DIM
            return torch.zeros(n, f, t, dtype=torch.float32)

    @property
    def target_ret(self) -> torch.Tensor:
        """返回目标收益率张量，形状 [N, T]。

        target_ret[n, t] = log(open[n, t+2] / open[n, t+1])
        最后两个时间步设为 0（边界）。

        Raises:
            RuntimeError: 未调用 load() 时访问此属性。
        """
        self._ensure_loaded()
        return self._target_ret  # type: ignore[return-value]

    @property
    def target_mask(self) -> torch.Tensor:
        """有效波动掩码，形状 [N, T]（bool）。

        True 表示该样本未来 H 根确实走出了超过 k×ATR%×sqrt(H) 的振幅，方向才
        有意义；False 的样本既不算涨也不算跌，在 forecast 评分与概率校准中被排除。
        中性带关闭（FORECAST_DEADZONE_ATR <= 0）时恒为 True。

        Raises:
            RuntimeError: 未调用 load() 时访问此属性。
        """
        self._ensure_loaded()
        return self._target_mask  # type: ignore[return-value]

    @property
    def bar_time(self) -> torch.Tensor:
        """返回最新已收盘 K 线的时间戳张量，形状 [N]（Unix 秒，int64）。

        用于实盘 runner 检测新 K 线收盘：
            if (bar_time != last_bar_time).any(): 触发调仓

        当 raw_dict 中没有 "time" 字段时（老版本 data_manager）返回全零张量。
        """
        self._ensure_loaded()
        raw = self._raw_dict
        if "time" in raw:
            # raw_dict["time"] 形状 [N, T]，取最后一列
            return raw["time"][:, -1].long()
        n = len(self._symbols)
        return torch.zeros(n, dtype=torch.int64)

    @property
    def symbols(self) -> list[str]:
        """返回有效品种列表（bars >= MIN_BARS 的品种）。"""
        return list(self._symbols)

    # ──────────────────────────────────────────────────────────────────────
    # 内部辅助方法
    # ──────────────────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """确保数据已加载，否则抛出 RuntimeError。"""
        if self._raw_dict is None:
            raise RuntimeError(
                "Data not loaded. Call MT5DataManager.load() first."
            )

    def _align_timelines(
        self, raw_dfs: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """将多品种 DataFrame 对齐到统一时间轴（时间戳交集）。

        使用交集而非并集：只保留所有品种都有真实报价的时间戳，
        彻底消除因休市 forward-fill 导致的"重复K线"问题。

        Args:
            raw_dfs: 品种名 → DataFrame（含 time 列，以及 OHLCV 列）的字典。

        Returns:
            品种名 → 对齐后 DataFrame（以 time 为索引，含 open/high/low/close/volume 列）。
            所有品种行数完全相同，无任何 NaN（交集保证每个时间戳各品种均有真实数据）。
        """
        fields = ["open", "high", "low", "close", "volume"]

        # 为每个品种建立以 time 为索引的 DataFrame
        indexed: dict[str, pd.DataFrame] = {}
        for symbol, df in raw_dfs.items():
            volume_col = "tick_volume" if "tick_volume" in df.columns else "volume"
            sub = df[["time", "open", "high", "low", "close", volume_col]].copy()
            sub = sub.rename(columns={volume_col: "volume"})
            sub = sub.set_index("time")
            # 去掉同一时间戳重复的行（取最后一条）
            sub = sub[~sub.index.duplicated(keep="last")]
            indexed[symbol] = sub

        # 构建时间戳交集索引：只保留所有品种都有报价的 bar
        inter_index: pd.Index = next(iter(indexed.values())).index
        for sub in indexed.values():
            inter_index = inter_index.intersection(sub.index)
        inter_index = inter_index.sort_values()

        if len(inter_index) < Config.MIN_BARS:
            # 交集太小时降级回并集+ffill，并记录警告
            logger.warning(
                f"Intersection timeline has only {len(inter_index)} bars "
                f"(< MIN_BARS={Config.MIN_BARS}). Falling back to union+ffill."
            )
            union_index: pd.Index = pd.Index([], dtype="int64")
            for sub in indexed.values():
                union_index = union_index.union(sub.index)
            union_index = union_index.sort_values()
            aligned: dict[str, pd.DataFrame] = {}
            for symbol, sub in indexed.items():
                reindexed = sub.reindex(union_index)
                # 仅使用 ffill（因果填充），禁止 bfill 以避免未来信息泄漏
                reindexed = reindexed.ffill()
                # 起始处的 NaN（无历史数据）填充为 0，避免下游 log/divide 出 -inf
                reindexed = reindexed.fillna(0.0)
                aligned[symbol] = reindexed[fields]
            return aligned

        logger.info(
            f"Intersection timeline: {len(inter_index)} bars "
            f"(from union of {sum(len(s) for s in indexed.values())} total)"
        )

        # 用交集索引直接切片，无需 ffill
        aligned = {}
        for symbol, sub in indexed.items():
            aligned[symbol] = sub.reindex(inter_index)[fields]

        return aligned

    def _build_raw_dict(
        self, aligned: dict[str, pd.DataFrame]
    ) -> dict[str, torch.Tensor]:
        """将对齐后的 DataFrames 转换为 {field: Tensor[N, T]} 格式。

        Args:
            aligned: 品种名 → 对齐 DataFrame 的字典。

        Returns:
            字典，键为 "open"、"high"、"low"、"close"、"volume"，
            值为 torch.float32 张量，形状 [N, T]。
        """
        fields = ["open", "high", "low", "close", "volume"]
        n = len(self._symbols)
        t = next(iter(aligned.values())).shape[0]

        raw_dict: dict[str, torch.Tensor] = {}
        for field in fields:
            rows = []
            for symbol in self._symbols:
                series = aligned[symbol][field].values
                rows.append(series)

            import numpy as np
            tensor = torch.tensor(np.array(rows), dtype=torch.float32)  # [N, T]
            raw_dict[field] = tensor

        # 加入时间戳字段，供 bar_time 属性和 K 线收盘检测使用
        import numpy as np
        time_rows = []
        for symbol in self._symbols:
            # aligned 的 index 是时间戳（Unix 秒，int64）
            time_rows.append(aligned[symbol].index.values.astype("int64"))
        raw_dict["time"] = torch.tensor(np.array(time_rows), dtype=torch.int64)  # [N, T]

        assert raw_dict["open"].shape == (n, t)
        return raw_dict

    @staticmethod
    def _compute_target_ret(
        open_tensor: torch.Tensor, horizon: int = 1
    ) -> torch.Tensor:
        """计算目标收益率张量。

        target_ret[n, t] = log(open[n, t+1+H] / open[n, t+1])，对 t ∈ [0, T-2-H]
        最后 H+1 个位置设为 0（边界）。

        起点固定为 open[t+1] 而非 open[t]：因子在第 t 根 bar 收盘时才算得出，
        最早只能在 t+1 根开盘时建仓，因此 t → t+1 这段收益不可获取。这个滞后
        与 backtest_viz/engine.py 的成交价对齐逻辑必须保持一致。

        horizon=1 时退化为 log(open[t+2] / open[t+1])，即历史默认行为。

        Args:
            open_tensor: 形状 [N, T] 的 open 价格张量（float32）。
            horizon:     预测跨度（bar 数），>= 1。

        Returns:
            形状 [N, T] 的 target_ret 张量（float32）。
        """
        n, t = open_tensor.shape
        target = torch.zeros(n, t, dtype=torch.float32)
        h = max(1, int(horizon))

        if t >= h + 2:
            # open[t+1+H] 对应索引 1+H..T-1，open[t+1] 对应索引 1..T-1-H
            numerator   = open_tensor[:, 1 + h:]   # [N, T-1-H]
            denominator = open_tensor[:, 1:t - h]  # [N, T-1-H]

            # 防止除以零（价格理应 > 0，但防御性处理）
            safe_denom = denominator.clone()
            safe_denom[safe_denom == 0] = 1.0

            log_ret = torch.log(numerator / safe_denom)  # [N, T-1-H]
            target[:, :t - 1 - h] = log_ret

        # 最后 H+1 个时间步已在初始化时设为 0（torch.zeros）

        return target

    @staticmethod
    def _compute_move_mask(
        raw_dict:   dict,
        target_ret: torch.Tensor,
        horizon:    int = 1,
        k:          float | None = None,
        window:     int | None = None,
    ) -> torch.Tensor:
        """标记哪些样本「真的走出了有效波动」，返回 [N, T] 的 bool 张量。

        mask[n, t] = |target_ret[n, t]| > k * ATR%[n, t] * sqrt(H)

        为什么需要它：「未来 H 根是涨是跌」在振幅接近零时根本没有答案。600028
        原始股价 4.70 元，一个最小价位就占 0.213%，M15 未来 5 根收益中位数只有
        1.7 个价位，16.1% 的样本收益恰好为 0。而 `r > 0` 把「没动」一律判成
        「跌」，实测把上涨占比压到 41.7%，概率校准表每档的 prob_up 随之整体偏低。
        套上中性带后上涨占比回到 50.4%，失衡完全消失。

        阈值随 ATR 走而非取固定 bp：同一个 bp 阈值对高价股形同虚设、对低价股又
        会把大半样本剔光。sqrt(H) 是随机游走下累计振幅相对单根 bar 的标度。

        ATR 只用**过去** window 根（_atr 内部为左侧补零的因果滚动），阈值本身不含
        未来信息；但掩码要拿未来收益去比，所以被它筛出的 prob_up 是条件概率
        ——「在确实会动的前提下涨的概率」，展示时必须与 move_rate 一起给出。

        Args:
            raw_dict:   含 "close"/"high"/"low" 的 [N, T] 张量字典。
            target_ret: 与之对齐的 [N, T] 目标收益。
            horizon:    预测跨度（bar 数），>= 1。
            k:          ATR 倍数，None 时取 ModelConfig.FORECAST_DEADZONE_ATR；
                        <= 0 表示关闭中性带，此时返回全 True（退回旧口径）。
            window:     ATR 窗口，None 时取 ModelConfig.FORECAST_ATR_WINDOW。

        Returns:
            形状 [N, T] 的 bool 张量。
        """
        import math

        cfg_k, cfg_w = deadzone_params()
        k = cfg_k if k is None else max(0.0, float(k))
        w = cfg_w if window is None else max(2, int(window))
        h = max(1, int(horizon))

        if k <= 0.0:
            return torch.ones_like(target_ret, dtype=torch.bool)

        from model_core.features import MT5FeatureEngineer

        close = raw_dict["close"].float()
        high  = raw_dict["high"].float()
        low   = raw_dict["low"].float()

        atr_pct = MT5FeatureEngineer._atr(close, high, low, w=w) / close.clamp(min=1e-9)
        thr = k * atr_pct * math.sqrt(h)

        mask = target_ret.abs() > thr

        # 前 w 根的 ATR 是左侧补零算出来的，被严重低估，阈值近乎为零会把噪声
        # 全放进来。这段窗口内 ATR 未定义，一律不计入。
        mask[:, :min(w, mask.shape[1])] = False

        # 末尾 H+1 根是 target_ret 的补零边界，不是真实答案；|0| > thr 为假，
        # 已被自然排除，此处不再重复处理。

        return mask
