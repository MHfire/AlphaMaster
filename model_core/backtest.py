"""
model_core/backtest.py — MT5 回测评估器（组合级多目标 Reward）

评分框架（5品种组合版）：
  final_score =
      0.35 * portfolio_sortino          # 组合整体风险调整收益
    + 0.20 * portfolio_calmar           # 组合整体回撤控制
    + 0.15 * ts_ic_stability            # 时序IC稳定性（比横截面IC更重要）
    + 0.10 * symbol_consistency         # 品种一致性（防止单品种拖累）
    + 0.10 * cost_stress                # 成本压力测试（2x成本下仍盈利）
    + 0.10 * turnover_quality           # 换手率质量（交易频率奖励）
    - complexity_penalty                # 公式长度惩罚
    - correlation_penalty               # 因子相关性惩罚（由 engine 施加）

symbol_consistency 规则：
  - N 个品种中至少 ceil(N*0.6) 个 Sortino > 0 → 正分
  - 任何品种 Sortino < -2.0 → 重惩罚
  - 全部品种 Sortino > 0 → 额外奖励
"""
import math
from collections.abc import Sequence

import torch
from torch import Tensor

from strategy_manager.signal import compute_target_positions_stateless
from .config import ModelConfig

_H1_PERIODS_PER_YEAR = 6240
_SORTINO_CLIP        = 20.0

_SECONDS_PER_YEAR = 365.25 * 86400.0

# ── forecast 模式常量 ──────────────────────────────────────────────────
# IC 0.10 是单因子的优秀水平，缩放后约等于 1.0，与其它评分项同量级。
_FORECAST_IC_SCALE = 10.0
# 20→10（2026-08-11）：命中率改成弃权口径后，超基线幅度从约 0.065 涨到约 0.16，
# 沿用 20 会得到 3.2 顶死 ±3 的 clamp，命中率再提高也不再有梯度。取 10 后
# 0.16 → 1.6，与 IC 0.18×10 = 1.8 同量级。
_FORECAST_HIT_SCALE = 10.0
# 统计量至少需要这么多根 bar 才有意义，否则相关系数噪声主导。
_FORECAST_MIN_CHUNK_BARS = 30
# 弃权后单侧（看涨/看跌）至少要这么多样本，否则精确率只是几次巧合。
_FORECAST_MIN_CALL_SAMPLES = 20


def _forecast_coverage() -> float:
    """表态覆盖率，调用时读 ModelConfig 以支持热更新。"""
    return float(getattr(ModelConfig, "FORECAST_COVERAGE", 1.0))


def estimate_periods_per_year(times) -> int:
    """从时间戳序列估计「每年 bar 数」（年化因子）。

    用 T / years_span，years_span = (t_last - t_first) / SECONDS_PER_YEAR。
    该方法自动适应不同市场（A 股 / 外汇 / 加密）与周期——因为数据里只包含
    交易时段的 bar，跨日历年的 bar 密度天然反映了该市场的交易频率，
    无需按周期/市场写死。

    替代了原先全局写死 _H1_PERIODS_PER_YEAR=6240（仅外汇 H1 正确）的做法：
    A 股日线（~244 bar/年）、A 股 15min（~3904 bar/年）、加密日线（365 bar/年）
    都会被正确年化，不再被按 H1 放大/缩小。

    P2-5 修复：
    1. 多品种时按各品种独立估计后取中位数，避免只用第一行（虽然 _align_timelines
       已对齐时间戳，但 GroupDataManager 路径或自定义数据可能未对齐）。
    2. 缺时间戳或估计失败时显式告警而非静默回退到 6240（防止 D1/15min 数据被
       按 H1 年化导致 Sharpe 被放大 26× / 0.4×）。

    Args:
        times: [N, T] 或 [T] 的 Unix 秒时间戳（torch.Tensor 或 np.ndarray）。

    Returns:
        int，每年 bar 数；数据不足时回退到 _H1_PERIODS_PER_YEAR。
    """
    import numpy as _np
    try:
        from tqdm import tqdm as _tqdm
    except ImportError:
        _tqdm = None

    def _warn(msg: str) -> None:
        try:
            if _tqdm is not None:
                _tqdm.write(msg)
            else:
                print(msg)
        except Exception:
            pass

    if hasattr(times, "detach"):
        arr = times.detach().cpu().numpy()
    else:
        arr = _np.asarray(times)
    arr = arr.astype(_np.float64)

    def _estimate_one(row: _np.ndarray, t_count: int) -> int | None:
        if t_count < 2:
            return None
        span = float(row[-1] - row[0])
        if span <= 0:
            return None
        years = span / _SECONDS_PER_YEAR
        if years <= 0:
            return None
        ppy = t_count / years
        return int(max(10, min(600000, round(ppy))))

    if arr.ndim == 2:
        # P2-5: 多品种时按各品种独立估计后取中位数
        estimates = []
        for r in range(arr.shape[0]):
            est = _estimate_one(arr[r], arr.shape[1])
            if est is not None:
                estimates.append(est)
        if not estimates:
            _warn(
                "[警告] estimate_periods_per_year: 所有品种时间戳均无效，"
                "回退到默认 H1=6240。请检查 raw_dict['time'] 是否正确。"
            )
            return _H1_PERIODS_PER_YEAR
        # 取中位数，避免单一品种异常值影响
        estimates.sort()
        return estimates[len(estimates) // 2]
    elif arr.ndim == 1:
        est = _estimate_one(arr, arr.shape[0])
        if est is None:
            _warn(
                "[警告] estimate_periods_per_year: 时间戳无效或不足，"
                "回退到默认 H1=6240。请检查 raw_dict['time'] 是否正确。"
            )
            return _H1_PERIODS_PER_YEAR
        return est
    else:
        _warn(
            f"[警告] estimate_periods_per_year: 时间戳维度异常 ndim={arr.ndim}，"
            "回退到默认 H1=6240。"
        )
        return _H1_PERIODS_PER_YEAR


class MT5Backtest:
    """MT5 组合级回测评估器。"""

    def __init__(
        self,
        cost_rate:        float | None = None,
        periods_per_year: int   = _H1_PERIODS_PER_YEAR,
    ):
        # P1-7 修复：cost_rate 单一来源为 Config.COST_RATE，避免训练/回测/实盘
        # 三处分别硬编码导致不一致（原默认 0.0001 与生产 0.0003 偏差 3x，
        # 造成 gate 误判高 Sharpe 因子）。None 时读 Config.COST_RATE。
        if cost_rate is None:
            try:
                from config import Config
                cost_rate = float(Config.COST_RATE)
            except Exception:
                cost_rate = 0.0003  # 兜底：与生产 run_backtest.py 一致
        self.cost_rate        = cost_rate
        self.periods_per_year = periods_per_year

    # ──────────────────────────────────────────────────────────────────────
    # 基础统计
    # ──────────────────────────────────────────────────────────────────────

    def _sortino(self, pnl: Tensor, eps: float = 1e-8) -> Tensor:
        flat     = pnl.reshape(-1)
        mean_pnl = flat.mean()
        downside = flat[flat < 0]
        raw_std  = downside.std(unbiased=False) if downside.numel() > 0 \
                   else torch.tensor(0.0, dtype=flat.dtype, device=flat.device)
        # P0b 修复：下行标准差地板改为全序列 std 的 20%，防止稀疏 PnL 靠极小分母刷高分。
        # 原来 floor=|mean_pnl| 对稀疏序列趋近于零，导致 Sortino 爆炸。
        full_std       = flat.std(unbiased=False).clamp(min=eps)
        floor          = torch.clamp(full_std * 0.2, min=eps)
        downside_std   = torch.clamp(raw_std, min=floor)
        sortino        = mean_pnl / downside_std * math.sqrt(self.periods_per_year)
        return torch.clamp(sortino, -_SORTINO_CLIP, _SORTINO_CLIP)

    def _calmar(self, pnl: Tensor, eps: float = 1e-8) -> Tensor:
        """Calmar = annualized_return / max_drawdown（截断到 [-10, 10]）。"""
        flat      = pnl.reshape(-1)
        ann_ret   = flat.mean() * self.periods_per_year
        cum       = torch.cumsum(flat, dim=0)
        peak      = torch.cummax(cum, dim=0).values
        drawdown  = (peak - cum).max()
        drawdown  = torch.clamp(drawdown, min=eps)
        calmar    = ann_ret / drawdown
        return torch.clamp(calmar, -10.0, 10.0)

    # ──────────────────────────────────────────────────────────────────────
    # 组合级评分组件
    # ──────────────────────────────────────────────────────────────────────

    def _ts_ic_stability(self, factors: Tensor, target_ret: Tensor) -> float:
        """时序 IC 稳定性：每个品种内部 factor[t] 与 ret[t+1] 的相关性均值。

        比横截面 IC 更适合 5 品种宇宙（横截面 N=5 统计意义弱）。

        Returns:
            float，约 [-1, 1]，正值代表因子有预测力。
        """
        N, T = factors.shape
        if T < 10:
            return 0.0

        ic_list = []
        for n in range(N):
            x = factors[n, :-1]
            y = target_ret[n, 1:]
            xm = x - x.mean()
            ym = y - y.mean()
            sx = (xm ** 2).mean().sqrt()
            sy = (ym ** 2).mean().sqrt()
            if sx < 1e-6 or sy < 1e-6:
                continue
            ic = (xm * ym).mean() / (sx * sy + 1e-8)
            ic_list.append(ic.item())

        if not ic_list:
            return 0.0

        ic_mean = sum(ic_list) / len(ic_list)
        ic_std  = (sum((v - ic_mean) ** 2 for v in ic_list) / len(ic_list)) ** 0.5
        # 稳定性 = IC均值 / IC标准差（IR，截断到 [-3, 3]）
        stability = ic_mean / (ic_std + 1e-6)
        return float(max(-3.0, min(3.0, stability)))

    def _symbol_consistency(
        self,
        per_symbol_sortino: list[float],
        per_symbol_trade_count: list[int] | None = None,
        eval_bars: int = 0,
    ) -> float:
        """品种一致性惩罚/奖励。

        规则（优先级从高到低）：
        1. 无交易品种超过 40%：重惩罚 -3.0
        2. P0a 新增：有交易的品种中，交易笔数 < eval_bars/100 (约每100bar少于1笔)
           视为"稀疏有效"，等同无效。防止3~6笔偶发交易刷高 Sortino。
        3. 任何品种 Sortino < -2.0：重惩罚 -2.0
        4. 有效品种中正收益比例决定奖惩
        """
        N = len(per_symbol_sortino)
        if N == 0:
            return 0.0

        # 最小有效交易数：每 100 bar 至少 1 笔，下限 5 笔
        min_trades = max(5, eval_bars // 100) if eval_bars > 0 else 5

        # 重新判定"活跃"品种（必须交易数 >= min_trades）
        if per_symbol_trade_count is not None:
            n_inactive = sum(1 for c in per_symbol_trade_count if c < min_trades)
            inactive_ratio = n_inactive / N
            if inactive_ratio > 0.4:
                return -3.0
        else:
            n_inactive = 0
            inactive_ratio = 0.0

        if any(s < -2.0 for s in per_symbol_sortino):
            return -2.0

        if per_symbol_trade_count is not None:
            active_sortinos = [
                s for s, c in zip(per_symbol_sortino, per_symbol_trade_count)
                if c >= min_trades
            ]
        else:
            active_sortinos = per_symbol_sortino

        if not active_sortinos:
            return -3.0

        n_positive = sum(1 for s in active_sortinos if s > 0)
        ratio = n_positive / len(active_sortinos)

        if ratio < 0.6:
            score = (ratio - 0.6) / 0.6 * 1.0
        else:
            score = (ratio - 0.6) / 0.4 * 1.0

        if ratio == 1.0:
            score += 0.5

        return float(score)

    def _cost_stress(
        self,
        position:   Tensor,
        target_ret: Tensor,
        stress_mult: float = 2.0,
    ) -> float:
        """成本压力测试：2 倍成本下的 Sortino 是否还 > 0。

        Returns:
            float，压力测试 Sortino（截断到 [-5, 5]）。
        """
        prev_pos = torch.roll(position, 1, dims=1)
        prev_pos[:, 0] = 0.0
        turnover = torch.abs(position - prev_pos)
        stressed_pnl = position * target_ret - turnover * self.cost_rate * stress_mult
        sortino = self._sortino(stressed_pnl)
        return float(torch.clamp(sortino, -5.0, 5.0))

    def _turnover_quality(self, position: Tensor) -> float:
        """交易频率质量奖励（每天约 1 笔为最优）。

        目标：每 12 bar 一笔（H1 每天约一笔）。
        """
        N, T = position.shape
        pos_2d = position.tolist()
        all_runs, total_trades = [], 0

        for n in range(N):
            runs, cur_len, cur_dir = [], 0, 0
            for p in pos_2d[n]:
                pi = int(p)
                if pi != 0:
                    if pi == cur_dir:
                        cur_len += 1
                    else:
                        if cur_len > 0: runs.append(cur_len)
                        cur_dir, cur_len = pi, 1
                else:
                    if cur_len > 0: runs.append(cur_len)
                    cur_dir, cur_len = 0, 0
            if cur_len > 0: runs.append(cur_len)
            all_runs.extend(runs)
            total_trades += len(runs)

        total_bars    = N * T
        target_trades = total_bars / 12.0
        actual_ratio  = total_trades / max(target_trades, 1.0)

        if actual_ratio <= 0:
            freq_score = -2.0
        elif actual_ratio < 0.05:
            freq_score = -2.0 + actual_ratio / 0.05
        elif actual_ratio < 0.5:
            freq_score = -1.0 + (actual_ratio - 0.05) / 0.45
        elif actual_ratio <= 2.0:
            log_r = math.log(actual_ratio) / math.log(2.0)
            freq_score = 1.0 * math.exp(-0.5 * log_r ** 2)
        elif actual_ratio <= 8.0:
            freq_score = 0.5 - (actual_ratio - 2.0) / 6.0 * 1.5
        else:
            freq_score = -2.0

        hold_bonus = 0.0
        if all_runs:
            avg_hold = sum(all_runs) / len(all_runs)
            hold_bonus = min(0.3, math.log(max(avg_hold, 1.0)) / math.log(30.0) * 0.3)

        return float(freq_score + hold_bonus)

    def _beta_neutral_penalty(self, position: Tensor) -> float:
        """Beta 中性惩罚：多空比例严重失衡时扣分。

        因子输出 >85% 同方向时，说明不是 alpha 因子而是 beta 因子
        （如 index 组的 TS_RANK 连续使用导致恒正输出）。

        Returns:
            float，惩罚值（负数或零）
        """
        flat = position.reshape(-1)
        long_ratio = (flat > 0.05).float().mean().item()
        short_ratio = (flat < -0.05).float().mean().item()
        max_ratio = max(long_ratio, short_ratio)
        if max_ratio > 0.85:
            # 超过 85% 同方向，重罚
            excess = (max_ratio - 0.85) / 0.15  # 0~1
            return -2.0 * excess  # 最多 -2.0
        elif max_ratio > 0.70:
            # 70-85% 轻度失衡，轻罚
            excess = (max_ratio - 0.70) / 0.15  # 0~1
            return -0.5 * excess  # 最多 -0.5
        return 0.0

    def _half_consistency_bonus(self, pnl: Tensor) -> float:
        """前后一致性奖励：前半段和后半段 Sortino 同号时加分。

        防止因子只在某一段市场环境（如牛市）有效。

        Returns:
            float，奖励/惩罚值
        """
        T = pnl.shape[1]
        if T < 20:
            return 0.0
        half = T // 2
        s1 = self._sortino(pnl[:, :half]).item()
        s2 = self._sortino(pnl[:, half:]).item()
        if s1 > 0 and s2 > 0:
            return 0.5  # 前后都赚钱，奖励
        elif s1 * s2 < 0:
            return -1.0  # 前后相反，重罚（如 index 组的 beta 因子）
        return 0.0  # 一正一零或两零，不奖不罚

    def _exposure_penalty(self, position: Tensor) -> float:
        """在场时间惩罚（仅下限，无上限）：收益优先模式。

        只惩罚极稀疏交易（<10%在场），不惩罚高在场时间。
        高在场时间（满仓趋势跟踪）是外汇市场最赚钱的形态之一，不应受罚。
        """
        flat = position.reshape(-1).abs()
        exposure = flat.mean().item()   # 连续仓位：均值即平均持仓量
        if exposure < 0.10:
            # 极稀疏：平均持仓 < 10% → 线性惩罚 [-2, 0)
            return float((exposure / 0.10 - 1.0) * 2.0)
        return 0.0

    def _turnover_penalty(self, turnover: Tensor) -> Tensor:
        """梯度式换手率惩罚。"""
        mean_to = turnover.mean()
        penalty = torch.clamp(
            (mean_to - 0.2) * 3.0,
            min=0.0,
            max=3.0,
        )
        return -penalty

    # ──────────────────────────────────────────────────────────────────────
    # Walk-Forward 辅助接口
    # ──────────────────────────────────────────────────────────────────────

    def evaluate_fold(
        self,
        factors:     Tensor,
        target_ret:  Tensor,
        train_start: int,
        train_end:   int,
        val_start:   int,
        val_end:     int,
        mask:        Tensor | None = None,
        coverage:    float | None = None,
    ) -> tuple[Tensor, Tensor]:
        """在指定训练/验证切片上计算组合多目标得分。

        train_score：用于 REINFORCE 梯度更新（in-sample 多目标）。
        val_score：用于选冠军，加入 OOS Sortino 门控：
          - OOS Sortino <= 0：乘以 0.1~0.5 惩罚，强制冠军必须在验证段盈利
          - OOS Sortino > 0：乘以最多 1.2 奖励

        forecast 模式下不存在仓位与盈亏，门控改用验证段 IC 方向；mask 为有效波动
        中性带、coverage 为表态覆盖率，两者仅该模式使用，交易模式下忽略。
        """
        if ModelConfig.REWARD_MODE == "forecast":
            return self._evaluate_fold_forecast(
                factors, target_ret,
                train_start, train_end, val_start, val_end, mask, coverage,
            )

        position = compute_target_positions_stateless(factors)  # neutral band

        prev_pos = torch.roll(position, 1, dims=1)
        prev_pos[:, 0] = 0.0
        turnover = torch.abs(position - prev_pos)
        pnl      = position * target_ret - turnover * self.cost_rate

        pnl_train = pnl[:, train_start:train_end]
        pnl_val   = pnl[:, val_start:val_end]

        # 训练段：多目标 + 换手率惩罚
        train_bars = train_end - train_start
        train_score = self._multi_objective(
            factors[:, train_start:train_end],
            target_ret[:, train_start:train_end],
            pnl_train,
            position[:, train_start:train_end],
            eval_bars=train_bars,
        ) + self._turnover_penalty(turnover[:, train_start:train_end])

        # 验证段：多目标 × OOS Sortino 门控
        val_bars = val_end - val_start
        base_val    = self._multi_objective(
            factors[:, val_start:val_end],
            target_ret[:, val_start:val_end],
            pnl_val,
            position[:, val_start:val_end],
            eval_bars=val_bars,
        )
        oos_sor = self._sortino(pnl_val).item()
        if oos_sor <= 0:
            # OOS亏损：重惩罚（Sortino=-1 → mult=0.1；Sortino=0 → mult=0.5）
            mult = max(0.1, 0.5 + oos_sor * 0.4)
        else:
            # OOS盈利：轻奖励（最多+20%）
            mult = min(1.2, 1.0 + oos_sor * 0.1)
        val_score = base_val * mult

        return train_score, val_score

    def _evaluate_fold_forecast(
        self,
        factors:     Tensor,
        target_ret:  Tensor,
        train_start: int,
        train_end:   int,
        val_start:   int,
        val_end:     int,
        mask:        Tensor | None = None,
        coverage:    float | None = None,
    ) -> tuple[Tensor, Tensor]:
        """forecast 模式的 fold 评估。

        没有换手率惩罚（不下单就没有换手），OOS 门控从 Sortino 换成验证段 IC：
        验证段 IC 与训练段反号或近似为零，说明预测力没有延续，重罚。
        """
        m_tr = None if mask is None else mask[:, train_start:train_end]
        m_va = None if mask is None else mask[:, val_start:val_end]

        train_score = self._forecast_objective(
            factors[:, train_start:train_end],
            target_ret[:, train_start:train_end],
            m_tr, coverage,
        )

        # 验证段的表态切点取自**训练段**，不在被打分的那一段上重新拟合分位数。
        # 旧写法让 _hit_rate 在验证段自己身上现算切点，于是折内开口率恒等于
        # FORECAST_COVERAGE，权重最大的这一项对分布漂移完全免疫——报告把开口率
        # 37.0%、43.6% 当红旗标出来，分数却看不见。实时端用的是校准表里固定的
        # edge_lo/edge_hi，训练段切点才是与它同构的处境。
        cov_eff = _forecast_coverage() if coverage is None else float(coverage)
        val_edges = [
            self._coverage_edges(factors[n, train_start:train_end], cov_eff)
            for n in range(factors.shape[0])
        ]
        base_val = self._forecast_objective(
            factors[:, val_start:val_end],
            target_ret[:, val_start:val_end],
            m_va, coverage, val_edges,
        )

        ic_train = self._forecast_ic(
            factors[:, train_start:train_end], target_ret[:, train_start:train_end],
            m_tr,
        )
        ic_val = self._forecast_ic(
            factors[:, val_start:val_end], target_ret[:, val_start:val_end], m_va,
        )

        # 噪声阈值必须按过滤后的样本数标定，否则中性带剔掉样本后阈值偏松。
        # 训练段与验证段样本数不同，两个地板要分别算：旧代码只算验证段的，
        # ic_train 的量级从头到尾没被检查过一次，只出现在符号乘积里。
        n_val = (
            (val_end - val_start) * factors.shape[0]
            if m_va is None else int(m_va.sum().item())
        )
        n_train = (
            (train_end - train_start) * factors.shape[0]
            if m_tr is None else int(m_tr.sum().item())
        )

        # 只惩罚方向翻转，且两段 IC 都必须先越过各自的噪声地板；IC 强度由
        # _forecast_objective 里的 0.30*ic_score 计价，不在这里重复。
        #
        # 旧实现有三处叠在一起的缺陷，必须一次改完：
        #   1. else 分支 min(1.2, 1+|ic_val|) 把验证段 IC 计价第二次，乘子有
        #      0.5~1.2 共 2.4 倍空间，远大于任何加法项。engine._maybe_ic_gate
        #      正因这个理由在 forecast 模式下被禁用，折内却仍在做。
        #   2. 反号判定不看 ic_train 量级。实测 16:04 第 3 折 ic_tr=-0.0398，
        #      按最宽松的算法地板 2/sqrt(721)=0.0745 都不成立，却据此把整折
        #      分数砍到十分之一。
        #   3. 地板不折算 horizon（见 _ic_noise_floor）。
        # 只改其中一处会更糟：单独去掉 ×0.5 分支会让 ×0.1 的触发从 1 折涨到
        # 3 折（另有 2 折反号原本被 ×0.5 先截住）；单独折算地板会让所有折都
        # 吃 ×0.5、乘子退化成常数。
        flipped = (
            abs(ic_train) >= self._ic_noise_floor(n_train)
            and abs(ic_val) >= self._ic_noise_floor(n_val)
            and ic_train * ic_val < 0
        )
        return train_score, base_val * (0.1 if flipped else 1.0)

    def _reversal_bonus(self, factors: Tensor) -> Tensor:
        """反转奖励：鼓励因子有低/负自相关（均值回归特征）。

        计算每个品种的 lag-1 自相关系数，越接近 0 或负值 = 越好。
        高度正自相关（>0.5）= 趋势跟踪，减分。

        单品种模式：直接返回标量。
        """
        N = factors.shape[0]
        scores = []
        for n in range(N):
            x = factors[n, :-1]     # t=0..T-2
            y = factors[n, 1:]      # t=1..T-1
            xm = x - x.mean(); ym = y - y.mean()
            sx = (xm**2).mean().sqrt(); sy = (ym**2).mean().sqrt()
            ac1 = (xm*ym).mean() / (sx*sy + 1e-8) if sx > 1e-6 and sy > 1e-6 else torch.tensor(0.0)
            # 奖励低自相关：bonus = 1 - |ac1|, 负自相关额外加分
            bonus = 1.0 - torch.abs(ac1)
            if ac1 < 0:
                bonus = bonus + 0.5  # 负自相关（真正反转）额外加分
            bonus = torch.clamp(bonus, -1.0, 2.0)
            scores.append(bonus)
        return torch.stack(scores).mean()

    def _symmetry_check(self, position: Tensor) -> Tensor:
        """多空对称性检查：奖励 50/50 多空分布。

        均值回归策略应该在多空之间大致平衡，
        过度偏向某一侧 = 趋势跟踪特征，应惩罚。
        """
        long_ratio  = (position > 0).float().mean()
        short_ratio = (position < 0).float().mean()
        # 理想值：long_ratio ≈ 0.5, short_ratio ≈ 0.5
        # 偏差：|long_ratio - 0.5| + |short_ratio - 0.5|
        deviation = torch.abs(long_ratio - 0.5) + torch.abs(short_ratio - 0.5)
        # 偏差 0 → 奖励 1.0; 偏差 1.0 → 奖励 -1.0
        bonus = 1.0 - 2.0 * deviation
        return torch.clamp(bonus, -1.0, 1.0)

    # ──────────────────────────────────────────────────────────────────────
    # 纯预测（forecast）模式评分组件
    #
    # 对齐约定：target_ret[t] = log(open[t+1+H] / open[t+1])，本身已含执行滞后，
    # 所以 factor[t] 应与 target_ret[t] **同下标**对齐，与 pnl = position*target_ret
    # 的口径一致。注意 engine._compute_ic / _ts_ic_stability 用的是
    # factor[t] vs target_ret[t+1]（错开一根），那是交易模式沿用的旧口径，
    # 在 IC 只做小权重门控时影响有限；预测模式下 IC 是主目标，必须用正确对齐，
    # 因此这里另起一套函数，不复用上面两个。
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _ic_noise_floor(
        n_samples: int, horizon: int | None = None
    ) -> float:
        """样本量对应的 IC 噪声水平（约 2 sigma）。

        无预测力的因子，其 IC 的标准差约为 1/sqrt(n)。用固定阈值（如 0.01）
        判断「有没有预测力」会在短区间上把纯噪声也当成有效：400 根 bar 上
        噪声 IC 的 1 sigma 就有 0.05。阈值必须随样本量收缩。

        n_samples 必须先按 horizon 折算成**有效样本数**：target_ret[t] 向前看
        H 根，相邻 H 个样本的答案高度重叠，n 根 bar 只提供约 n/H 个独立观测。
        不折算的话地板会系统性偏松——600028 H1 实测验证段掩码后 250 个样本，
        不折算是 2/sqrt(250)=0.126，折算后是 2/sqrt(25)=0.40，松了 3.2 倍。
        同仓库另外三处（forecast_eval._balanced_p_value、n_effective、
        scripts/check_forecast_quality.py）早就折算了，只有训练门控漏了。

        默认取 ModelConfig.TARGET_HORIZON 而不是 1：本函数只服务 forecast
        模式，两个真实调用点都跑在同一个 horizon 上，默认 1 保护不了任何现存
        行为，只会让将来新增的调用点悄悄拿到偏松的地板。
        """
        H = int(
            horizon if horizon is not None else ModelConfig.TARGET_HORIZON
        )
        n_eff = n_samples / max(1, H)
        if n_eff < 4:
            return 1.0
        return 2.0 / math.sqrt(n_eff)

    @staticmethod
    def _pearson(x: Tensor, y: Tensor) -> float:
        """皮尔逊相关系数，退化输入（样本太少/近似常数）返回 0。"""
        if x.numel() < 3:
            return 0.0
        xm = x - x.mean()
        ym = y - y.mean()
        sx = (xm ** 2).mean().sqrt()
        sy = (ym ** 2).mean().sqrt()
        if sx.item() < 1e-8 or sy.item() < 1e-8:
            return 0.0
        corr = (xm * ym).mean() / (sx * sy + 1e-12)
        if not math.isfinite(corr.item()):
            return 0.0
        return float(max(-1.0, min(1.0, corr.item())))

    @staticmethod
    def _apply_mask(
        factors: Tensor, target_ret: Tensor, mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """按有效波动掩码筛出一维的 (因子, 收益) 对。

        掩码为 None 时退化成简单展平，行为与未引入中性带时一致。
        """
        if mask is None:
            return factors.reshape(-1), target_ret.reshape(-1)
        m = mask.reshape(-1).bool()
        return factors.reshape(-1)[m], target_ret.reshape(-1)[m]

    @staticmethod
    def _forecast_ic(
        factors: Tensor, target_ret: Tensor, mask: Tensor | None = None
    ) -> float:
        """因子与未来 H 根收益的相关性（各品种取均值）。

        传入掩码时只统计走出有效波动的样本：振幅接近零的样本方向本就是掷硬币，
        留在相关性里只会稀释信号。
        """
        ics = []
        for n in range(factors.shape[0]):
            f, r = MT5Backtest._apply_mask(
                factors[n], target_ret[n], None if mask is None else mask[n]
            )
            ics.append(MT5Backtest._pearson(f, r))
        ics = [v for v in ics if v != 0.0]
        if not ics:
            return 0.0
        return sum(ics) / len(ics)

    @staticmethod
    def _forecast_ic_stability(
        factors: Tensor, target_ret: Tensor, n_chunks: int = 5,
        mask: Tensor | None = None,
    ) -> float:
        """时间维度上的 IC 稳定性（IR）：把区间切成若干段，段间 IC 均值/标准差。

        必须按**时间**切段而不是按品种切：单只股票训练时按品种切只有一个样本，
        标准差为 0，稳定性恒等于 ±3，退化成符号函数。段间切分才能识别
        「前半段有效、后半段失效」这类衰减。

        Returns:
            float，截断到 [-3, 3]。段数不足时返回 0。
        """
        T = factors.shape[1]
        chunks = min(n_chunks, max(0, T // _FORECAST_MIN_CHUNK_BARS))
        if chunks < 2:
            return 0.0

        size = T // chunks
        ics: list[float] = []
        for n in range(factors.shape[0]):
            for c in range(chunks):
                lo = c * size
                hi = T if c == chunks - 1 else (c + 1) * size
                f, r = MT5Backtest._apply_mask(
                    factors[n, lo:hi], target_ret[n, lo:hi],
                    None if mask is None else mask[n, lo:hi],
                )
                ic = MT5Backtest._pearson(f, r)
                if ic != 0.0:
                    ics.append(ic)

        if len(ics) < 2:
            return 0.0
        mean = sum(ics) / len(ics)
        std = (sum((v - mean) ** 2 for v in ics) / len(ics)) ** 0.5
        return float(max(-3.0, min(3.0, mean / (std + 1e-6))))

    @staticmethod
    def _coverage_edges(f: Tensor, coverage: float) -> tuple[float, float]:
        """按覆盖率求「看跌区上界 / 看涨区下界」两个切点。

        取分布两端各 coverage/2。coverage >= 1 或因子取值大量重复导致两个分位点
        重合时退回中位数，此时 lo == hi，弃权区为空——等价于对每根 bar 都表态。

        切点取自传入的**完整**因子序列：实时时因子值可能落在任何位置，边界必须
        覆盖完整取值域才能照搬到实时端（与 build_calibration_table 的分档边界
        同口径）。实时端的弃权判据是 lo < value < hi，恰好是下面两个掩码的补集。
        """
        if 0.0 < coverage < 1.0:
            q = torch.tensor(
                [coverage / 2.0, 1.0 - coverage / 2.0],
                dtype=f.dtype, device=f.device,
            )
            lo, hi = torch.quantile(f, q).tolist()
            if lo < hi:
                return float(lo), float(hi)
        med = float(f.median())
        return med, med

    @staticmethod
    def _coverage_cuts(f: Tensor, coverage: float) -> tuple[Tensor, Tensor]:
        """按覆盖率切出「看跌区 / 看涨区」两个布尔掩码，中间是弃权区。"""
        lo, hi = MT5Backtest._coverage_edges(f, coverage)
        if lo >= hi:
            return f <= lo, f > hi
        return f <= lo, f >= hi

    @staticmethod
    def _hit_rate(
        factors: Tensor, target_ret: Tensor, mask: Tensor | None = None,
        coverage: float | None = None,
        edges: Sequence[tuple[float, float]] | None = None,
    ) -> tuple[float, float, int]:
        """方向命中率（弃权口径）与基线。

        只在因子落进分布两端各 coverage/2 时才表态，中间一律弃权。命中率就是
        「表态的样本里说对了多少」，两个方向的精确率各取一半：

            acc_up = P(真涨 | 因子进入高位区)
            acc_dn = P(真跌 | 因子进入低位区)
            hit    = (acc_up + acc_dn) / 2

        为什么要弃权：把因子分十档看，信号只在两端——600028 日线实测最低两档
        上涨占比 0.369/0.400、最高两档 0.633/0.608，而中间六档在 0.51~0.58 之间
        且不单调。强制对每根 bar 表态，等于让中间那 60% 的噪声占掉命中率一半的
        分母，真实预测力被稀释（全覆盖 0.5655 vs 覆盖 20% 时 0.6548）。实时端
        本来也只在极端档才有意义，训练目标不弃权就是训练与上线口径不一致。

        基线仍严格是 0.5：无预测力时 acc_up = P(涨) = p、acc_dn = 1 - p，
        平均恒为 0.5，与样本涨跌比无关，所以调用方 (hit - 0.5) 的写法不用变。

        传入 mask 时只在走出有效波动的样本上判对错，但切点取自**未过滤**的
        因子分布：当下并不知道未来会不会走出有效波动，边界必须能照搬到实时端。

        单侧表态样本不足时，该侧按这一段的**无条件基准率**顶上（相当于假设它
        没有技能），可测的另一侧照常统计。不能填固定 0.5：上面那条「基线恒为
        0.5」的保证依赖两侧同时被测量（acc_up = p 与 acc_dn = 1 - p 相加正好
        抵消 p），填 0.5 就变成 0.5*((1-p) + 0.5)，只在 p = 0.5 时才等于 0.5。
        600028 H1 各折验证段的无条件上涨率实测 0.478 / 0.731 / 0.536 / 0.304，
        填固定 0.5 会让「只朝一个方向开口」的退化因子凭市场自身漂移白拿分
        （常数因子实测能拿到 hit = 0.5662）。填基准率则恒为 0.5000。

        Args:
            coverage: 表态覆盖率，None 表示读 ModelConfig.FORECAST_COVERAGE。
            edges: 各品种的 (看跌区上界, 看涨区下界)，长度须等于品种数。给出时
                忽略 coverage，改用外部切点——训练时用**训练段**的切点给验证段
                打分，才会为分布漂移付代价，也才与实时端固定 edge_lo/edge_hi
                的处境一致。每个品种的分布不同，所以必须逐品种给，不能共用
                一组切点。

        Returns:
            (平衡精确率, 基线 0.5, 实测表态样本数)。被基准率顶替的那一侧不计入
            样本数。整只品种都无法统计时返回 (0, 0, 0)。
        """
        cov = _forecast_coverage() if coverage is None else float(coverage)
        accs: list[float] = []
        total = 0
        for n in range(factors.shape[0]):
            f = factors[n]
            if f.numel() < _FORECAST_MIN_CHUNK_BARS:
                continue

            if edges is None:
                sel_dn, sel_up = MT5Backtest._coverage_cuts(f, cov)
            else:
                lo, hi = edges[n]
                # 与 _coverage_cuts 同一套边界语义：切点重合时上侧取严格大于，
                # 否则 f == lo 的样本会同时落进看涨与看跌两个掩码。
                sel_dn, sel_up = (
                    (f <= lo, f > hi) if lo >= hi else (f <= lo, f >= hi)
                )

            actual_up = target_ret[n] > 0
            if mask is not None:
                m = mask[n].bool()
                sel_dn, sel_up = sel_dn & m, sel_up & m
                moved_up = actual_up[m]
            else:
                moved_up = actual_up
            if moved_up.numel() == 0:
                continue
            p_up = float(moved_up.float().mean().item())

            n_dn = int(sel_dn.sum().item())
            n_up = int(sel_up.sum().item())
            dn_ok = n_dn >= _FORECAST_MIN_CALL_SAMPLES
            up_ok = n_up >= _FORECAST_MIN_CALL_SAMPLES
            # 单侧样本太少时那一侧的精确率只是几次巧合，用无条件基准率顶替
            acc_dn = (
                float((sel_dn & ~actual_up).sum().item()) / n_dn
                if dn_ok else 1.0 - p_up
            )
            acc_up = (
                float((sel_up & actual_up).sum().item()) / n_up
                if up_ok else p_up
            )
            accs.append(0.5 * (acc_dn + acc_up))
            total += (n_dn if dn_ok else 0) + (n_up if up_ok else 0)

        if not accs:
            return 0.0, 0.0, 0
        return sum(accs) / len(accs), 0.5, total

    # _forecast_consistency（前后半段 IC 同号加分）已于 2026-08-14 删除。
    # 唯一的调用点是 _forecast_objective 的 0.15 权重项，而 _ic_noise_floor 折算
    # horizon 之后它恒返回 0.0：折内半段约 121 个掩码后样本、H=10，地板是
    # 2/sqrt(12.1)=0.575，实测半段 IC 只有 0.2~0.4，`abs(ic1) < floor` 永远成立。
    # 这个结论在统计上是对的——390 根 bar 的尺度上本来就判不出前后半段方向是否
    # 一致——所以删掉，而不是把地板调松来让它「有分可给」。

    @staticmethod
    def _forecast_objective(
        factors: Tensor, target_ret: Tensor, mask: Tensor | None = None,
        coverage: float | None = None,
        edges: Sequence[tuple[float, float]] | None = None,
    ) -> Tensor:
        """纯预测评分：只看「未来 H 根更可能涨还是跌」预测得准不准。

        刻意不含年化收益、Sortino、Calmar、换手率、成本等交易产物——那些是
        「按信号下单后」的结果，预测任务里没有下单这一步，纳入只会让搜索
        偏向恰好在历史行情下赚钱的因子。

        mask 是有效波动中性带（见 MT5DataManager._compute_move_mask）：未来振幅
        不足 k×ATR 的样本方向没有意义，两项指标一律不统计它们，否则搜索会把
        大量掷硬币样本上的偶然正确当成预测力。

        2026-08-14 从四项砍到两项（0.30/0.15/0.40/0.15 → 0.30/0.40，权重和 0.70
        不归一化，让分数量级明显下移、避免与旧分数被误当成可比）：

        - ic_stab 删掉：300 次随机因子的零假设检验显示，折内 390 根窗口上
          mean/std 这个统计量的零分布 sd 就有 0.70，而五轮实测值 0.33~0.79 全部
          落在零分布主体内。加大段数也救不回来——`min(n_chunks, T//30)` 在
          T=390 时锁死 13 段，而 n=5 与 n=13 算出来的值会整体翻号
          （+0.61/+0.33/+0.63/+0.79/+0.78 → -0.49/-0.40/-0.44/-0.03/-0.09），
          同一因子同一窗口只改切段数就从 +0.79 变成 -0.03，说明它度量的是段长
          而不是因子性质。注意此前这里写的「ic_stability 从 -0.0985 走到
          2.4400」是**训练面板**那条全序列曲线，它从来不进分数，当年据此调权
          是一次误诊。
        - consist 删掉：_ic_noise_floor 折算 horizon 之后，折内半段（约 121 个
          掩码后样本、H=10）的地板是 2/sqrt(12.1)=0.575，而半段 IC 实测只有
          0.2~0.4，`abs(ic1) < floor` 恒成立、这一项恒返回 0.0。这在统计上是
          诚实的（390 根、H=10 的尺度上本就无法判定前后半段方向是否一致），
          所以不是放宽地板，而是承认它测不出东西。

        _forecast_ic_stability 函数本身保留（engine 的训练面板与 forecast_eval
        的报告仍在用，那里是全序列口径）；_forecast_consistency 已随之删除，
        因为这里是它唯一的调用点。

        注意 IC 仍在全部有效波动样本上算，不跟着弃权收窄：只在极端档算相关性
        样本量太小，IC 会变成纯噪声，反而失去它作为「全局单调性」证据的作用。

        剩下这两项都只是**无偏的粗筛**，不是精细排序器：300 次随机因子下
        0.30*ic_score 的零分布 sd 是 0.094、0.40*hit_score 是 0.108，而真实因子
        离零分布有 6~8 个 sigma（分辨「是不是垃圾」很强），可五轮之间的真实
        跨度只有 0.219 与 0.094（分辨「谁更好」不够，hit 项的跨度甚至小于自身
        噪声）。根因是弃权区每折只剩约 7 个有效观测：390 根 → 掩码后 249 根
        → 开口 30% 得 74 根 → 按 H=10 折算重叠。要改善得动 WF_N_FOLDS /
        FORECAST_COVERAGE / TARGET_HORIZON，不是评分函数能解决的。

        Args:
            edges: 逐品种的表态切点，透传给 _hit_rate。训练时给验证段打分要传
                **训练段**的切点，见 _evaluate_fold_forecast。
        """
        ic = MT5Backtest._forecast_ic(factors, target_ret, mask)
        hit, base, _ = MT5Backtest._hit_rate(
            factors, target_ret, mask, coverage, edges
        )

        ic_score = max(-3.0, min(3.0, ic * _FORECAST_IC_SCALE))
        hit_score = max(-3.0, min(3.0, (hit - base) * _FORECAST_HIT_SCALE))

        score = (
            0.30 * ic_score        # 因子与未来收益的相关性
            + 0.40 * hit_score     # 表态时的方向精确率超出 0.5 基线的部分
        )
        return torch.tensor(score, dtype=torch.float32, device=factors.device)

    def _multi_objective(
        self,
        factors:    Tensor,
        target_ret: Tensor,
        pnl:        Tensor,
        position:   Tensor,
        eval_bars:  int = 0,
        mask:       Tensor | None = None,
    ) -> Tensor:
        """收益优先的多目标评分（2026-07-04 重构）。

        核心改变：加入年化绝对收益项（权重 0.40），这是最主要的优化目标。
        Sortino/Calmar 权重大幅下调，仅作为风险调整辅助。
        clamp 上限放开（Sortino 40→20 保持，收益无上限）。

        N=1 单品种模式权重略有不同（无 symbol_consistency/cost_stress）。

        2026-07-08: 新增 forex 模式 — 偏向均值回归策略。
        2026-08-10: 新增 forecast 模式 — 纯预测，完全绕开下方所有交易类指标。
        """
        if ModelConfig.REWARD_MODE == "forecast":
            return self._forecast_objective(factors, target_ret, mask)

        N = pnl.shape[0]

        # ── 绝对收益（年化 log return）──────────────────────────────────
        # 连续仓位 pnl = position * target_ret - turnover * cost。
        # pnl.mean() 已是单 bar 平均收益，因此年化只乘每年 bar 数；不能再除以样本长度。
        ann_ret = pnl.mean() * self.periods_per_year   # 标量张量，无截断

        port_sortino = self._sortino(pnl)
        port_calmar  = self._calmar(pnl)
        ts_ic        = self._ts_ic_stability(factors, target_ret)
        tq           = self._turnover_quality(position)
        exp_pen      = self._exposure_penalty(position)

        if N == 1:
            beta_pen = self._beta_neutral_penalty(position)
            consist = self._half_consistency_bonus(pnl)

            if ModelConfig.REWARD_MODE == "forex":
                # Forex 均值回归模式：
                #   - 降年化收益权重 (0.80→0.25)：外汇趋势弱，避免奖励虚假趋势
                #   - 提 IC 权重 (0.03→0.25)：信号质量是核心
                #   - 新增反转奖励 (0.20)：奖励低/负因子自相关
                #   - 新增对称检查 (0.15)：奖励 50/50 多空平衡
                rev_bonus = self._reversal_bonus(factors)
                sym_bonus = self._symmetry_check(position)
                return (
                    0.25 * ann_ret           # 年化收益（降权，外汇趋势噪声大）
                    + 0.05 * port_sortino    # 风险调整辅助
                    + 0.05 * port_calmar     # 回撤控制
                    + 0.25 * ts_ic           # 信号质量（大幅提权）
                    + 0.20 * rev_bonus       # 反转奖励（核心：反趋势）
                    + 0.15 * sym_bonus       # 多空对称（均值回归特征）
                    + 0.05 * tq              # 交易频率质量
                    + exp_pen                # 稀疏惩罚
                    + beta_pen               # Beta 中性惩罚
                    + consist                # 前后一致性奖惩
                )

            if ModelConfig.REWARD_MODE == "ftmo":
                # FTMO 专属：年化收益 0.80，Calmar 0.10（控制 MDD 贴近 10% 上限）
                return (
                    0.80 * ann_ret           # 主目标：年化绝对收益（FTMO 加权）
                    + 0.05 * port_sortino    # 风险调整辅助（降权）
                    + 0.10 * port_calmar     # 回撤控制（保持，对齐 10% Max Loss）
                    + 0.03 * ts_ic           # IC 预测方向（降权）
                    + 0.02 * tq              # 交易频率质量（降权）
                    + exp_pen                # 稀疏惩罚
                    + beta_pen               # Beta 中性惩罚
                    + consist                # 前后一致性奖惩
                )
            return (
                0.60 * ann_ret           # 主目标：年化绝对收益
                + 0.15 * port_sortino    # 风险调整辅助
                + 0.10 * port_calmar     # 回撤控制辅助
                + 0.10 * ts_ic           # IC 预测方向
                + 0.05 * tq              # 交易频率质量
                + exp_pen                # 稀疏惩罚
                + beta_pen               # Beta 中性惩罚
                + consist                # 前后一致性奖惩
            )

        per_sym_sortino     = []
        per_sym_trade_count = []
        for n in range(N):
            per_sym_sortino.append(self._sortino(pnl[n]).item())
            # 连续仓位下，用 |position| 变化来估算交易次数
            pos_n = position[n].abs()
            # 视 tanh 输出均值作为持仓量，换手次数用前后差异估计
            diff = (pos_n[1:] - pos_n[:-1]).abs()
            trades = int((diff > 0.1).sum().item())
            per_sym_trade_count.append(trades)

        sym_cons = self._symbol_consistency(
            per_sym_sortino, per_sym_trade_count, eval_bars=eval_bars
        )
        cost_s   = self._cost_stress(position, target_ret)
        beta_pen = self._beta_neutral_penalty(position)
        consist  = self._half_consistency_bonus(pnl)

        if ModelConfig.REWARD_MODE == "ftmo":
            # FTMO 专属：年化收益 0.75（提权），Calmar 0.10（对齐 10% Max Loss）
            return (
                0.75 * ann_ret               # 主目标：年化绝对收益（FTMO 加权）
                + 0.05 * port_sortino        # 风险调整辅助（降权）
                + 0.10 * port_calmar         # 回撤控制（提权，控制 MDD）
                + 0.02 * ts_ic               # IC 预测方向（降权）
                + 0.03 * sym_cons            # 品种一致性（降权）
                + 0.02 * cost_s              # 成本压力测试（降权）
                + 0.03 * tq                  # 交易频率质量（降权）
                + exp_pen                    # 稀疏惩罚
                + beta_pen                   # Beta 中性惩罚
                + consist                    # 前后一致性奖惩
            )

        return (
            0.60 * ann_ret               # 主目标：年化绝对收益
            + 0.10 * port_sortino        # 风险调整辅助
            + 0.05 * port_calmar         # 回撤控制辅助
            + 0.10 * ts_ic               # IC 预测方向
            + 0.05 * sym_cons            # 品种一致性
            + 0.05 * cost_s              # 成本压力测试
            + 0.05 * tq                  # 交易频率质量
            + exp_pen                    # 稀疏惩罚
            + beta_pen                   # Beta 中性惩罚
            + consist                    # 前后一致性奖惩
        )

    # ──────────────────────────────────────────────────────────────────────
    # 公开接口（非 Walk-Forward 模式）
    # ──────────────────────────────────────────────────────────────────────

    def evaluate(
        self,
        factors:    Tensor,
        raw_dict:   dict,
        target_ret: Tensor,
        mask:       Tensor | None = None,
        coverage:   float | None = None,
    ) -> tuple[Tensor, float]:
        """评估一组 Alpha 因子（含 OOS 80/20 门控）。

        mask 为 forecast 模式的有效波动中性带、coverage 为表态覆盖率，
        两者交易模式下忽略。
        """
        if ModelConfig.REWARD_MODE == "forecast":
            T = factors.shape[1]
            split = int(math.floor(T * 0.8))
            # 只取 val_score：它已经含了 OOS 门控，与交易模式下 score 的语义一致。
            _, score = self._evaluate_fold_forecast(
                factors, target_ret, 0, split, split, T, mask, coverage
            )
            # 第二个返回值在交易模式下是 OOS 平均盈亏，预测模式换成验证段 IC，
            # 调用方只用于日志展示。
            return score, self._forecast_ic(
                factors[:, split:], target_ret[:, split:],
                None if mask is None else mask[:, split:],
            )

        position = compute_target_positions_stateless(factors)

        prev_pos = torch.roll(position, 1, dims=1)
        prev_pos[:, 0] = 0.0
        turnover = torch.abs(position - prev_pos)
        pnl      = position * target_ret - turnover * self.cost_rate

        T     = factors.shape[1]
        split = int(math.floor(T * 0.8))

        score = self._multi_objective(
            factors[:, :split], target_ret[:, :split],
            pnl[:, :split], position[:, :split],
            eval_bars=split,
        ) + self._turnover_penalty(turnover[:, :split])

        # OOS 门控（最后 20%）
        pnl_oos = pnl[:, split:]
        oos_sor = self._sortino(pnl_oos).item()
        if oos_sor <= 0:
            mult = max(0.1, 0.5 + oos_sor * 0.4)
            score = score * mult
        else:
            score = score * min(1.2, 1.0 + oos_sor * 0.1)

        mean_oos = pnl_oos.mean().item()
        return score, mean_oos
