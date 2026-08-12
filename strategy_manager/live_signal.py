"""实时信号计算：因子公式 + 实时 K 线 → 涨跌方向 + 上涨概率。

与训练走完全相同的计算链（compute_features → StackVM → 因子值），保证实时口径
与训练/体检一致。信号取最后一根已收盘 bar。

因子值本身没有单位，要变成「未来 H 根 bar 上涨的概率」必须查训练时用验证段样本
建好的校准表（strategy JSON 的 calibration 字段）：因子值落进哪一档，就报该档历史
上涨频率，并附上该档的样本数供判断可信度。没有校准表时退回 tanh 仓位口径——那只是
把因子压到 [-1, 1]，数值范围碰巧像概率但不含任何频率含义，所以此时 prob_up 为 None。

启用有效波动中性带后（校准表带 deadzone_atr 字段），prob_up 是**条件概率**：
「在未来 H 根确实走出超过 k×ATR 振幅的前提下，上涨的概率」。与之配套的 move_rate
是该档历史上真的走出有效波动的比例。两者必须一起看——prob_up 再高，若 move_rate
很低也只说明「真动的时候多半往上，但通常不动」，此时强制观望（见 FORECAST_MIN_MOVE_RATE）。
中性带引入前建的旧表没有这两个字段，按 move_rate=1 处理，行为与改动前一致。

表态覆盖率闸门（2026-08-11）：训练时只在因子越过分布两端切点时才表态，中间一律
弃权，命中率也只在表态样本上计分。实时端必须照做——因子落在校准表的
edge_lo ~ edge_hi 之间就不给方向，否则模型按「只在极端档说话」优化、上线却对每根
bar 都表态，报出来的概率不是训练时兑现过的那个。这也修掉了旧行为的一个坑：
strength = |prob_up-0.5|*2 只要超过 MIN_TRADE_EXPOSURE=0.05 就给方向，即 prob_up
偏离 0.5 仅 2.5 个百分点就开口，等于几乎从不观望（「上涨 47%」被显示成预期下跌
就是这么来的）。旧校准表没有 edge_lo 字段时跳过该闸门，行为与改动前一致。
"""
from __future__ import annotations

import math
from typing import Any

import torch

from model_core.features import MT5FeatureEngineer
from model_core.forecast_eval import MIN_BIN_SAMPLES, lookup_bin
from model_core.vm import StackVM

# 档内有效波动样本低于此数时，概率标记为不可靠（前端应弱化展示）
MIN_PROB_SAMPLES = MIN_BIN_SAMPLES

# 默认低波动闸门：档内有效波动比例低于此值时不给方向
_DEFAULT_MIN_MOVE_RATE = 0.35

# 默认无信号阈值（与 signal.MIN_TRADE_EXPOSURE 一致）；实际值在调用时从 Config 读取
_DEFAULT_MIN_EXPOSURE = 0.05
# 默认最小 bar 数；实盘用独立阈值（与训练侧 Config.MIN_BARS 解耦）
# 特征 warm-up（_NORM_WINDOW=200, EMA_26 的 2*w_full=360）+ 滚动归一化窗口 500
# 实盘阈值 800，训练侧 Config.MIN_BARS=3000 仅用于训练数据过滤
_DEFAULT_MIN_BARS = 800


def _min_trade_exposure() -> float:
    """调用时从 Config 读取，保证与 signal.py / 回测一致（避免热更新不同步）。"""
    try:
        from config import Config
        return float(getattr(Config, "MIN_TRADE_EXPOSURE", _DEFAULT_MIN_EXPOSURE))
    except Exception:  # noqa: BLE001
        return _DEFAULT_MIN_EXPOSURE


def _min_move_rate() -> float:
    """低波动闸门阈值，调用时从 ModelConfig 读取以支持热更新。"""
    try:
        from model_core.config import ModelConfig
        return float(getattr(
            ModelConfig, "FORECAST_MIN_MOVE_RATE", _DEFAULT_MIN_MOVE_RATE
        ))
    except Exception:  # noqa: BLE001
        return _DEFAULT_MIN_MOVE_RATE


def _call_zone(calibration: dict, value: float) -> tuple[float | None, bool]:
    """因子值是否进入「可以表态」的极端区间。

    edge_lo / edge_hi 是训练时的弃权切点（见 forecast_eval.build_calibration_table）。
    判据 edge_lo < value < edge_hi 即弃权区，恰好是训练侧
    MT5Backtest._coverage_cuts 里 (f <= lo) 与 (f >= hi) 两个掩码的补集。

    两个切点相等意味着不弃权（coverage >= 1 或因子取值大量重复）。旧校准表没有
    这两个字段，返回 (None, True) 让调用方跳过闸门，行为与改动前一致。
    """
    lo, hi = calibration.get("edge_lo"), calibration.get("edge_hi")
    if lo is None or hi is None:
        return None, True
    cov = calibration.get("coverage")
    return cov, not (float(lo) < value < float(hi))


def _call_gap(calibration: dict, value: float) -> tuple[float | None, str | None]:
    """因子还差多少才够极端到可以表态。

    同样是「先观望」，差 0.002 和差 0.5 是两回事：前者下一根就可能翻牌，后者
    这轮基本没戏。展示层需要这个距离才能把两种观望区分开。

    Returns:
        (距离, 方向)；方向 "up" 表示还需上涨才够 edge_hi，"down" 表示还需下跌
        才够 edge_lo。已在表态区时返回 (0.0, None)；旧校准表无切点时 (None, None)。
    """
    lo, hi = calibration.get("edge_lo"), calibration.get("edge_hi")
    if lo is None or hi is None:
        return None, None
    lo, hi = float(lo), float(hi)
    if not (lo < value < hi):
        return 0.0, None
    up, down = hi - value, value - lo
    return (up, "up") if up <= down else (down, "down")


def _min_bars() -> int:
    """实盘最小 bar 数，与训练侧 Config.MIN_BARS 解耦。

    训练侧需要 3000 根是为了 expanding z-score 归一化收敛 + 训练样本量；
    实盘只需特征 warm-up + 滚动归一化窗口即可：
      - 特征 _NORM_WINDOW=200, EMA_26 的 2*w_full=360 → warm-up ~360
      - vm._normalize_output 滚动窗口 500 → 归一化 warm-up 500
    取 max(800, ...) 保证数值路径稳定。
    """
    _REALTIME_MIN_BARS = 800
    try:
        from config import Config
        # 不再用 Config.MIN_BARS（训练侧 3000），实盘用独立阈值
        return max(_REALTIME_MIN_BARS, int(getattr(Config, "REALTIME_MIN_BARS", _REALTIME_MIN_BARS)))
    except Exception:  # noqa: BLE001
        return _REALTIME_MIN_BARS


# 向后兼容：暴露模块级常量（实际逻辑用 _min_bars() 调用）
MIN_BARS = _DEFAULT_MIN_BARS

_VM = StackVM()

DIR_LONG = "LONG"
DIR_SHORT = "SHORT"
DIR_FLAT = "FLAT"


def min_exposure() -> float:
    return _min_trade_exposure()


def evaluate_signal(
    formula: list[int],
    raw_dict: dict[str, Any],
    require_closed: bool = True,
    server_time: int | None = None,
    bar_seconds: int = 3600,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在实时 K 线上计算因子信号。

    Args:
        formula:       策略因子的 token 序列。
        raw_dict:      {open,high,low,close,volume,time} torch 张量 [1, T]，升序。
                       time 字段为 Unix 秒（int64）。
        require_closed: 是否校验最后一根 bar 已收盘（避免 tick 抖动导致信号翻转）。
        server_time:   当前服务器 Unix 秒。若提供且 require_closed=True，
                       会校验 raw_dict["time"][0,-1] < server_time - bar_seconds*0.5。
        bar_seconds:   一个 bar 的秒数（H1=3600），用于收盘校验。
        calibration:   策略 JSON 里的概率校准表；给了就按它输出 prob_up。

    Returns:
        dict：state / direction / prob_up / prob_samples / prob_reliable / horizon /
        strength / position / factor_value / in_call_zone / coverage / bars_used /
        message，另含供展示层直接读的派生量：

        - p_up / p_down / p_flat：把条件概率还原成无条件的三分结局。prob_up 是
          「真走得动时涨的概率」，单看它会高估可操作性；乘上 move_rate 才是
          「涨且走得动」，剩下的 1-move_rate 是「基本不动」。
        - mean_ret / base_rate：该档历史平均未来收益，以及全样本上涨基准率。
          prob_up 要和 base_rate 比才看得出真实优势——基准本就 52% 时，60% 的
          含义远不如基准 50% 时的 60%。
        - call_gap / call_gap_side / edge_lo / edge_hi：距表态门槛还有多远。
        - bin_index / n_bins：因子落在第几档，供展示层标出在分布中的位置。
    """
    close = raw_dict.get("close")
    if close is None or close.ndim != 2:
        return {"state": "error", "message": "行情数据格式无效"}

    n_bars = int(close.shape[1])
    min_bars_required = _min_bars()
    if n_bars < min_bars_required:
        return {
            "state": "insufficient",
            "bars_used": n_bars,
            "message": f"历史 bar 不足（{n_bars}/{min_bars_required}），无法稳定计算特征",
        }

    # 收盘校验：若启用 require_closed 且提供 server_time，检查最后一根 bar 是否已收盘
    # 避免传入未收盘的当前 bar 导致信号随 tick 抖动反复翻转
    if require_closed and server_time is not None:
        time_tensor = raw_dict.get("time")
        if time_tensor is not None:
            try:
                last_bar_time = int(time_tensor[0, -1].item())
                # 最后一根 bar 的开盘时间 + bar_seconds 即为收盘时间
                # 若当前时间距收盘不足半个 bar，认为尚未收盘，拒绝出信号
                if server_time - last_bar_time < bar_seconds - bar_seconds // 2:
                    return {
                        "state": "pending",
                        "bars_used": n_bars,
                        "message": (
                            f"最后一根 bar 未收盘（last_bar_time={last_bar_time}, "
                            f"server_time={server_time}），等待收盘后再计算信号"
                        ),
                    }
            except Exception:  # noqa: BLE001
                # 时间字段异常时降级为不校验
                pass

    try:
        feats = MT5FeatureEngineer.compute_features(raw_dict)  # [1, F, T]
    except Exception as exc:  # noqa: BLE001
        return {"state": "error", "bars_used": n_bars, "message": f"特征计算失败: {exc}"}

    try:
        factor = _VM.execute([int(t) for t in formula], feats)  # [1, T] or None
    except Exception as exc:  # noqa: BLE001
        return {"state": "error", "bars_used": n_bars, "message": f"公式执行失败: {exc}"}

    if factor is None or factor.ndim != 2 or factor.shape[1] == 0:
        return {"state": "error", "bars_used": n_bars, "message": "公式无有效输出"}

    factor_last = float(factor[0, -1])
    if not math.isfinite(factor_last):
        return {"state": "error", "bars_used": n_bars, "message": "因子值非有限"}

    position = math.tanh(factor_last)          # 连续仓位 [-1, 1]，保留给旧前端
    thr = _min_trade_exposure()

    cal = calibration or {}
    b = lookup_bin(cal, factor_last)
    prob_up = float(b["prob_up"]) if b else None
    prob_samples = int(b["n_move"]) if b else 0
    move_rate = float(b["move_rate"]) if b else None
    mean_ret = float(b["mean_ret"]) if b and b.get("mean_ret") is not None else None
    bin_index = int(b["index"]) if b and "index" in b else None
    move_thr = _min_move_rate()
    coverage, in_call_zone = _call_zone(cal, factor_last)
    call_gap, call_gap_side = _call_gap(cal, factor_last)
    note = ""

    # 三分结局：把条件概率摊回「涨 / 跌 / 基本不动」，三者之和为 1。
    # 旧校准表的 move_rate 被 lookup_bin 补成 1.0，此时 p_flat=0，与改动前等价。
    if prob_up is not None and move_rate is not None:
        p_up = prob_up * move_rate
        p_down = (1.0 - prob_up) * move_rate
        p_flat = 1.0 - move_rate
    else:
        p_up = p_down = p_flat = None

    if prob_up is not None:
        # 概率口径：方向由 prob_up 与 0.5 的偏离决定，强度是偏离 0.5 的幅度翻倍，
        # 这样 prob=0.5 → 0，prob=1.0 或 0.0 → 1，与旧的 strength 量纲一致。
        edge = prob_up - 0.5
        strength = min(1.0, abs(edge) * 2.0)
        if not in_call_zone:
            # 覆盖率闸门：因子没进入极端区间。训练时这段样本一律弃权、从不计分，
            # 历史上它们的涨跌也接近随机，此处给方向等于用没验证过的口径下判断。
            direction = DIR_FLAT
            note = (f"因子未进入极端区间（训练只在最极端的 {coverage:.0%} 样本上"
                    f"表态），这一段历史上涨跌接近随机，先观望")
        elif move_rate is not None and move_rate < move_thr:
            # 低波动闸门：这一档历史上多数时候原地不动，prob_up 是「真动时」的
            # 条件概率，此时给方向等于让人去赌一个大概率不会发生的行情。
            direction = DIR_FLAT
            note = (f"该档历史上仅 {move_rate:.0%} 的时候走出有效波动"
                    f"（低于 {move_thr:.0%}），预期振幅不足，先观望")
        elif strength < thr:
            direction = DIR_FLAT
        else:
            direction = DIR_LONG if edge > 0 else DIR_SHORT
    else:
        # 无校准表：只能给仓位口径，不谎称是概率
        strength = abs(position)
        if position >= thr:
            direction = DIR_LONG
        elif position <= -thr:
            direction = DIR_SHORT
        else:
            direction = DIR_FLAT

    return {
        "state": "ok",
        "direction": direction,
        "prob_up": round(prob_up, 4) if prob_up is not None else None,
        "prob_samples": prob_samples,
        # 档内有效波动样本太少时那个概率可能只是「3 次里中了 2 次」，不该当真
        "prob_reliable": prob_up is not None and prob_samples >= MIN_PROB_SAMPLES,
        # 该档历史上真的走出有效波动的比例；旧校准表按 1.0 处理
        "move_rate": round(move_rate, 4) if move_rate is not None else None,
        "move_threshold": move_thr,
        # 无条件三分结局，展示层直接画成一条堆叠比例条
        "p_up": round(p_up, 4) if p_up is not None else None,
        "p_down": round(p_down, 4) if p_down is not None else None,
        "p_flat": round(p_flat, 4) if p_flat is not None else None,
        # 该档历史平均未来收益（对数）与全样本上涨基准率
        "mean_ret": round(mean_ret, 6) if mean_ret is not None else None,
        "base_rate": (
            round(float(cal["base_rate"]), 4)
            if cal.get("base_rate") is not None else None
        ),
        # 距表态门槛的距离与所需方向；已在表态区时为 0
        "call_gap": round(call_gap, 6) if call_gap is not None else None,
        "call_gap_side": call_gap_side,
        "edge_lo": (
            round(float(cal["edge_lo"]), 6) if cal.get("edge_lo") is not None else None
        ),
        "edge_hi": (
            round(float(cal["edge_hi"]), 6) if cal.get("edge_hi") is not None else None
        ),
        # 因子落在第几档 / 共几档，供展示层在分布条上标位置
        "bin_index": bin_index,
        "n_bins": len(cal.get("bins") or []) or None,
        # 因子是否进入训练时会表态的极端区间；旧校准表无此概念，恒为 True
        "in_call_zone": in_call_zone,
        "coverage": coverage,
        # prob_up 是不是「有效波动条件下」的概率，决定前端怎么措辞
        "conditional": bool(cal.get("deadzone_atr")),
        "horizon": int(cal.get("horizon") or 0) or None,
        "strength": round(strength, 4),
        "position": round(position, 4),
        "factor_value": round(factor_last, 6),
        "threshold": thr,
        "bars_used": n_bars,
        "message": note,
    }
