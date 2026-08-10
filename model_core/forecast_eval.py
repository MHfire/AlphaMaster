"""
model_core/forecast_eval.py — 纯预测模式的「体检报告」

回答的问题不是「按这个因子下单能赚多少」，而是「这个因子对未来 H 根 bar 的
涨跌方向判断得准不准、准得稳不稳、能不能换算成可信的概率」。

五组统计，全部只在 walk-forward 的**验证段**上计算：

1. 命中率     —— 整体/看涨/看跌，附「永远猜多数方向」基线与显著性 p 值
2. IC 衰减    —— horizon = 1/3/5/10/20 的 IC，以及按月滚动的 IC 序列
3. 分层测试   —— 因子值分十档，每档未来平均收益 + 单调性（最关键的一项）
4. 概率校准   —— 每档历史上涨频率，即「因子值 → 上涨概率」的映射表
5. Regime 分组 —— 涨/震荡/跌三段分别看命中率与 IC

刻意不含 Sortino、资金曲线、成本、交易笔数——那些属于交易回测，见 backtest_viz。

分箱边界与命中率阈值一律取自**训练段**再应用到验证段，避免用验证段自己的
分位数去切验证段（那等于偷看答案，会把命中率系统性抬高）。
"""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch import Tensor

from data_pipeline.data_manager import MT5DataManager
from .backtest import MT5Backtest
from .config import ModelConfig
# _build_walk_forward_folds 在 _val_slices 里按需导入：实时信号只用本模块的校准表
# 查询，没必要为此把整个 AlphaGPT 模型加载进内存。

# 体检报告并排对比的预测跨度，用来看预测力随 horizon 的衰减快慢。
DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 10, 20)
DEFAULT_N_BINS = 10
# 每档至少要有这么多样本，其概率才值得参考，否则只是噪声。
MIN_BIN_SAMPLES = 30
# 按月 IC 的单月最小 bar 数：日线一个月约 20 根，门槛必须低于它。
MIN_MONTH_SAMPLES = 15


# ──────────────────────────────────────────────────────────────────────────
# 概率校准表：训练与实时共用
# ──────────────────────────────────────────────────────────────────────────

def build_calibration_table(
    factor_vals: Tensor,
    future_ret: Tensor,
    n_bins: int = DEFAULT_N_BINS,
) -> dict:
    """把因子值等频切成 n_bins 档，统计每档历史上涨频率。

    这是「因子值 → 上涨概率」的唯一合法换算方式。注意 tanh(factor) 是仓位比例，
    数值同样落在 0~1 但那是仓位不是概率，两者不能混用。

    Args:
        factor_vals: 一维因子值。
        future_ret:  与之同下标对齐的未来 H 根 bar 收益。
        n_bins:      档位数。

    Returns:
        {"n_bins", "edges", "bins": [{lo, hi, prob_up, n, mean_ret}], "n_samples",
         "base_rate"}；样本不足时 bins 为空。
    """
    x = factor_vals.flatten().float()
    y = future_ret.flatten().float()
    n = min(x.numel(), y.numel())
    x, y = x[:n], y[:n]

    finite = torch.isfinite(x) & torch.isfinite(y)
    x, y = x[finite], y[finite]
    if x.numel() < n_bins * 2:
        return {"n_bins": n_bins, "edges": [], "bins": [],
                "n_samples": int(x.numel()), "base_rate": 0.0}

    qs = torch.linspace(0, 1, n_bins + 1, dtype=x.dtype)[1:-1]
    edges = torch.quantile(x, qs)
    # 因子值大量重复时相邻分位点会相等，去重后档数减少，好过产出空档。
    edges = torch.unique(edges)

    idx = torch.bucketize(x, edges)
    bins = []
    for b in range(int(edges.numel()) + 1):
        mask = idx == b
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        yb = y[mask]
        xb = x[mask]
        bins.append({
            "lo": float(xb.min().item()),
            "hi": float(xb.max().item()),
            "prob_up": float((yb > 0).float().mean().item()),
            "n": cnt,
            "mean_ret": float(yb.mean().item()),
        })

    return {
        "n_bins": len(bins),
        "edges": [float(v) for v in edges.tolist()],
        "bins": bins,
        "n_samples": int(x.numel()),
        "base_rate": float((y > 0).float().mean().item()),
    }


def lookup_prob_up(calibration: dict, value: float) -> tuple[float | None, int]:
    """查校准表：因子值落在哪一档，该档历史上涨概率与样本数是多少。

    Returns:
        (上涨概率, 该档样本数)；表不可用时返回 (None, 0)。
        样本数由调用方判断是否足够（见 MIN_BIN_SAMPLES），太少的档位不该展示成
        「概率 70%」——那可能只是 3 个样本里中了 2 个。
    """
    if not calibration:
        return None, 0
    bins = calibration.get("bins") or []
    edges = calibration.get("edges") or []
    if not bins:
        return None, 0
    if len(bins) != len(edges) + 1:
        return None, 0
    if not math.isfinite(value):
        return None, 0

    pos = 0
    for e in edges:
        if value <= e:
            break
        pos += 1
    b = bins[min(pos, len(bins) - 1)]
    return float(b["prob_up"]), int(b["n"])


# ──────────────────────────────────────────────────────────────────────────
# 统计工具
# ──────────────────────────────────────────────────────────────────────────

def _balanced_p_value(bal_acc: float, n_up: int, n_down: int, horizon: int) -> float:
    """平衡准确率显著高于 0.5 的单边 p 值（正态近似）。

    零假设下涨、跌两侧的命中率各自服从 p=0.5 的二项分布，平衡准确率是两者的
    均值，故 Var = 0.25 * (0.25/n_up + 0.25/n_down)。

    n_up / n_down 都要先除以 horizon 折算成**有效样本数**：H 根跨度下相邻样本
    的预测区间重叠 H-1 根，答案高度自相关，直接用原始样本数会把 p 值算小
    几个数量级，看起来「极其显著」其实只是同一段行情被重复计数。
    """
    nu = n_up / max(1, horizon)
    nd = n_down / max(1, horizon)
    if nu < 5 or nd < 5:
        return 1.0
    se = 0.25 * math.sqrt(1.0 / nu + 1.0 / nd)
    if se < 1e-12:
        return 1.0
    z = (bal_acc - 0.5) / se
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _spearman(x: list[float], y: list[float]) -> float:
    """秩相关，用于分层单调性评分。"""
    n = len(x)
    if n < 3 or n != len(y):
        return 0.0

    def _rank(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = _rank(x), _rank(y)
    return MT5Backtest._pearson(
        torch.tensor(rx, dtype=torch.float32),
        torch.tensor(ry, dtype=torch.float32),
    )


def _val_slices(T: int, n_folds: int, gap: int) -> tuple[list[dict], list[tuple[int, int]]]:
    """walk-forward 折叠及其验证段区间。"""
    from .engine import _build_walk_forward_folds

    folds = _build_walk_forward_folds(T, n_folds, gap)
    return folds, [(f["val_start"], f["val_end"]) for f in folds]


# ──────────────────────────────────────────────────────────────────────────
# 五组统计
# ──────────────────────────────────────────────────────────────────────────

def _hit_stats(
    factor: Tensor, ret: Tensor, thresholds: list[float],
    slices: list[tuple[int, int]], horizon: int,
) -> dict:
    """命中率：整体 / 看涨 / 看跌，含基线与显著性。

    看涨/看跌由「因子值是否高于该折训练段的中位数」决定。用训练段阈值而不是
    验证段自己的中位数，否则相当于用答案的分布来定义问题。

    主指标是**平衡准确率**（涨样本命中率与跌样本命中率的均值），基线固定 0.5。
    整体命中率也一并给出，但它会被涨跌样本不平衡带偏：H=5 时约六成窗口是跌的，
    「永远猜跌」整体命中率就有 58%，拿它当基线会把有效因子误判成无效。
    """
    hit_all = tp = tn = 0
    n_all = n_call_up = n_call_down = 0
    n_up = n_down = 0

    for (lo, hi), thr in zip(slices, thresholds):
        f = factor[lo:hi]
        r = ret[lo:hi]
        if f.numel() == 0:
            continue
        pred_up = f > thr
        actual_up = r > 0

        hit_all += int((pred_up == actual_up).sum().item())
        n_all += int(f.numel())
        n_up += int(actual_up.sum().item())
        n_down += int((~actual_up).sum().item())
        n_call_up += int(pred_up.sum().item())
        n_call_down += int((~pred_up).sum().item())
        tp += int((pred_up & actual_up).sum().item())
        tn += int((~pred_up & ~actual_up).sum().item())

    if n_all == 0 or n_up == 0 or n_down == 0:
        return {"n_samples": n_all}

    tpr = tp / n_up
    tnr = tn / n_down
    balanced = 0.5 * (tpr + tnr)

    return {
        "n_samples": n_all,
        "n_effective": round(n_all / max(1, horizon), 1),
        "balanced": round(balanced, 4),
        "baseline": 0.5,
        "edge": round(balanced - 0.5, 4),
        "raw": round(hit_all / n_all, 4),
        "raw_baseline": round(max(n_up, n_down) / n_all, 4),
        "up_rate": round(n_up / n_all, 4),
        "hit_on_up": round(tpr, 4),
        "hit_on_down": round(tnr, 4),
        "long_calls": n_call_up,
        "short_calls": n_call_down,
        "p_value": round(_balanced_p_value(balanced, n_up, n_down, horizon), 6),
    }


def _ic_decay(
    factor: Tensor, opens: Tensor, slices: list[tuple[int, int]],
    horizons: tuple[int, ...],
) -> list[dict]:
    """不同 horizon 下的 IC，用来看预测力衰减多快。"""
    out = []
    for h in horizons:
        tgt = MT5DataManager._compute_target_ret(opens.unsqueeze(0), horizon=h)[0]
        xs, ys = [], []
        for lo, hi in slices:
            # 末尾 h+1 根的 target 是补零的边界值，纳入会稀释 IC。
            end = min(hi, tgt.numel() - h - 1)
            if end <= lo:
                continue
            xs.append(factor[lo:end])
            ys.append(tgt[lo:end])
        if not xs:
            out.append({"horizon": h, "ic": 0.0, "n": 0})
            continue
        x = torch.cat(xs)
        y = torch.cat(ys)
        out.append({
            "horizon": h,
            "ic": round(MT5Backtest._pearson(x, y), 4),
            "n": int(x.numel()),
        })
    return out


def _ic_monthly(
    factor: Tensor, ret: Tensor, times: Tensor | None,
    slices: list[tuple[int, int]],
) -> list[dict]:
    """按月滚动的 IC 序列：识别「前两年准、后一年失效」这类衰减。

    门槛用 MIN_MONTH_SAMPLES 而非 MIN_BIN_SAMPLES：日线一个月只有约 20 根 bar，
    套 30 的门槛会把整条日线序列全过滤掉。单月 IC 本来就噪声大，这条序列看的是
    趋势形状（是不是一路往下），不是任一点的精确值。
    """
    if times is None:
        return []
    from datetime import datetime, timezone

    buckets: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for lo, hi in slices:
        for t in range(lo, hi):
            ts = int(times[t].item())
            if ts <= 0:
                continue
            key = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m")
            buckets[key].append((float(factor[t].item()), float(ret[t].item())))

    out = []
    for key in sorted(buckets):
        pairs = buckets[key]
        if len(pairs) < MIN_MONTH_SAMPLES:
            continue
        x = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
        y = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
        out.append({
            "month": key,
            "ic": round(MT5Backtest._pearson(x, y), 4),
            "n": len(pairs),
        })
    return out


def _decile_stats(factor_val: Tensor, ret_val: Tensor, bin_edges: Tensor) -> dict:
    """分层测试：因子值分十档，看每档未来平均收益是否单调。

    这是最关键的一项。IC 高但不单调，说明相关性来自少数极端样本；单调才意味着
    「因子值越高，未来涨得越多」这句话在整个取值范围上都成立。

    含 IF_GT 之类比较算子的公式输出是阶梯状的，取值只有寥寥几级，等频分位点大量
    重合后实际档数会远少于 10。少于 3 档时秩相关没有意义（两点必然完美相关或
    完全无关），此时 monotonicity 返回 None 而非 0.0——0.0 会被读成「毫无单调性」，
    但真实情况是「档位太少，这项测不出来」。
    """
    if bin_edges.numel() == 0 or factor_val.numel() == 0:
        return {"bins": [], "monotonicity": None, "top_minus_bottom": 0.0}

    idx = torch.bucketize(factor_val, bin_edges)
    rows = []
    for b in range(int(bin_edges.numel()) + 1):
        mask = idx == b
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        rb = ret_val[mask]
        rows.append({
            "bin": b + 1,
            "n": cnt,
            "mean_ret": round(float(rb.mean().item()), 6),
            "up_rate": round(float((rb > 0).float().mean().item()), 4),
        })

    mono = (
        round(_spearman([r["bin"] for r in rows], [r["mean_ret"] for r in rows]), 4)
        if len(rows) >= 3 else None
    )
    spread = (rows[-1]["mean_ret"] - rows[0]["mean_ret"]) if len(rows) >= 2 else 0.0
    return {
        "bins": rows,
        "monotonicity": mono,
        "n_bins": len(rows),
        "top_minus_bottom": round(spread, 6),
    }


def _regime_stats(
    factor_val: Tensor, ret_val: Tensor, trail_val: Tensor, threshold: float,
) -> list[dict]:
    """按行情状态分组统计。

    状态由**过去** trail 窗口的涨跌幅决定（因果，不含未来信息）。分组只是描述性
    的，用来回答「这个因子是不是只在单边上涨里有效」。
    """
    groups = {
        "上涨": trail_val > threshold,
        "震荡": (trail_val >= -threshold) & (trail_val <= threshold),
        "下跌": trail_val < -threshold,
    }
    out = []
    for name, mask in groups.items():
        cnt = int(mask.sum().item())
        f = factor_val[mask]
        r = ret_val[mask]
        actual_up = r > 0
        n_up = int(actual_up.sum().item())
        n_dn = cnt - n_up
        if cnt < MIN_BIN_SAMPLES or n_up == 0 or n_dn == 0:
            out.append({"regime": name, "n": cnt, "balanced": None,
                        "up_rate": None, "ic": None})
            continue
        pred_up = f > f.median()
        tpr = (pred_up & actual_up).sum().item() / n_up
        tnr = ((~pred_up) & (~actual_up)).sum().item() / n_dn
        out.append({
            "regime": name,
            "n": cnt,
            "balanced": round(0.5 * (tpr + tnr), 4),
            "up_rate": round(n_up / cnt, 4),
            "ic": round(MT5Backtest._pearson(f, r), 4),
        })
    return out


# ──────────────────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────────────────

def evaluate_symbol(
    factor: Tensor,
    opens: Tensor,
    times: Tensor | None = None,
    horizon: int | None = None,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    n_folds: int = 5,
    gap: int | None = None,
    n_bins: int = DEFAULT_N_BINS,
) -> dict:
    """对单个品种做预测体检。

    Args:
        factor:  一维因子序列 [T]。
        opens:   一维开盘价序列 [T]。
        times:   一维 Unix 秒时间戳 [T]，用于按月 IC；可省略。
        horizon: 主预测跨度，默认取 ModelConfig.TARGET_HORIZON。
        n_folds/gap: walk-forward 参数，默认与训练一致。

    Returns:
        统计字典，所有数值均只在验证段上得出。
    """
    H = int(horizon or ModelConfig.TARGET_HORIZON)
    gap = int(gap if gap is not None else getattr(ModelConfig, "WF_GAP", 20))
    T = int(factor.numel())

    target = MT5DataManager._compute_target_ret(opens.unsqueeze(0), horizon=H)[0]
    # 末尾 H+1 根是补零边界，不是真实答案，一律排除。
    valid_end = max(0, T - H - 1)

    folds, slices = _val_slices(T, n_folds, gap)
    slices = [(lo, min(hi, valid_end)) for lo, hi in slices]
    slices = [(lo, hi) for lo, hi in slices if hi > lo]
    if not slices:
        return {"n_samples": 0, "error": "验证段为空，数据太短"}

    # 每折的阈值/分箱边界都取自该折训练段
    thresholds: list[float] = []
    edge_list: list[Tensor] = []
    for f in folds[:len(slices)]:
        tr = factor[f["train_start"]:min(f["train_end"], valid_end)]
        if tr.numel() < n_bins * 2:
            tr = factor[:valid_end]
        thresholds.append(float(tr.median().item()))
        qs = torch.linspace(0, 1, n_bins + 1, dtype=tr.dtype)[1:-1]
        edge_list.append(torch.unique(torch.quantile(tr, qs)))

    f_val = torch.cat([factor[lo:hi] for lo, hi in slices])
    r_val = torch.cat([target[lo:hi] for lo, hi in slices])

    # 分层与校准用第一折训练段的边界（各折边界不同则无法合并分档）
    bin_edges = edge_list[0] if edge_list else torch.tensor([])

    # Regime：过去 W 根的涨跌幅，W 取 horizon 的若干倍以覆盖一段趋势
    W = max(20, H * 4)
    log_open = torch.log(opens.clamp(min=1e-9))
    trail = torch.zeros_like(log_open)
    if T > W:
        trail[W:] = log_open[W:] - log_open[:-W]
    trail_val = torch.cat([trail[lo:hi] for lo, hi in slices])
    regime_thr = float(trail_val.abs().quantile(0.5).item())

    return {
        "horizon": H,
        "n_folds": len(slices),
        "gap": gap,
        "val_ranges": [[lo, hi] for lo, hi in slices],
        "n_samples": int(f_val.numel()),
        "hit": _hit_stats(factor, target, thresholds, slices, H),
        "ic": round(MT5Backtest._pearson(f_val, r_val), 4),
        "ic_stability": round(
            MT5Backtest._forecast_ic_stability(
                f_val.unsqueeze(0), r_val.unsqueeze(0)
            ), 3),
        "ic_decay": _ic_decay(factor, opens, slices, horizons),
        "ic_monthly": _ic_monthly(factor, target, times, slices),
        "deciles": _decile_stats(f_val, r_val, bin_edges),
        "calibration": build_calibration_table(f_val, r_val, n_bins),
        "regimes": _regime_stats(f_val, r_val, trail_val, regime_thr),
    }


def evaluate_forecast(
    factors: Tensor,
    raw_dict: dict,
    symbols: list[str],
    **kwargs,
) -> dict:
    """对所有品种做预测体检。

    Args:
        factors:  [N, T] 因子张量。
        raw_dict: 含 "open"（[N, T]）与可选 "time"（[N, T]）。
        symbols:  品种名，长度 N。

    Returns:
        {"mode": "forecast", "symbols": {sym: 统计...}}
    """
    opens = raw_dict["open"]
    times = raw_dict.get("time")
    out: dict = {
        "mode": "forecast",
        "horizon": int(kwargs.get("horizon") or ModelConfig.TARGET_HORIZON),
        "symbols": {},
    }
    for i, sym in enumerate(symbols):
        out["symbols"][sym] = evaluate_symbol(
            factors[i], opens[i],
            times[i] if times is not None else None,
            **kwargs,
        )
    return out
