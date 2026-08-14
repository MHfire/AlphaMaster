"""
model_core/forecast_eval.py — 纯预测模式的「体检报告」

回答的问题不是「按这个因子下单能赚多少」，而是「这个因子对未来 H 根 bar 的
涨跌方向判断得准不准、准得稳不稳、能不能换算成可信的概率」。

六组统计，全部只在 walk-forward 的**验证段**上计算：

1. 命中率     —— 全覆盖与弃权两套口径，附 0.5 基线与显著性 p 值
2. IC 衰减    —— horizon = 1/3/5/10/20 的 IC，以及按月滚动的 IC 序列
3. 分层测试   —— 因子值分十档，每档未来平均收益 + 单调性（最关键的一项）
4. 概率校准   —— 每档历史上涨频率，即「因子值 → 上涨概率」的映射表
5. Regime 分组 —— 涨/震荡/跌三段分别看命中率与 IC
6. 波动分组   —— 低/中/高 ATR 三段分别看命中率与 IC，回答「静盘里还灵不灵」

刻意不含 Sortino、资金曲线、成本、交易笔数——那些属于交易回测，见 backtest_viz。

分箱边界与命中率阈值一律取自**训练段**再应用到验证段，避免用验证段自己的
分位数去切验证段（那等于偷看答案，会把命中率系统性抬高）。

有效波动中性带（2026-08-11）：未来 H 根振幅不足 k×ATR%×sqrt(H) 的样本既不算涨
也不算跌，一律排除在上述统计之外。因此本模块产出的 prob_up 是**条件概率**——
「在确实走出有效波动的前提下上涨的概率」，必须与同档的 move_rate（该档历史上
真的走出有效波动的比例）一起解读，单看 prob_up 会高估可操作性。

表态覆盖率 / 弃权（2026-08-11）：信号只集中在因子分布两端，中间几档的涨跌接近
随机，因此训练与实时都只在因子越过 FORECAST_COVERAGE 分位切点时才给方向。
命中率因此有两套：balanced 是对每根 bar 都表态的旧口径，balanced_cond 是弃权
口径——后者才是训练目标优化的量，也是实时端真实的行为。校准表另出 edge_lo /
edge_hi 供实时端做同样的判断。注意它与中性带性质不同：中性带按「未来振幅够不
够」筛，用了未来信息只能训练时用；覆盖率按「因子够不够极端」筛，实时可照搬。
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
    mask: Tensor | None = None,
    coverage: float | None = None,
) -> dict:
    """把因子值等频切成 n_bins 档，统计每档历史上涨频率与有效波动比例。

    这是「因子值 → 上涨概率」的唯一合法换算方式。注意 tanh(factor) 是仓位比例，
    数值同样落在 0~1 但那是仓位不是概率，两者不能混用。

    传入有效波动掩码时：
      - **分档边界仍取自全体样本**。实时时因子值可能落在任何位置，边界必须覆盖
        完整取值域；只有档内统计的样本集合被收窄。
      - prob_up 变成条件概率「该档内确实走出有效波动的样本中涨的比例」，
        另给 move_rate =「该档内走出有效波动的比例」。两者相乘才是「涨且走得动」
        的无条件概率，实时端据此拦掉静盘档位。

    另出 edge_lo / edge_hi：训练时只在因子落进分布两端各 coverage/2 时才表态
    （见 MT5Backtest._hit_rate），这两个数就是那两个切点。实时端拿它们做同样的
    弃权判断，训练与上线的开口口径才一致——否则模型按「只在极端档说话」优化，
    上线却对每根 bar 都给方向，报出来的概率不再是训练时兑现过的那个。
    与分档边界同理，切点取自**全体**样本。

    Args:
        factor_vals: 一维因子值。
        future_ret:  与之同下标对齐的未来 H 根 bar 收益。
        n_bins:      档位数。
        mask:        与之同下标对齐的有效波动掩码；None 表示全部计入。
        coverage:    表态覆盖率；None 表示读 ModelConfig.FORECAST_COVERAGE。

    Returns:
        {"n_bins", "edges", "bins": [{lo, hi, prob_up, n, n_move, move_rate,
         mean_ret}], "n_samples", "n_move", "move_rate", "base_rate",
         "coverage", "edge_lo", "edge_hi"}；样本不足时 bins 为空。
    """
    x = factor_vals.flatten().float()
    y = future_ret.flatten().float()
    n = min(x.numel(), y.numel())
    x, y = x[:n], y[:n]

    if mask is None:
        m = torch.ones_like(x, dtype=torch.bool)
    else:
        m = mask.flatten().bool()[:n]

    cov = (
        float(getattr(ModelConfig, "FORECAST_COVERAGE", 1.0))
        if coverage is None else float(coverage)
    )

    finite = torch.isfinite(x) & torch.isfinite(y)
    x, y, m = x[finite], y[finite], m[finite]
    if x.numel() < n_bins * 2:
        return {"n_bins": n_bins, "edges": [], "bins": [],
                "n_samples": int(x.numel()), "n_move": int(m.sum().item()),
                "move_rate": 0.0, "base_rate": 0.0,
                "coverage": cov, "edge_lo": None, "edge_hi": None}

    qs = torch.linspace(0, 1, n_bins + 1, dtype=x.dtype)[1:-1]
    edges = torch.quantile(x, qs)
    # 因子值大量重复时相邻分位点会相等，去重后档数减少，好过产出空档。
    edges = torch.unique(edges)

    idx = torch.bucketize(x, edges)
    bins = []
    for b in range(int(edges.numel()) + 1):
        in_bin = idx == b
        cnt = int(in_bin.sum().item())
        if cnt == 0:
            continue
        xb = x[in_bin]
        moved = in_bin & m
        n_move = int(moved.sum().item())
        ym = y[moved]
        bins.append({
            "lo": float(xb.min().item()),
            "hi": float(xb.max().item()),
            # 该档没有任何有效波动样本时概率无从谈起，留 0.5 表示「不知道」，
            # 由调用方靠 n_move 判断可信度。
            "prob_up": float((ym > 0).float().mean().item()) if n_move else 0.5,
            "n": cnt,
            "n_move": n_move,
            "move_rate": round(n_move / cnt, 4),
            "mean_ret": float(ym.mean().item()) if n_move else 0.0,
        })

    n_move_total = int(m.sum().item())
    edge_lo, edge_hi = MT5Backtest._coverage_edges(x, cov)
    return {
        "n_bins": len(bins),
        "edges": [float(v) for v in edges.tolist()],
        "bins": bins,
        "n_samples": int(x.numel()),
        "n_move": n_move_total,
        "move_rate": round(n_move_total / max(1, int(x.numel())), 4),
        "base_rate": (
            float((y[m] > 0).float().mean().item()) if n_move_total else 0.0
        ),
        # 实时端的弃权边界：edge_lo < 因子值 < edge_hi 时不给方向。
        # 两者相等（coverage>=1 或因子取值大量重复）意味着不弃权。
        "coverage": cov,
        "edge_lo": edge_lo,
        "edge_hi": edge_hi,
    }


def lookup_bin(calibration: dict, value: float) -> dict | None:
    """查校准表：因子值落在哪一档，返回该档的完整统计。

    Returns:
        该档字典（含 prob_up / n / n_move / move_rate / mean_ret），另附 index =
        该档在 bins 里的下标，供展示层标出因子当前落点；表不可用或因子值非有限时
        返回 None。

        n_move 由调用方判断是否足够（见 MIN_BIN_SAMPLES），太少的档位不该展示成
        「概率 70%」——那可能只是 3 个样本里中了 2 个。

        引入中性带之前生成的旧表没有 n_move / move_rate，此处按「全部样本都算
        有效波动」补齐，使旧表在实时端的行为与改动前完全一致。
    """
    if not calibration:
        return None
    bins = calibration.get("bins") or []
    edges = calibration.get("edges") or []
    if not bins or len(bins) != len(edges) + 1:
        return None
    if not math.isfinite(value):
        return None

    pos = 0
    for e in edges:
        if value <= e:
            break
        pos += 1
    pos = min(pos, len(bins) - 1)
    b = dict(bins[pos])
    b["index"] = pos
    if "n_move" not in b:
        b["n_move"] = int(b.get("n", 0))
        b["move_rate"] = 1.0
    return b


def lookup_prob_up(calibration: dict, value: float) -> tuple[float | None, int]:
    """lookup_bin 的简化包装：只取 (上涨概率, 该档有效波动样本数)。"""
    b = lookup_bin(calibration, value)
    if b is None:
        return None, 0
    return float(b["prob_up"]), int(b["n_move"])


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
    mask: Tensor | None = None,
    edges: list[tuple[float, float]] | None = None,
    coverage: float = 1.0,
) -> dict:
    """命中率：全覆盖口径与弃权口径两套，含基线与显著性。

    看涨/看跌一律由该折**训练段**的因子分布定切点，再应用到验证段。用训练段
    阈值而不是验证段自己的分位数，否则相当于用答案的分布来定义问题；这也正是
    实时端的处境——拿历史建好的边界去判断新到的因子值。

    两套口径：
      - balanced：全覆盖，对验证段每根 bar 都表态（阈值取训练段中位数）。
      - balanced_cond：弃权，只在因子越过训练段的 coverage 分位切点时才表态，
        中间不表态。这是训练目标实际优化的量（见 MT5Backtest._hit_rate），也是
        实时端实际的行为。

    两者都用**平衡口径**（两个方向各取一半），基线固定 0.5：全覆盖用涨/跌样本
    上的召回率，弃权用两个方向的精确率，无预测力时都恰好 0.5。不用整体命中率
    是因为它会被涨跌样本不平衡带偏——H=10 时约六成窗口是跌的，「永远猜跌」
    整体命中率就有 58%，拿它当基线会把有效因子误判成无效。

    coverage_actual 是弃权口径下真正表态的样本占比。它显著偏离 coverage 就说明
    因子在漂移：训练段定的切点套到验证段上不再是那个分位数（600028 日线实测
    各折看涨判定占比在 29%~85% 之间横跳）。

    传入 mask 后只统计走出有效波动的样本，n_samples 也随之变成过滤后的数量；
    被剔除的比例单独记在 move_rate 里。
    """
    hit_all = tp = tn = 0
    n_all = n_call_up = n_call_down = 0
    n_up = n_down = 0
    n_total = 0
    # 弃权口径：只累计「表态了」的样本
    c_up_hit = c_dn_hit = c_up = c_dn = 0

    edge_list = edges or [(t, t) for t in thresholds]
    for (lo, hi), thr, (e_lo, e_hi) in zip(slices, thresholds, edge_list):
        f = factor[lo:hi]
        r = ret[lo:hi]
        if f.numel() == 0:
            continue
        pred_up = f > thr
        actual_up = r > 0
        sel_dn, sel_up = f <= e_lo, f >= e_hi
        if e_lo >= e_hi:                       # 切点重合＝不弃权
            sel_dn, sel_up = f <= e_lo, f > e_hi
        n_total += int(f.numel())
        if mask is not None:
            m = mask[lo:hi].bool()
            pred_up, actual_up = pred_up[m], actual_up[m]
            sel_dn, sel_up = sel_dn[m], sel_up[m]
            if pred_up.numel() == 0:
                continue

        hit_all += int((pred_up == actual_up).sum().item())
        n_all += int(pred_up.numel())
        n_up += int(actual_up.sum().item())
        n_down += int((~actual_up).sum().item())
        n_call_up += int(pred_up.sum().item())
        n_call_down += int((~pred_up).sum().item())
        tp += int((pred_up & actual_up).sum().item())
        tn += int((~pred_up & ~actual_up).sum().item())

        c_up += int(sel_up.sum().item())
        c_dn += int(sel_dn.sum().item())
        c_up_hit += int((sel_up & actual_up).sum().item())
        c_dn_hit += int((sel_dn & ~actual_up).sum().item())

    if n_all == 0 or n_up == 0 or n_down == 0:
        return {"n_samples": n_all, "n_total": n_total,
                "move_rate": round(n_all / max(1, n_total), 4)}

    tpr = tp / n_up
    tnr = tn / n_down
    balanced = 0.5 * (tpr + tnr)

    out = {
        "n_samples": n_all,
        # 验证段总样本与其中走出有效波动的比例：命中率只在后者上评判
        "n_total": n_total,
        "move_rate": round(n_all / max(1, n_total), 4),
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
        "coverage": round(coverage, 4),
        "n_calls": c_up + c_dn,
        # 分侧开口数：只有合计数的话，「一侧几乎不开口」这种退化会被合计数掩盖。
        # 训练端对同一现象的处理是按基准率填充那一侧（见 MT5Backtest._hit_rate），
        # 验收端要能看见它发生过。
        "n_long_calls": c_up,
        "n_short_calls": c_dn,
        "coverage_actual": round((c_up + c_dn) / n_all, 4),
    }
    if c_up and c_dn:
        acc_up, acc_dn = c_up_hit / c_up, c_dn_hit / c_dn
        cond = 0.5 * (acc_up + acc_dn)
        out.update({
            "balanced_cond": round(cond, 4),
            "edge_cond": round(cond - 0.5, 4),
            "acc_on_long_call": round(acc_up, 4),
            "acc_on_short_call": round(acc_dn, 4),
            "p_value_cond": round(
                _balanced_p_value(cond, c_up, c_dn, horizon), 6
            ),
        })
    return out


def _atr_pct(raw2d: dict | None) -> Tensor | None:
    """一维 ATR%（因果），与中性带阈值同源；缺 OHLC 时返回 None。"""
    if raw2d is None:
        return None
    from .features import MT5FeatureEngineer

    w = max(2, int(getattr(ModelConfig, "FORECAST_ATR_WINDOW", 14)))
    close = raw2d["close"]
    atr = MT5FeatureEngineer._atr(close, raw2d["high"], raw2d["low"], w=w)
    return (atr / close.clamp(min=1e-9))[0]


def _ic_decay(
    factor: Tensor, opens: Tensor, slices: list[tuple[int, int]],
    horizons: tuple[int, ...], raw2d: dict | None = None,
) -> list[dict]:
    """不同 horizon 下的 IC，用来看预测力衰减多快。

    每个 horizon 用自己的中性带阈值（k×ATR%×sqrt(h)，随 h 放大），否则短 horizon
    会被大量原地不动的样本压平，衰减曲线的形状失真。
    """
    out = []
    for h in horizons:
        tgt = MT5DataManager._compute_target_ret(opens.unsqueeze(0), horizon=h)[0]
        move_h = _move_mask_1d(raw2d, tgt, h)
        xs, ys = [], []
        for lo, hi in slices:
            # 末尾 h+1 根的 target 是补零的边界值，纳入会稀释 IC。
            end = min(hi, tgt.numel() - h - 1)
            if end <= lo:
                continue
            if move_h is None:
                xs.append(factor[lo:end])
                ys.append(tgt[lo:end])
            else:
                m = move_h[lo:end]
                xs.append(factor[lo:end][m])
                ys.append(tgt[lo:end][m])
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
    slices: list[tuple[int, int]], move_mask: Tensor | None = None,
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
            if move_mask is not None and not bool(move_mask[t]):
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


def _decile_stats(
    factor_val: Tensor, ret_val: Tensor, bin_edges: Tensor,
    move_mask: Tensor | None = None,
) -> dict:
    """分层测试：因子值分十档，看每档未来平均收益是否单调。

    这是最关键的一项。IC 高但不单调，说明相关性来自少数极端样本；单调才意味着
    「因子值越高，未来涨得越多」这句话在整个取值范围上都成立。

    含 IF_GT 之类比较算子的公式输出是阶梯状的，取值只有寥寥几级，等频分位点大量
    重合后实际档数会远少于 10。少于 3 档时秩相关没有意义（两点必然完美相关或
    完全无关），此时 monotonicity 返回 None 而非 0.0——0.0 会被读成「毫无单调性」，
    但真实情况是「档位太少，这项测不出来」。

    move_mask 与校准表同口径：档位划分用全体样本，档内收益只统计走出有效波动的
    样本，并附上该档的 move_rate。
    """
    if bin_edges.numel() == 0 or factor_val.numel() == 0:
        return {"bins": [], "monotonicity": None, "top_minus_bottom": 0.0}

    if move_mask is None:
        move_mask = torch.ones_like(factor_val, dtype=torch.bool)

    idx = torch.bucketize(factor_val, bin_edges)
    rows = []
    for b in range(int(bin_edges.numel()) + 1):
        in_bin = idx == b
        cnt = int(in_bin.sum().item())
        if cnt == 0:
            continue
        rb = ret_val[in_bin & move_mask]
        if rb.numel() == 0:
            continue
        rows.append({
            "bin": b + 1,
            "n": cnt,
            "n_move": int(rb.numel()),
            "move_rate": round(rb.numel() / cnt, 4),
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


def _group_stats(
    factor_val: Tensor, ret_val: Tensor, groups: dict[str, Tensor],
    key: str, move_mask: Tensor | None = None,
) -> list[dict]:
    """在若干互斥分组上分别算命中率与 IC。

    看涨/看跌阈值取该组**全部**样本的因子中位数（不受有效波动筛选影响），
    命中率与 IC 只在走出有效波动的样本上统计，与主口径一致。
    """
    if move_mask is None:
        move_mask = torch.ones_like(factor_val, dtype=torch.bool)

    out = []
    for name, sel in groups.items():
        cnt = int(sel.sum().item())
        thr = factor_val[sel].median() if cnt else torch.tensor(0.0)
        moved = sel & move_mask
        f = factor_val[moved]
        r = ret_val[moved]
        actual_up = r > 0
        n_up = int(actual_up.sum().item())
        n_dn = int(f.numel()) - n_up
        row = {key: name, "n": cnt, "n_move": int(f.numel()),
               "move_rate": round(f.numel() / cnt, 4) if cnt else None}
        if f.numel() < MIN_BIN_SAMPLES or n_up == 0 or n_dn == 0:
            row.update({"balanced": None, "up_rate": None, "ic": None})
            out.append(row)
            continue
        pred_up = f > thr
        tpr = (pred_up & actual_up).sum().item() / n_up
        tnr = ((~pred_up) & (~actual_up)).sum().item() / n_dn
        row.update({
            "balanced": round(0.5 * (tpr + tnr), 4),
            "up_rate": round(n_up / int(f.numel()), 4),
            "ic": round(MT5Backtest._pearson(f, r), 4),
        })
        out.append(row)
    return out


def _regime_stats(
    factor_val: Tensor, ret_val: Tensor, trail_val: Tensor, threshold: float,
    move_mask: Tensor | None = None,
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
    return _group_stats(factor_val, ret_val, groups, "regime", move_mask)


def _vol_regime_stats(
    factor_val: Tensor, ret_val: Tensor, atr_val: Tensor,
    move_mask: Tensor | None = None,
) -> list[dict]:
    """按波动水平分组统计：低 / 中 / 高 ATR 各三分之一。

    直接回答「这个因子是不是只在放量大波动里有效、一进地量就失灵」。大盘蓝筹与
    震荡区间的可预测性差，主要就体现在低波动组——那一组的 move_rate 会明显偏低，
    balanced 也更贴近 0.5。波动分位取自验证段自身，只是描述性分组，不参与选优。
    """
    if atr_val.numel() == 0:
        return []
    q1 = atr_val.quantile(1.0 / 3.0)
    q2 = atr_val.quantile(2.0 / 3.0)
    groups = {
        "低波动": atr_val <= q1,
        "中波动": (atr_val > q1) & (atr_val <= q2),
        "高波动": atr_val > q2,
    }
    return _group_stats(factor_val, ret_val, groups, "vol_regime", move_mask)


# ──────────────────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────────────────

def _bar_dict(bars: dict | None, opens: Tensor) -> dict | None:
    """把一维 OHLC 序列整理成 _compute_move_mask 要的 [1, T] 字典。"""
    if not bars:
        return None
    try:
        return {
            "open":  opens.unsqueeze(0).float(),
            "high":  bars["high"].unsqueeze(0).float(),
            "low":   bars["low"].unsqueeze(0).float(),
            "close": bars["close"].unsqueeze(0).float(),
        }
    except (KeyError, AttributeError):
        return None


def _move_mask_1d(raw2d: dict | None, target: Tensor, horizon: int) -> Tensor | None:
    """按给定 horizon 生成一维有效波动掩码；缺 OHLC 或中性带关闭时返回 None。"""
    if raw2d is None:
        return None
    m = MT5DataManager._compute_move_mask(
        raw2d, target.unsqueeze(0), horizon=horizon
    )[0]
    # 中性带关闭时 _compute_move_mask 返回全 True，等价于不过滤，直接退成 None
    # 让下游走原路径，避免多余的布尔索引开销。
    return None if bool(m.all()) else m


def evaluate_symbol(
    factor: Tensor,
    opens: Tensor,
    times: Tensor | None = None,
    horizon: int | None = None,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    n_folds: int | None = None,
    gap: int | None = None,
    n_bins: int = DEFAULT_N_BINS,
    bars: dict | None = None,
    coverage: float | None = None,
) -> dict:
    """对单个品种做预测体检。

    Args:
        factor:  一维因子序列 [T]。
        opens:   一维开盘价序列 [T]。
        times:   一维 Unix 秒时间戳 [T]，用于按月 IC；可省略。
        horizon: 主预测跨度，默认取 ModelConfig.TARGET_HORIZON。
        n_folds/gap: walk-forward 参数，默认与训练一致。
        bars:    含 "high"/"low"/"close" 的一维序列字典，用于算 ATR 中性带与
                 波动分组。省略时退回不设中性带的旧口径（此时 prob_up 是无条件
                 概率，move_rate 恒为 1）。
        coverage: 表态覆盖率，默认取 ModelConfig.FORECAST_COVERAGE。

    Returns:
        统计字典，所有数值均只在验证段上得出。
    """
    H = int(horizon or ModelConfig.TARGET_HORIZON)
    gap = int(gap if gap is not None else getattr(ModelConfig, "WF_GAP", 20))
    # 折数与训练端共用 ModelConfig.WF_N_FOLDS，否则体检报告切出来的验证段会和
    # 训练时评分用的验证段不是同一批 bar。
    n_folds = int(
        n_folds if n_folds is not None else getattr(ModelConfig, "WF_N_FOLDS", 4)
    )
    cov = float(
        coverage if coverage is not None
        else getattr(ModelConfig, "FORECAST_COVERAGE", 1.0)
    )
    T = int(factor.numel())

    target = MT5DataManager._compute_target_ret(opens.unsqueeze(0), horizon=H)[0]
    raw2d = _bar_dict(bars, opens)
    move = _move_mask_1d(raw2d, target, H)
    # 末尾 H+1 根是补零边界，不是真实答案，一律排除。
    valid_end = max(0, T - H - 1)

    folds, slices = _val_slices(T, n_folds, gap)
    slices = [(lo, min(hi, valid_end)) for lo, hi in slices]
    slices = [(lo, hi) for lo, hi in slices if hi > lo]
    if not slices:
        return {"n_samples": 0, "error": "验证段为空，数据太短"}

    # 每折的阈值/分箱边界/弃权切点都取自该折训练段，再套到验证段上——这正是
    # 实时端的处境：拿历史建好的边界去判断新到的因子值。
    thresholds: list[float] = []
    edge_list: list[Tensor] = []
    cov_cuts: list[tuple[float, float]] = []
    for f in folds[:len(slices)]:
        tr = factor[f["train_start"]:min(f["train_end"], valid_end)]
        if tr.numel() < n_bins * 2:
            tr = factor[:valid_end]
        thresholds.append(float(tr.median().item()))
        qs = torch.linspace(0, 1, n_bins + 1, dtype=tr.dtype)[1:-1]
        edge_list.append(torch.unique(torch.quantile(tr, qs)))
        cov_cuts.append(MT5Backtest._coverage_edges(tr, cov))

    f_val = torch.cat([factor[lo:hi] for lo, hi in slices])
    r_val = torch.cat([target[lo:hi] for lo, hi in slices])
    m_val = (
        torch.cat([move[lo:hi] for lo, hi in slices]) if move is not None else None
    )

    # IC / IC 稳定性同样只看有效波动样本，与命中率、校准表保持同一口径
    f_ic, r_ic = (f_val, r_val) if m_val is None else (f_val[m_val], r_val[m_val])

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

    # 波动分组用与中性带同源的 ATR%（因果，只看过去 window 根）
    atr_pct = _atr_pct(raw2d)
    atr_val = (
        torch.cat([atr_pct[lo:hi] for lo, hi in slices])
        if atr_pct is not None else torch.tensor([])
    )

    return {
        "horizon": H,
        "n_folds": len(slices),
        "gap": gap,
        "val_ranges": [[lo, hi] for lo, hi in slices],
        "n_samples": int(f_val.numel()),
        "deadzone_atr": (
            float(getattr(ModelConfig, "FORECAST_DEADZONE_ATR", 0.0))
            if move is not None else 0.0
        ),
        "coverage": cov,
        "hit": _hit_stats(
            factor, target, thresholds, slices, H, move, cov_cuts, cov
        ),
        "ic": round(MT5Backtest._pearson(f_ic, r_ic), 4),
        "ic_stability": round(
            MT5Backtest._forecast_ic_stability(
                f_val.unsqueeze(0), r_val.unsqueeze(0),
                mask=None if m_val is None else m_val.unsqueeze(0),
            ), 3),
        "ic_decay": _ic_decay(factor, opens, slices, horizons, raw2d),
        "ic_monthly": _ic_monthly(factor, target, times, slices, move),
        "deciles": _decile_stats(f_val, r_val, bin_edges, m_val),
        "calibration": build_calibration_table(f_val, r_val, n_bins, m_val, cov),
        "regimes": _regime_stats(f_val, r_val, trail_val, regime_thr, m_val),
        "vol_regimes": _vol_regime_stats(f_val, r_val, atr_val, m_val),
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
        raw_dict: 含 "open"（[N, T]）与可选 "high"/"low"/"close"/"time"（[N, T]）。
                  缺 high/low/close 时无法算 ATR，中性带与波动分组自动跳过。
        symbols:  品种名，长度 N。

    Returns:
        {"mode": "forecast", "symbols": {sym: 统计...}}
    """
    opens = raw_dict["open"]
    times = raw_dict.get("time")
    has_ohlc = all(k in raw_dict for k in ("high", "low", "close"))
    out: dict = {
        "mode": "forecast",
        "horizon": int(kwargs.get("horizon") or ModelConfig.TARGET_HORIZON),
        "deadzone_atr": (
            float(getattr(ModelConfig, "FORECAST_DEADZONE_ATR", 0.0))
            if has_ohlc else 0.0
        ),
        "coverage": float(
            kwargs.get("coverage")
            if kwargs.get("coverage") is not None
            else getattr(ModelConfig, "FORECAST_COVERAGE", 1.0)
        ),
        "symbols": {},
    }
    for i, sym in enumerate(symbols):
        out["symbols"][sym] = evaluate_symbol(
            factors[i], opens[i],
            times[i] if times is not None else None,
            bars=(
                {k: raw_dict[k][i] for k in ("high", "low", "close")}
                if has_ohlc else None
            ),
            **kwargs,
        )
    return out
