"""
tests/unit/test_forecast_deadzone.py — 有效波动中性带 + 表态覆盖率（弃权）

两个都在收窄参与评分的样本，但性质完全不同，测试也分成两组：

中性带按「未来 H 根振幅够不够」筛，用到了未来信息，只能训练时用。这些测试守住
三条底线：阈值必须因果（只用过去的 ATR）、关掉开关必须与引入中性带前完全等价、
以及被剔除的恰好是那些原地不动的样本——后者正是 prob_up 被系统性压低的根源。

覆盖率按「因子够不够极端」筛，只用当下信息，实时端照搬。这些测试守住的是：
基线必须严格是 0.5（与涨跌样本比例无关）、退化输入不能给出分数、以及校准表带出的
edge_lo/edge_hi 必须与训练侧的切分完全互补——否则模型按「只在极端档表态」优化、
上线却按别的标准开口，报出来的概率就不是训练时兑现过的那个。
"""
import pytest
import torch

from data_pipeline.data_manager import MT5DataManager
from model_core.backtest import MT5Backtest
from model_core.config import ModelConfig
from model_core.forecast_eval import build_calibration_table, lookup_bin
from strategy_manager.live_signal import _call_zone


def _make_bars(T: int = 400, seed: int = 0) -> dict:
    """造一段带明显静盘段的价格：前半段几乎不动，后半段正常波动。"""
    g = torch.Generator().manual_seed(seed)
    step = torch.randn(T, generator=g) * 0.01
    step[: T // 2] *= 0.02                      # 前半段振幅压到五十分之一
    close = 100.0 * torch.exp(torch.cumsum(step, dim=0))
    high = close * 1.001
    low = close * 0.999
    return {
        "open": close.unsqueeze(0),
        "high": high.unsqueeze(0),
        "low": low.unsqueeze(0),
        "close": close.unsqueeze(0),
    }


def _mask_for(raw: dict, horizon: int = 5, k: float = 0.3) -> tuple:
    target = MT5DataManager._compute_target_ret(raw["open"], horizon=horizon)
    mask = MT5DataManager._compute_move_mask(raw, target, horizon=horizon, k=k)
    return target, mask


# ── 掩码本身 ────────────────────────────────────────────────────────────────

def test_deadzone_disabled_keeps_every_sample():
    """k=0 表示关闭中性带，必须退回「全部样本参与」的旧口径。"""
    raw = _make_bars()
    _, mask = _mask_for(raw, k=0.0)
    assert mask.dtype is torch.bool
    assert bool(mask.all()), "k=0 时不应剔除任何样本"


def test_threshold_is_causal():
    """阈值只能用过去的 ATR：改动 t 之后的高低收，不得改变 t 之前的掩码。

    open 保持不变，所以 target_ret 本身不变；若掩码变了，只可能是阈值偷看了未来。
    """
    raw = _make_bars()
    cut = 250
    _, base = _mask_for(raw)

    tampered = {k: v.clone() for k, v in raw.items()}
    for key in ("high", "low", "close"):
        tampered[key][:, cut:] *= 3.0
    _, after = _mask_for(tampered)

    assert torch.equal(base[:, :cut], after[:, :cut])


def test_zero_return_samples_are_excluded():
    """收益恰好为 0 的样本必须被剔除——它们既没涨也没跌。

    这是引入中性带最直接的动因：`r > 0` 把它们一律算成「跌」，600028 的 M15 上
    有 16.1% 的样本属于此类，足以把整张校准表的 prob_up 拉低若干个百分点。
    """
    T = 300
    flat = torch.full((1, T), 50.0)
    raw = {"open": flat, "high": flat, "low": flat, "close": flat}
    _, mask = _mask_for(raw)
    assert not bool(mask.any()), "全程不动的序列不该有任何有效波动样本"


def test_quiet_half_is_filtered_more_than_active_half():
    """静盘段被剔除的比例应显著高于正常波动段。"""
    raw = _make_bars()
    _, mask = _mask_for(raw)
    T = mask.shape[1]
    w = int(getattr(ModelConfig, "FORECAST_ATR_WINDOW", 14))
    quiet = mask[0, w:T // 2].float().mean().item()
    active = mask[0, T // 2:-10].float().mean().item()
    assert quiet < active


def test_warmup_window_is_excluded():
    """前 window 根的 ATR 是补零算出来的，阈值不可信，必须整段排除。"""
    raw = _make_bars()
    _, mask = _mask_for(raw)
    w = int(getattr(ModelConfig, "FORECAST_ATR_WINDOW", 14))
    assert not bool(mask[:, :w].any())


# ── 校准表 ──────────────────────────────────────────────────────────────────

def test_calibration_without_mask_matches_legacy_shape():
    """不传掩码时每档 n_move 等于 n、move_rate 恒为 1，行为与改动前一致。"""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(600, generator=g)
    y = torch.randn(600, generator=g) * 0.01
    table = build_calibration_table(x, y, n_bins=10)
    assert table["move_rate"] == 1.0
    for b in table["bins"]:
        assert b["n_move"] == b["n"]
        assert b["move_rate"] == 1.0


def test_calibration_bins_split_on_all_samples():
    """分档边界取自全体样本：实时时因子值可能落在任何位置，边界必须覆盖完整取值域。"""
    g = torch.Generator().manual_seed(2)
    x = torch.randn(800, generator=g)
    y = torch.randn(800, generator=g) * 0.01
    mask = x > 0                       # 只保留一半、且是有偏的一半

    full = build_calibration_table(x, y, n_bins=10)
    masked = build_calibration_table(x, y, n_bins=10, mask=mask)

    assert masked["edges"] == full["edges"]
    assert masked["n_samples"] == full["n_samples"]
    assert masked["n_move"] == int(mask.sum())


def test_calibration_prob_up_uses_masked_samples_only():
    """prob_up 是条件概率，只能在掩码为真的样本上统计。"""
    x = torch.arange(400, dtype=torch.float32)
    # 掩码内全是正收益，掩码外全是负收益；若统计口径错了 prob_up 会被拉低
    y = torch.where(x % 2 == 0, torch.tensor(0.01), torch.tensor(-0.01))
    mask = x % 2 == 0

    table = build_calibration_table(x, y, n_bins=10, mask=mask)
    assert table["base_rate"] == pytest.approx(1.0)
    for b in table["bins"]:
        assert b["prob_up"] == pytest.approx(1.0)
        assert b["move_rate"] == pytest.approx(0.5, abs=0.05)
        assert b["n_move"] * 2 == pytest.approx(b["n"], abs=1)


def test_lookup_bin_backfills_legacy_table():
    """旧校准表没有 n_move / move_rate，查表时按「全部样本都算有效波动」补齐。"""
    legacy = {
        "edges": [0.0],
        "bins": [
            {"lo": -1.0, "hi": 0.0, "prob_up": 0.4, "n": 120, "mean_ret": -0.001},
            {"lo": 0.0, "hi": 1.0, "prob_up": 0.6, "n": 130, "mean_ret": 0.001},
        ],
    }
    b = lookup_bin(legacy, 0.5)
    assert b["prob_up"] == 0.6
    assert b["n_move"] == 130
    assert b["move_rate"] == 1.0


def test_lookup_bin_rejects_broken_table():
    assert lookup_bin({}, 0.1) is None
    assert lookup_bin({"edges": [0.0], "bins": []}, 0.1) is None
    assert lookup_bin({"edges": [0.0, 1.0], "bins": [{"prob_up": 0.5, "n": 9}]}, 0.1) is None


# ── 评分函数 ────────────────────────────────────────────────────────────────

def test_hit_rate_cuts_ignore_mask():
    """看涨/看跌的切点取自未过滤的因子分布，不随答案的筛选而变。

    掩码只收窄「统计对错的样本集合」。若切点也跟着掩码走，等于用答案的分布去
    定义问题，命中率会被系统性抬高；而且实时时并不知道未来会不会走出有效波动，
    跟着掩码走的切点根本没法照搬到实时端。
    """
    factor = torch.arange(400, dtype=torch.float32).unsqueeze(0)
    ret = torch.where(factor > 199.5, torch.tensor(0.01), torch.tensor(-0.01))
    mask = factor > 299.5      # 只留高分区，其收益全是正的

    hit, base, n = MT5Backtest._hit_rate(factor, ret, mask, coverage=0.3)
    # 切点仍取自全体（15%/85% 分位 ≈ 59.85 / 339.15），掩码把看跌区整段抹掉。
    # 看涨侧 60 个样本全对，但掩码后的样本本来就 100% 是涨的，无条件基准率
    # p_up = 1.0，缺口侧按基准率填 acc_dn = 0.0，平均恰好回到 0.5——「永远猜涨」
    # 拿不到任何分数。这正是基准率填充要保证的性质；若改回填固定 0.5，这里会
    # 变成 0.75，凭掩码的偏斜白拿 2.5 分。
    assert (hit, base) == (0.5, 0.5)
    assert n == 60                # 被基准率顶替的那一侧不计入表态样本数

    hit_all, base_all, n_all = MT5Backtest._hit_rate(factor, ret, coverage=0.3)
    assert base_all == 0.5
    assert hit_all == pytest.approx(1.0)
    assert n_all == 120           # 只对两端各 15% 表态，不是全部 400 根


def test_forecast_objective_accepts_mask():
    """掩码全 True 时评分必须与不传掩码完全一致。"""
    g = torch.Generator().manual_seed(3)
    factor = torch.randn(1, 500, generator=g)
    ret = factor * 0.01 + torch.randn(1, 500, generator=g) * 0.005
    full = torch.ones_like(ret, dtype=torch.bool)

    a = MT5Backtest._forecast_objective(factor, ret)
    b = MT5Backtest._forecast_objective(factor, ret, full)
    assert float(a) == pytest.approx(float(b))


def test_forecast_ic_uses_masked_samples():
    """掩码外的样本不得影响 IC。"""
    g = torch.Generator().manual_seed(4)
    factor = torch.randn(1, 600, generator=g)
    ret = factor * 0.01
    mask = torch.zeros_like(ret, dtype=torch.bool)
    mask[:, :300] = True

    poisoned = ret.clone()
    poisoned[:, 300:] *= -5.0      # 掩码外全部反号

    assert MT5Backtest._forecast_ic(factor, ret, mask) == pytest.approx(
        MT5Backtest._forecast_ic(factor, poisoned, mask)
    )


# ── 表态覆盖率（弃权）──────────────────────────────────────────────────────

def test_hit_rate_baseline_is_half_for_noiseless_imbalance():
    """无预测力的因子必须恰好落在 0.5，哪怕涨跌样本严重不平衡。

    这是评分公式 (hit - 0.5) * SCALE 成立的前提。旧的整体命中率口径在这里会给出
    0.62：六成样本是涨的，「永远猜涨」就有 62%，那是样本结构不是预测力。
    """
    g = torch.Generator().manual_seed(11)
    factor = torch.randn(1, 4000, generator=g)
    ret = torch.randn(1, 4000, generator=g) * 0.01 + 0.004   # 明显偏多
    assert float((ret > 0).float().mean()) > 0.6

    hit, base, _ = MT5Backtest._hit_rate(factor, ret, coverage=0.3)
    assert base == 0.5
    assert hit == pytest.approx(0.5, abs=0.05)


def test_hit_rate_perfect_factor_is_one():
    """因子就是答案本身时命中率必须是 1.0（评分项的上界可达）。"""
    g = torch.Generator().manual_seed(12)
    ret = torch.randn(1, 2000, generator=g) * 0.01
    hit, base, _ = MT5Backtest._hit_rate(ret.clone(), ret, coverage=0.3)
    assert (hit, base) == (pytest.approx(1.0), 0.5)


def test_hit_rate_degenerate_when_quantiles_collide():
    """因子取值大量重复导致两个分位点重合时不得给出分数。

    常数因子退回中位数切分后一侧为空，缺口侧按无条件基准率填充，命中率必须
    **恰好**回到 0.5、评分项恰好为 0——否则会拿另一侧的单向精确率当成命中率，
    凭样本涨跌比就能刷分。这里断言 hit_score 而不是返回值字面量：字面量里的
    表态样本数只是实现细节，恒等于 0 的那个分数才是这条约束的实质。
    """
    ret = torch.randn(1, 800, generator=torch.Generator().manual_seed(13)) * 0.01
    hit, base, _ = MT5Backtest._hit_rate(torch.zeros(1, 800), ret)
    # 容差留到 1e-7：基准率是 float32 上 800 个样本求均值，抵消后还剩约 7e-9 的
    # 舍入残差。乘上 _FORECAST_HIT_SCALE=10 仍是 1e-6 量级，对分数没有意义。
    assert hit - base == pytest.approx(0.0, abs=1e-7)

    # 单侧样本不足 _FORECAST_MIN_CALL_SAMPLES 也要拦
    short = torch.arange(60, dtype=torch.float32).unsqueeze(0)
    assert MT5Backtest._hit_rate(short, ret[:, :60], coverage=0.1)[2] == 0


def test_hit_rate_coverage_controls_call_count():
    """表态样本数应随 coverage 线性缩放，coverage=1 时对每根 bar 都表态。"""
    g = torch.Generator().manual_seed(14)
    factor = torch.randn(1, 2000, generator=g)
    ret = factor * 0.01 + torch.randn(1, 2000, generator=g) * 0.02

    for cov in (0.2, 0.4, 0.8):
        n = MT5Backtest._hit_rate(factor, ret, coverage=cov)[2]
        assert n == pytest.approx(2000 * cov, rel=0.02)
    assert MT5Backtest._hit_rate(factor, ret, coverage=1.0)[2] == 2000


def test_abstention_beats_full_coverage_when_signal_is_at_extremes():
    """信号只在两端时，弃权口径必须显著高于全覆盖口径。

    这正是改造的动因：中间那一大片样本的涨跌接近随机，硬表态只会稀释精度。
    """
    T = 3000
    g = torch.Generator().manual_seed(15)
    factor = torch.randn(1, T, generator=g)
    coin = torch.where(
        torch.rand(1, T, generator=g) > 0.5, torch.tensor(0.01), torch.tensor(-0.01)
    )
    # 只有 |factor| > 1.2 的样本方向跟着因子走，其余纯随机
    strong = factor.abs() > 1.2
    ret = torch.where(strong, torch.sign(factor) * 0.01, coin)

    narrow = MT5Backtest._hit_rate(factor, ret, coverage=0.2)[0]
    full = MT5Backtest._hit_rate(factor, ret, coverage=1.0)[0]
    assert narrow > full + 0.15
    assert narrow == pytest.approx(1.0, abs=0.02)


def test_calibration_edges_match_training_cuts():
    """校准表的 edge_lo/edge_hi 必须与训练侧切分同源，否则训练与上线口径不一致。"""
    g = torch.Generator().manual_seed(16)
    x = torch.randn(1500, generator=g)
    y = torch.randn(1500, generator=g) * 0.01

    table = build_calibration_table(x, y, n_bins=10, coverage=0.3)
    lo, hi = MT5Backtest._coverage_edges(x, 0.3)
    assert table["coverage"] == 0.3
    assert (table["edge_lo"], table["edge_hi"]) == (lo, hi)


def test_live_gate_is_exact_complement_of_training_cuts():
    """实时弃权判据必须恰好是训练侧两个掩码的补集，一个样本都不能错位。

    训练按 (f <= lo) 看跌、(f >= hi) 看涨；实时按 lo < v < hi 观望。两者必须严丝
    合缝——差一个等号就会出现「训练时计过分、上线却不开口」的样本。
    """
    g = torch.Generator().manual_seed(17)
    x = torch.randn(2000, generator=g)
    y = torch.randn(2000, generator=g) * 0.01
    table = build_calibration_table(x, y, n_bins=10, coverage=0.3)

    sel_dn, sel_up = MT5Backtest._coverage_cuts(x, 0.3)
    for i in range(0, 2000, 7):
        v = float(x[i])
        _, in_zone = _call_zone(table, v)
        assert in_zone == bool(sel_dn[i] or sel_up[i])


def test_live_gate_skipped_for_legacy_table():
    """旧校准表没有 edge_lo/edge_hi，闸门必须整个跳过，行为与改动前一致。"""
    cov, in_zone = _call_zone({"bins": [{"prob_up": 0.6, "n": 100}]}, 0.42)
    assert (cov, in_zone) == (None, True)


def test_coverage_one_never_abstains():
    """coverage=1 时弃权区为空，任何因子值都应表态。"""
    g = torch.Generator().manual_seed(18)
    x = torch.randn(1200, generator=g)
    y = torch.randn(1200, generator=g) * 0.01
    table = build_calibration_table(x, y, n_bins=10, coverage=1.0)

    assert table["edge_lo"] == table["edge_hi"]
    for v in (float(x.min()), 0.0, float(table["edge_lo"]), float(x.max())):
        assert _call_zone(table, v)[1] is True
