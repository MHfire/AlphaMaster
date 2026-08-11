"""
tests/unit/test_forecast_deadzone.py — 有效波动中性带

中性带回答的是「未来 H 根振幅太小的样本根本没有涨跌可言」。这些测试守住三条
底线：阈值必须因果（只用过去的 ATR）、关掉开关必须与引入中性带前完全等价、
以及被剔除的恰好是那些原地不动的样本——后者正是 prob_up 被系统性压低的根源。
"""
import pytest
import torch

from data_pipeline.data_manager import MT5DataManager
from model_core.backtest import MT5Backtest
from model_core.config import ModelConfig
from model_core.forecast_eval import build_calibration_table, lookup_bin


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

def test_hit_rate_threshold_ignores_mask():
    """看涨/看跌的中位数阈值取自未过滤的因子分布，不随答案的筛选而变。

    掩码只收窄「统计对错的样本集合」。若阈值也跟着掩码走，等于用答案的分布去
    定义问题，命中率会被系统性抬高。
    """
    factor = torch.arange(400, dtype=torch.float32).unsqueeze(0)
    ret = torch.where(factor > 199.5, torch.tensor(0.01), torch.tensor(-0.01))
    mask = factor > 299.5      # 只留高分区，其收益全是正的

    hit, base, n = MT5Backtest._hit_rate(factor, ret, mask)
    # 阈值仍是全体中位数 199.5，掩码内样本全部 pred_up=True 且 actual_up=True，
    # 没有跌样本，按实现应判定样本不足并返回 0
    assert base == 0.0 and n == 0

    hit_all, base_all, n_all = MT5Backtest._hit_rate(factor, ret)
    assert base_all == 0.5
    assert hit_all == pytest.approx(1.0)
    assert n_all == 400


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
