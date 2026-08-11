"""
单元测试：EMA 算子（EMA_5 / EMA_20）的因果卷积实现

`model_core.ops._ema_simple` 由逐时间步递推改为因果卷积后，本文件以递推版本
作为基准 oracle，验证改动没有破坏语义：

- 数值一致性：与递推的相对误差 < 1e-5（实测最大 1.2e-6）
- 形状契约：输出 [N, T] 与输入一致（R2.8）
- 因果性：out[:, :t] 不受 x[:, t:] 影响——算子库最核心的不变量
- 恒正传播：全正输入 → 全正输出，支撑 vm.INFECTED_PROPAGATING_OPS 的分类
- 常数输入 → 常数输出
- 边界值（全零、极大值）无 NaN / Inf

覆盖的 T 取值刻意跨过卷积窗口边界（EMA_5 → w=35，EMA_20 → w=139），
确保短序列与长序列走的是同一条路径（不存在 train-serve skew）。
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
from model_core.ops import OPS_CONFIG, _ema_simple

# ── 常量 ────────────────────────────────────────────────────────────────────────
SPANS = [5, 20]
# 刻意包含 w 边界（35 / 139）两侧与极短序列
LENGTHS = [1, 2, 3, 7, 34, 35, 36, 138, 139, 140, 800, 3000]
BATCHES = [1, 3]

REL_TOL = 1e-5


# ── 基准实现：逐时间步递推（改造前的原实现）─────────────────────────────────────
def ema_recurrence(x: torch.Tensor, span: int) -> torch.Tensor:
    """out[0] = x[0]；out[t] = alpha*x[t] + (1-alpha)*out[t-1]。"""
    alpha = 2.0 / (span + 1.0)
    out = torch.zeros_like(x)
    out[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        out[:, t] = alpha * x[:, t] + (1 - alpha) * out[:, t - 1]
    return out


def rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    """按参考值幅度归一的最大相对误差。"""
    scale = max(ref.abs().max().item(), 1e-9)
    return (got - ref).abs().max().item() / scale


def rand_input(n: int, t: int, seed: int = 42) -> torch.Tensor:
    """价格量级的随机输入（均值 100，标准差 10）。"""
    torch.manual_seed(seed)
    return torch.randn(n, t) * 10.0 + 100.0


# ── 1. 数值一致性 ───────────────────────────────────────────────────────────────
class TestNumericalEquivalence:
    @pytest.mark.parametrize("span", SPANS)
    @pytest.mark.parametrize("n", BATCHES)
    @pytest.mark.parametrize("t", LENGTHS)
    def test_matches_recurrence(self, t, n, span):
        """卷积实现与逐时间步递推的相对误差 < 1e-5。"""
        x = rand_input(n, t)
        err = rel_err(_ema_simple(x, span), ema_recurrence(x, span))
        assert err < REL_TOL, (
            f"T={t} N={n} span={span} 相对误差 {err:.3e} 超过 {REL_TOL:.0e}"
        )

    @pytest.mark.parametrize("span", SPANS)
    def test_no_branch_on_length(self, span):
        """短序列与长序列走同一条路径：长序列的前缀结果与单独跑该前缀一致。

        改造前 features.py 式的 `if T < 2*w_full` 分叉会让这两者走不同算法，
        本测试即是对该类分叉的回归防护。
        """
        long_x = rand_input(2, 3000)
        short_t = 50
        # 前缀单独计算 vs 长序列取前缀：因果性保证两者应当相等
        got_short = _ema_simple(long_x[:, :short_t].contiguous(), span)
        got_prefix = _ema_simple(long_x, span)[:, :short_t]
        assert rel_err(got_short, got_prefix) < REL_TOL

    @pytest.mark.parametrize("span", SPANS)
    def test_first_element_equals_input(self, span):
        """初始条件 out[0] == x[0]（首值填充要复现递推的起点）。"""
        x = rand_input(3, 500)
        out = _ema_simple(x, span)
        assert torch.allclose(out[:, 0], x[:, 0], rtol=1e-5, atol=1e-4)


# ── 2. 形状契约 ─────────────────────────────────────────────────────────────────
class TestShapeContract:
    @pytest.mark.parametrize("span", SPANS)
    @pytest.mark.parametrize("n", BATCHES)
    @pytest.mark.parametrize("t", LENGTHS)
    def test_output_shape(self, t, n, span):
        """输入 [N, T] → 输出 [N, T]（R2.8）。"""
        x = rand_input(n, t)
        assert _ema_simple(x, span).shape == (n, t)

    @pytest.mark.parametrize("span", SPANS)
    def test_dtype_preserved(self, span):
        x = rand_input(2, 200)
        assert _ema_simple(x, span).dtype == x.dtype

    @pytest.mark.parametrize("span", SPANS)
    def test_registered_ops_shape(self, span):
        """经 OPS_CONFIG 中的 lambda 调用同样满足形状契约。"""
        name = f"EMA_{span}"
        entry = [e for e in OPS_CONFIG if e[0] == name]
        assert len(entry) == 1, f"{name} 应在 OPS_CONFIG 中恰好注册一次"
        _n, transform, arity = entry[0]
        assert arity == 1
        x = rand_input(3, 300)
        assert transform(x).shape == x.shape


# ── 3. 因果性（最核心的不变量）──────────────────────────────────────────────────
class TestCausality:
    @pytest.mark.parametrize("span", SPANS)
    def test_future_does_not_leak(self, span):
        """篡改 x[:, cut:] 不得改变 out[:, :cut]。"""
        x = rand_input(2, 1000)
        cut = 400
        x2 = x.clone()
        x2[:, cut:] = 999.0                      # 未来段替换成极端值
        out1 = _ema_simple(x, span)[:, :cut]
        out2 = _ema_simple(x2, span)[:, :cut]
        assert torch.equal(out1, out2), f"span={span} 存在未来信息泄漏"

    @pytest.mark.parametrize("span", SPANS)
    def test_impulse_response_is_causal(self, span):
        """脉冲响应：t0 处的冲激不得在 t < t0 产生任何响应。"""
        x = torch.zeros(1, 500)
        t0 = 200
        x[0, t0] = 1.0
        out = _ema_simple(x, span)
        assert torch.all(out[0, :t0] == 0.0), f"span={span} 冲激泄漏到过去"
        assert out[0, t0] > 0.0


# ── 4. 值域与传播性质 ───────────────────────────────────────────────────────────
class TestValueProperties:
    @pytest.mark.parametrize("span", SPANS)
    def test_positive_input_stays_positive(self, span):
        """全正输入 → 全正输出。

        vm.INFECTED_PROPAGATING_OPS 把 EMA_5/EMA_20 归为「恒正传播」算子，
        依据是 EMA 为正权重加权平均；卷积实现必须保持这一性质。
        """
        x = rand_input(3, 800).abs() + 1.0
        assert torch.all(_ema_simple(x, span) > 0.0)

    @pytest.mark.parametrize("span", SPANS)
    def test_constant_input_stays_constant(self, span):
        """常数输入 → 同值常数输出。"""
        x = torch.full((2, 600), 7.5)
        out = _ema_simple(x, span)
        assert torch.allclose(out, x, rtol=1e-5, atol=1e-4)

    @pytest.mark.parametrize("span", SPANS)
    def test_bounded_by_input_range(self, span):
        """加权平均不会超出输入的取值范围。"""
        x = rand_input(3, 900)
        out = _ema_simple(x, span)
        assert out.min().item() >= x.min().item() - 1e-3
        assert out.max().item() <= x.max().item() + 1e-3

    @pytest.mark.parametrize("span", SPANS)
    def test_longer_span_is_smoother(self, span):
        """span 越大越平滑：相邻差分的均方值应更小。"""
        x = rand_input(1, 2000)
        fast = _ema_simple(x, 5).diff(dim=1).pow(2).mean().item()
        slow = _ema_simple(x, 20).diff(dim=1).pow(2).mean().item()
        assert slow < fast


# ── 5. 边界与数值安全 ───────────────────────────────────────────────────────────
class TestNumericalSafety:
    @pytest.mark.parametrize("span", SPANS)
    @pytest.mark.parametrize(
        "x",
        [
            torch.zeros(2, 300),
            torch.full((2, 300), 1e8),
            torch.full((2, 300), -1e8),
        ],
        ids=["zeros", "huge_pos", "huge_neg"],
    )
    def test_no_nan_inf(self, x, span):
        out = _ema_simple(x, span)
        assert torch.isfinite(out).all(), f"span={span} 输出含 NaN/Inf"

    @pytest.mark.parametrize("span", SPANS)
    def test_single_bar(self, span):
        """T=1 时输出即输入。"""
        x = torch.tensor([[3.25]])
        assert torch.allclose(_ema_simple(x, span), x, rtol=1e-5, atol=1e-5)

    def test_span_one_is_identity(self):
        """span=1 → alpha=1，退化为恒等。"""
        x = rand_input(2, 100)
        assert torch.allclose(_ema_simple(x, 1), x)
