"""
单元测试：_build_walk_forward_folds（折内切分 + 双侧 purge）

2026-08-12 重写。旧实现（rolling window）有两个叠在一起的缺陷，本文件的重点就是
把它们钉死，防止再被改回去：

  1. gap 被静默吞成 0。旧代码先用 fold_size = T // n_folds 把 T 分完，再判
     total_required > T 并重算 gap，结果 gap 恒为 0，WF_GAP 从未生效。
  2. 第 k 折的 val 段恰好就是第 k+1 折的 train 段。实测 T=25600 时 4 折里有 3 折
     的 val 完全被其它折训练过，val_score 有 75% 是污染的。

核心不变量是「所有 train 区间的并集与所有 val 区间的并集互不相交」。gap 只是在
此基础上再挡住 target_ret 向前看 H 根造成的答案渗漏。
"""
import re
from pathlib import Path

import pytest

from model_core.config import ModelConfig
from model_core.engine import _WF_GAP_WARNED, _build_walk_forward_folds

# 生产上真实会遇到的 T（600028 四个周期的实际 bar 数）
REAL_T = [76800, 25600, 6400, 6066]


def _index_sets(folds: list[dict]) -> tuple[set[int], set[int]]:
    """折叠的 train 与 val 索引并集。"""
    train: set[int] = set()
    val: set[int] = set()
    for f in folds:
        train |= set(range(f["train_start"], f["train_end"]))
        val |= set(range(f["val_start"], f["val_end"]))
    return train, val


def _is_degenerate(folds: list[dict], T: int) -> bool:
    """退化单折：全量训练、无验证。train_end == T 是 train() 里 use_wf 的判据。"""
    return (
        len(folds) == 1
        and folds[0]["train_start"] == 0
        and folds[0]["train_end"] == T
        and folds[0]["val_start"] == 0
        and folds[0]["val_end"] == T
    )


class TestNoLeakage:
    """核心：train 与 val 不得有任何一根 bar 重叠。这是本次修复的全部意义。"""

    @pytest.mark.parametrize("T", REAL_T + [10000, 500, 200])
    def test_train_and_val_unions_disjoint(self, T):
        folds = _build_walk_forward_folds(T)
        train, val = _index_sets(folds)
        overlap = train & val
        assert not overlap, (
            f"T={T}: train 与 val 重叠 {len(overlap)} 根"
            f"（占 val 的 {len(overlap) / max(len(val), 1):.1%}）"
        )

    @pytest.mark.parametrize("T", REAL_T)
    def test_no_fold_val_trained_by_other_folds(self, T):
        """逐折检查：本折的 val 不能出现在任何其它折的 train 里。

        旧实现在这条上是 3/4 折 100% 失败——正是 val_score 失效的直接原因。
        """
        folds = _build_walk_forward_folds(T)
        for i, f in enumerate(folds):
            mine = set(range(f["val_start"], f["val_end"]))
            others: set[int] = set()
            for j, g in enumerate(folds):
                if i != j:
                    others |= set(range(g["train_start"], g["train_end"]))
            leaked = mine & others
            assert not leaked, (
                f"T={T} 第{i + 1}折: val 有 {len(leaked)}/{len(mine)} 根"
                f"被其它折当训练段用了"
            )

    @pytest.mark.parametrize("T", REAL_T + [10000, 500, 200])
    def test_purge_on_both_sides(self, T):
        """train→val 与 val→下一折 train 两侧都要留出 gap。

        后者是旧实现完全没考虑的一侧：target_ret 向前看 H 根，val 尾部样本的答案
        会落进下一折的训练段。
        """
        folds = _build_walk_forward_folds(T)
        for f in folds:
            assert f["val_start"] - f["train_end"] == f["gap"]
        for i in range(len(folds) - 1):
            actual = folds[i + 1]["train_start"] - folds[i]["val_end"]
            assert actual >= folds[i]["gap"], (
                f"T={T} 第{i + 1}折 val 与第{i + 2}折 train 之间只隔了 {actual} 根，"
                f"应 >= gap={folds[i]['gap']}"
            )

    @pytest.mark.parametrize("T", REAL_T)
    def test_purge_covers_target_horizon(self, T):
        """gap 必须够挡住 target_ret 的前视窗口，否则验证段答案落在训练段内。"""
        H = ModelConfig.TARGET_HORIZON
        for f in _build_walk_forward_folds(T):
            assert f["gap"] >= H, (
                f"T={T}: gap={f['gap']} < TARGET_HORIZON={H}，val 不再严格样本外"
            )


class TestGapNotSilentlySwallowed:
    """回归：gap 不得再被静默重算成 0。"""

    @pytest.mark.parametrize("T", REAL_T)
    def test_gap_equals_config_for_real_data(self, T):
        """真实数据量下 gap 必须原样等于 WF_GAP。

        旧实现在这四个 T 上全部得到 gap=0。
        """
        folds = _build_walk_forward_folds(T)
        for f in folds:
            assert f["gap"] == ModelConfig.WF_GAP, (
                f"T={T}: gap 被缩减为 {f['gap']}，应为 {ModelConfig.WF_GAP}"
            )

    @pytest.mark.parametrize("gap", [0, 1, 5, 20, 50])
    def test_requested_gap_preserved_when_data_sufficient(self, gap):
        """数据充足时请求多少 gap 就给多少，不做任何暗中折扣。"""
        T = 20000
        for f in _build_walk_forward_folds(T, gap=gap):
            assert f["gap"] == gap

    def test_gap_shrinks_stepwise_and_warns(self, capsys):
        """数据真的不够时允许缩减，但必须出声。静默缩减正是旧 bug 的藏身之处。"""
        _WF_GAP_WARNED.clear()
        folds = _build_walk_forward_folds(T=100, n_folds=4, gap=20)
        out = capsys.readouterr().out
        assert folds, "T=100 仍应切出折叠"
        assert folds[0]["gap"] < 20, "T=100 时 gap 应被缩减"
        assert folds[0]["gap"] > 0, "应先砍半而不是一步归零"
        assert "缩减" in out, f"gap 缩减必须打印告警，实际输出：{out!r}"

    def test_warns_loudly_when_gap_below_horizon(self, capsys):
        """缩到低于 TARGET_HORIZON 时要额外说明 val 已不严格样本外。"""
        _WF_GAP_WARNED.clear()
        folds = _build_walk_forward_folds(T=50, n_folds=4, gap=20)
        out = capsys.readouterr().out
        assert folds[0]["gap"] < ModelConfig.TARGET_HORIZON
        assert "不再严格样本外" in out, f"实际输出：{out!r}"

    def test_no_warning_when_gap_honoured(self, capsys):
        _WF_GAP_WARNED.clear()
        _build_walk_forward_folds(T=25600, n_folds=4, gap=20)
        assert "缩减" not in capsys.readouterr().out

    def test_disjoint_even_when_gap_forced_to_zero(self):
        """gap 被压到 0 时 purge 没了，但 train/val 仍必须互不相交。"""
        folds = _build_walk_forward_folds(T=50, n_folds=4, gap=20)
        train, val = _index_sets(folds)
        assert folds[0]["gap"] == 0
        assert not (train & val)


class TestInvariants:
    """跨方案都必须成立的结构性不变量。"""

    @pytest.mark.parametrize("T", REAL_T + [10000, 500, 200, 100, 50])
    def test_val_start_equals_train_end_plus_gap(self, T):
        """tests/property/test_prop_engine.py 的 Property 10 依赖这条。"""
        for i, f in enumerate(_build_walk_forward_folds(T)):
            assert f["val_start"] == f["train_end"] + f["gap"], f"T={T} 第{i + 1}折"

    @pytest.mark.parametrize("T", REAL_T + [10000, 500, 200, 100, 50, 20, 8])
    def test_within_bounds_and_ordered(self, T):
        folds = _build_walk_forward_folds(T)
        if _is_degenerate(folds, T):
            # 退化折刻意让 train 与 val 都覆盖 [0, T)，不适用先后顺序
            return
        for f in folds:
            assert 0 <= f["train_start"] < f["train_end"] <= T
            assert f["train_end"] <= f["val_start"] < f["val_end"] <= T

    @pytest.mark.parametrize("T", REAL_T + [10000, 500, 200])
    def test_folds_are_chronological(self, T):
        """折与折之间严格向后推进，不许交错。"""
        folds = _build_walk_forward_folds(T)
        for i in range(len(folds) - 1):
            assert folds[i]["val_end"] <= folds[i + 1]["train_start"]

    @pytest.mark.parametrize("T", REAL_T + [10000, 500, 200])
    def test_fold_count_matches_n_folds(self, T):
        """新语义：n_folds 就是折数本身（旧实现返回 n_folds-1 折）。"""
        for K in (2, 3, 4, 5):
            folds = _build_walk_forward_folds(T, n_folds=K)
            assert len(folds) == K, f"T={T}, n_folds={K} 得到 {len(folds)} 折"

    @pytest.mark.parametrize("T", REAL_T + [10000, 500])
    def test_folds_are_equal_sized(self, T):
        """各折等长，否则 train_score / val_score 的均值会被大折主导。"""
        folds = _build_walk_forward_folds(T)
        assert len({f["train_end"] - f["train_start"] for f in folds}) == 1
        assert len({f["val_end"] - f["val_start"] for f in folds}) == 1

    REQUIRED_KEYS = {"train_start", "train_end", "val_start", "val_end", "gap"}

    @pytest.mark.parametrize("T", [25600, 8])
    def test_required_keys_present(self, T):
        for i, f in enumerate(_build_walk_forward_folds(T)):
            assert not self.REQUIRED_KEYS - set(f.keys()), f"第{i + 1}折缺键"


class TestConfigDefaults:
    """折数 / gap / 训练占比的单一真源是 ModelConfig。"""

    def test_defaults_read_from_config(self):
        folds = _build_walk_forward_folds(25600)
        assert len(folds) == ModelConfig.WF_N_FOLDS
        assert folds[0]["gap"] == ModelConfig.WF_GAP

    def test_train_ratio_controls_split(self):
        T = 25600
        lo = _build_walk_forward_folds(T, train_ratio=0.5)[0]
        hi = _build_walk_forward_folds(T, train_ratio=0.9)[0]
        lo_train = lo["train_end"] - lo["train_start"]
        lo_val = lo["val_end"] - lo["val_start"]
        hi_train = hi["train_end"] - hi["train_start"]
        hi_val = hi["val_end"] - hi["val_start"]
        assert lo_train < hi_train
        assert lo_val > hi_val
        assert abs(lo_train - lo_val) <= 2, "ratio=0.5 时训练段与验证段应基本等长"

    @pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.5])
    def test_invalid_ratio_degenerates(self, ratio):
        T = 25600
        assert _is_degenerate(_build_walk_forward_folds(T, train_ratio=ratio), T)

    @pytest.mark.parametrize("K", [0, 1, -3])
    def test_fold_count_below_two_degenerates(self, K):
        T = 25600
        assert _is_degenerate(_build_walk_forward_folds(T, n_folds=K), T)


class TestDegenerateCase:
    """数据短到切不出验证段时退化为单折（全量训练、无验证）。"""

    def test_returns_single_full_range_fold(self):
        T = 8
        folds = _build_walk_forward_folds(T, n_folds=4, gap=20)
        assert _is_degenerate(folds, T)
        assert folds[0]["gap"] == 0

    def test_degenerate_shape_matches_use_wf_probe(self):
        """train() 用 train_start==0 and train_end==T 判断是否退化，别改这个形状。"""
        T = 8
        f = _build_walk_forward_folds(T)[0]
        assert f["train_start"] == 0 and f["train_end"] == T

    def test_smallest_T_that_still_splits(self):
        """切分下界由「验证段至少 2 根」决定。

        ratio=0.75 时需 slice >= 8 才有 val_len >= 2，而 slice = (T-2*K*gap)//K，
        所以 gap=0、K=4 的下界是 T=20（slice=5, train=3, val=2）；T=19 时 slice=4
        只能给出 val_len=1，退化。
        """
        assert _is_degenerate(_build_walk_forward_folds(19, n_folds=4, gap=0), 19)
        folds = _build_walk_forward_folds(20, n_folds=4, gap=0)
        assert len(folds) == 4
        train, val = _index_sets(folds)
        assert not (train & val)


class TestLayoutLock:
    """锁定 600028 M15 的实际布局，防止将来又被改回重叠口径。"""

    EXPECTED_M15 = [
        (0, 4770, 4790, 6380),
        (6400, 11170, 11190, 12780),
        (12800, 17570, 17590, 19180),
        (19200, 23970, 23990, 25580),
    ]

    def test_m15_layout(self):
        folds = _build_walk_forward_folds(
            25600, n_folds=4, gap=20, train_ratio=0.75
        )
        actual = [
            (f["train_start"], f["train_end"], f["val_start"], f["val_end"])
            for f in folds
        ]
        assert actual == self.EXPECTED_M15

    def test_m15_val_sample_count(self):
        """校准表的样本量。旧口径给 20480 根但 75% 是污染的。"""
        folds = _build_walk_forward_folds(25600, n_folds=4, gap=20)
        _, val = _index_sets(folds)
        assert len(val) == 6360


class TestCrossModuleConsistency:
    """训练端、体检端、验收端必须切出同一批 bar。"""

    @pytest.mark.parametrize("T", REAL_T)
    def test_forecast_eval_matches_engine(self, T):
        from model_core.forecast_eval import _val_slices

        gap = ModelConfig.WF_GAP
        K = ModelConfig.WF_N_FOLDS
        folds, slices = _val_slices(T, K, gap)
        assert folds == _build_walk_forward_folds(T, n_folds=K, gap=gap)
        assert slices == [(f["val_start"], f["val_end"]) for f in folds]

    def test_verify_all_strategies_has_no_private_copy(self):
        """verify_all_strategies 曾另抄一份没有 gap 的折叠实现，不许再复活。

        用源码检查而不是 import：该模块顶层依赖 MT5 fetcher，测试环境未必装得上。
        """
        src = Path(__file__).resolve().parents[2] / "verify_all_strategies.py"
        text = src.read_text(encoding="utf-8")
        assert "from model_core.engine import _build_walk_forward_folds" in text
        assert not re.search(r"fold_size\s*=\s*T\s*//", text), (
            "verify_all_strategies.py 又出现了自己算 fold_size 的代码"
        )
