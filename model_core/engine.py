import copy
import heapq
import json
import math
import os
import pathlib
import random
import sys
import time

import torch

# ── 并行评估线程配置（必须在第一个张量操作前设置）──────────────────────────
# torch.set_num_interop_threads 一旦有任何张量 op 就锁定，所以紧跟 import torch。
# 策略：与 MT5_AlphaGPT 一致——保持 intra_threads=full cores，让 PyTorch 内部
# 多线程处理大张量；同时开 8 workers 并行评估不同公式。
# PyTorch 的 intra-op 线程在执行期间会释放 GIL，允许多个 worker 真正并行。
#
# 注意 os.cpu_count() 返回的是**逻辑处理器**数（超线程后的数量），不是物理核。
# 旧名 _PHYS_CORES 是误导：13490 上物理核 10、逻辑处理器 16，这里取到的是 16。
# 实测超订阅到逻辑处理器数是划算的（M15 主导算子 T=25600：10 线程 21.2ms、
# 16 线程 17.3ms），所以默认值维持不变。
_LOGICAL_CPUS = os.cpu_count() or 4
_EVAL_WORKERS = min(_LOGICAL_CPUS, 8)
try:
    torch.set_num_interop_threads(_EVAL_WORKERS)
except RuntimeError:
    pass  # 已被锁定

# 显式设了 OMP_NUM_THREADS 就不要覆盖它。旧代码无条件 set_num_threads，导致
# 用环境变量调线程数的尝试全部静默失效（设 OMP_NUM_THREADS=4 后
# torch.get_num_threads() 仍是 16），排查性能问题时极易被误导。
if not os.environ.get("OMP_NUM_THREADS"):
    torch.set_num_threads(_LOGICAL_CPUS)

import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm

from .config import ModelConfig
from .alphagpt import AlphaGPT, NewtonSchulzLowRankDecay, StableRankMonitor
from .vm import StackVM
from .backtest import MT5Backtest, estimate_periods_per_year
from .vocab import FORMULA_VOCAB, VOCAB_VERSION, VocabVersionMismatchError  # task 12.2

from utils.naming import (
    checkpoint_filename,
    export_filename,
    history_filename,
    strategy_filename,
)

# P3：冠军在场时间稳健性校验所需
try:
    from strategy_manager.signal import compute_target_positions_stateless
except ImportError:
    # 兼容无 strategy_manager 的测试环境
    def compute_target_positions_stateless(factors):  # type: ignore
        import torch as _torch
        return _torch.sign(_torch.tanh(factors))

try:
    from config import Config as _RootConfig
    _STRATEGY_FILE  = _RootConfig.STRATEGY_FILE
    _CHECKPOINT_DIR = pathlib.Path(getattr(_RootConfig, 'CHECKPOINT_DIR', 'checkpoints'))
except ImportError:
    _STRATEGY_FILE  = "best_mt5_strategy.json"
    _CHECKPOINT_DIR = pathlib.Path("checkpoints")


def score_provenance(engine) -> dict:
    """best_score 的出身：口径版本 + 训练段分数。

    有四处在写策略 JSON（engine._save_strategy_live、train_file、train_single、
    main），从前各写各的字段列表，加一个字段就得改四处、漏一处就得等到验收时
    才发现。这里统一出一份，四处都调它。

    - wf_scheme / forecast_score_version：best_score 只在同口径内可比，验收脚本
      靠这两个字段决定是拿它做对照还是跳过（缺失即为旧产物）。
    - train_score：冠军当选时的训练段分数。报告只覆盖验证段，两段的落差看不见，
      而这个落差本身就是「分数没在度量因子好坏」的证据，必须在产物里留档。
    """
    return {
        "wf_scheme": ModelConfig.WF_SCHEME,
        "forecast_score_version": (
            ModelConfig.FORECAST_SCORE_VERSION
            if ModelConfig.REWARD_MODE == "forecast" else None
        ),
        "train_score": getattr(engine, "_best_train_score", None),
    }


def _strategy_file_for_symbol(symbol: str | None, timeframe: str | None = None) -> str:
    """返回该品种 + 周期对应的策略文件路径。

    单品种训练时使用 strategies/best_{交易所前缀}{代码}_{周期}.json，
    多品种/未指定品种时回退到默认路径。
    """
    if symbol:
        return str(pathlib.Path("strategies") / strategy_filename(symbol, timeframe))
    return _STRATEGY_FILE


def _fallback_data_file_for_symbol(symbol: str) -> tuple[str | None, str | None]:
    """Read web_settings.json last_data_file when strategy JSON lacks data_file."""
    settings_path = pathlib.Path("web_settings.json")
    if not settings_path.exists():
        return None, None
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        last = str(settings.get("last_data_file") or "").strip()
    except (json.JSONDecodeError, OSError):
        return None, None
    if not last:
        return None, None
    p = pathlib.Path(last)
    if not p.exists():
        return None, None
    try:
        from data_pipeline.parquet_manager import inspect_parquet_file

        info = inspect_parquet_file(str(p.resolve()))
    except Exception:
        return str(p.resolve()), None
    if info.get("symbol") != symbol:
        return None, None
    return str(p.resolve()), info.get("timeframe")


# ─────────────────────────────────────────────────────────────────────────────
# Walk-Forward 折叠构建
# ─────────────────────────────────────────────────────────────────────────────

_WF_GAP_WARNED: set[tuple[int, int, int, int]] = set()


def _wf_degenerate_fold(T: int) -> list[dict]:
    """数据太短切不出验证段时的兜底：全量训练、无验证。

    train_end == T 是 train() 里 use_wf 的退化判据，改这里要同步那处。
    """
    return [{"train_start": 0, "train_end": T, "val_start": 0, "val_end": T, "gap": 0}]


def _wf_layout(T: int, n_folds: int, gap: int, train_ratio: float) -> list[dict]:
    """按「折内切分 + 双侧 purge」试算一种布局；切不出合法折时返回空列表。

    布局 [ train | gap | val | gap ] × n_folds，slice = (T - 2*K*gap) // K。
    先把 2*K 个 gap 从 T 里扣掉再分块，这是与旧实现的关键差别——旧实现从
    fold_size 的余量里挤 gap，而 fold_size = T // n_folds 已经把 T 分完了，
    于是 gap 必然被压成 0（详见 ModelConfig.WF_GAP 上方的说明）。
    """
    usable = T - 2 * n_folds * gap
    if usable < n_folds * 4:
        return []
    slice_len = usable // n_folds
    train_len = int(slice_len * train_ratio)
    val_len   = slice_len - train_len
    if train_len < 2 or val_len < 2:
        return []
    stride = slice_len + 2 * gap
    folds: list[dict] = []
    for k in range(n_folds):
        train_start = k * stride
        train_end   = train_start + train_len
        val_start   = train_end + gap
        val_end     = val_start + val_len
        if val_end > T:
            break
        folds.append({"train_start": train_start, "train_end": train_end,
                      "val_start": val_start, "val_end": val_end, "gap": gap})
    return folds


def _warn_gap_shrunk(T: int, n_folds: int, want: int, actual: int, horizon: int) -> None:
    """gap 被缩减时必须出声。静默缩减正是旧实现掩盖泄漏的方式。"""
    key = (T, n_folds, want, actual)
    if key in _WF_GAP_WARNED:
        return
    _WF_GAP_WARNED.add(key)
    msg = (f"[折叠] 数据不足，purge gap 由 {want} 缩减为 {actual}"
           f"（T={T}, 折数={n_folds}）")
    if actual < horizon:
        msg += (f"；已低于 TARGET_HORIZON={horizon}，验证段的答案会部分落在训练段内，"
                f"val_score 不再严格样本外")
    print(msg, flush=True)


def _build_walk_forward_folds(
    T: int,
    n_folds: int | None = None,
    gap: int | None = None,
    train_ratio: float | None = None,
) -> list[dict]:
    """构建 Walk-Forward 折叠：折内切分 + 双侧 purge。

    把 T 切成 n_folds 个等长块，块内前 train_ratio 训练、后段验证，训练与验证
    之间以及块与块之间都留 gap：

        [ train | gap | val | gap ][ train | gap | val | gap ] ...

    核心不变量是**所有 train 区间的并集与所有 val 区间的并集互不相交**。旧的
    rolling window 实现里，第 k 折的 val 段恰好就是第 k+1 折的 train 段，实测
    4 折中有 3 折的 val 完全被其它折训练过；reward 取 train 段、val_score 取 val
    段，两者算的却是同一批 bar，于是过拟合门控和校准表一起失效。

    两侧都留 gap 的原因见 ModelConfig.WF_GAP 上方说明：target_ret 向前看 H 根，
    train 尾部的答案会漏进 val，val 尾部的答案也会漏进下一折的 train。

    Args:
        T:           总 bar 数。
        n_folds:     折数，None 时取 ModelConfig.WF_N_FOLDS。注意新语义下它就是
                     折数本身，而旧实现返回 n_folds-1 折。
        gap:         purge gap，None 时取 ModelConfig.WF_GAP。
        train_ratio: 块内训练段占比，None 时取 ModelConfig.WF_TRAIN_RATIO。

    Returns:
        折叠列表，每项含 train_start / train_end / val_start / val_end / gap。
        数据短到切不出验证段时返回单折退化结果（全量训练、无验证）。
    """
    K     = int(n_folds if n_folds is not None else ModelConfig.WF_N_FOLDS)
    want  = int(gap if gap is not None else ModelConfig.WF_GAP)
    ratio = float(
        train_ratio if train_ratio is not None else ModelConfig.WF_TRAIN_RATIO
    )
    H = int(getattr(ModelConfig, "TARGET_HORIZON", 1))
    if K < 2 or want < 0 or not (0.0 < ratio < 1.0):
        return _wf_degenerate_fold(T)

    # gap 逐级缩减而不是一步归零：先砍半，再退到 H（刚好覆盖 target 重叠），
    # 最后才允许 0。dict.fromkeys 去重并保持降序。
    for g in dict.fromkeys([want, want // 2, min(H, want), 0]):
        folds = _wf_layout(T, K, g, ratio)
        if not folds:
            continue
        if g < want:
            _warn_gap_shrunk(T, K, want, g, H)
        return folds
    return _wf_degenerate_fold(T)


def _repetition_penalty(formula: list[int]) -> float:
    if not formula:
        return 0.0
    penalty, count = 0.0, 1
    for i in range(1, len(formula)):
        if formula[i] == formula[i - 1]:
            count += 1
            if count >= 2:
                penalty += 0.3
        else:
            count = 1
    return penalty


# ─────────────────────────────────────────────────────────────────────────────
# ConstrainedSampler — 保证 100% 合法公式
# ─────────────────────────────────────────────────────────────────────────────

class ConstrainedSampler:
    def __init__(self, vocab_size: int, feat_offset: int, arity_map: dict[int, int],
                 positive_only_ids: set[int] | None = None):
        self.vocab_size  = vocab_size
        self.feat_offset = feat_offset
        self.arity_map   = arity_map
        self.delta: dict[int, int] = {}
        for tid in range(vocab_size):
            if tid < feat_offset:
                self.delta[tid] = 1
            else:
                a = arity_map.get(tid, 1)
                self.delta[tid] = 1 - a
        # 恒正算子 token id 集合（用于算子链约束）
        self.positive_only_ids = positive_only_ids or set()
        # 构建感染传播/恢复算子 id 集合
        from .vm import INFECTED_PROPAGATING_OPS, SIGN_RESTORE_OPS
        from .ops import OPS_CONFIG as _ops
        self.infected_propagating_ids = set()
        self.sign_restore_ids = set()
        for i, cfg in enumerate(_ops):
            tid = i + feat_offset
            if cfg[0] in INFECTED_PROPAGATING_OPS:
                self.infected_propagating_ids.add(tid)
            if cfg[0] in SIGN_RESTORE_OPS:
                self.sign_restore_ids.add(tid)

    def valid_mask(self, stack_depth: int, step_idx: int,
                   total_steps: int, device: torch.device,
                   prev_token: int | None = None,
                   infected_chain_len: int = 0) -> torch.Tensor:
        remaining = total_steps - step_idx
        mask = torch.ones(self.vocab_size, dtype=torch.bool, device=device)
        for tid in range(self.vocab_size):
            d         = self.delta[tid]
            new_depth = stack_depth + d
            if new_depth < 1:
                mask[tid] = False;  continue
            min_future = new_depth + (remaining - 1) * (-2)
            max_future = new_depth + (remaining - 1) * 1
            if 1 < min_future or 1 > max_future:
                mask[tid] = False
            # ── 算子链约束（感染模型）──────────────────────────────
            # 如果已感染且感染链 >= 2，禁止再使用传播算子
            # （允许恢复算子和非传播算子如 ADD/SUB/MUL）
            if infected_chain_len >= 2 and tid in self.infected_propagating_ids:
                mask[tid] = False
            # 如果已感染且感染链 >= 3，禁止所有算子（强制恢复或结束）
            # 实际上不禁止恢复算子，只禁止传播和恒正算子
            if infected_chain_len >= 3:
                if tid in self.infected_propagating_ids or tid in self.positive_only_ids:
                    mask[tid] = False
        if not mask.any():
            for tid in range(self.vocab_size):
                if stack_depth + self.delta[tid] >= 1:
                    mask[tid] = True
        return mask

    def apply_mask_to_logits(self, logits: torch.Tensor, stack_depths: list[int],
                              step_idx: int, total_steps: int,
                              prev_tokens: list[int | None] | None = None,
                              infected_chain_lens: list[int] | None = None) -> torch.Tensor:
        masked = logits.clone()
        device = logits.device
        for b, depth in enumerate(stack_depths):
            prev_t = prev_tokens[b] if prev_tokens else None
            icl = infected_chain_lens[b] if infected_chain_lens else 0
            vmask = self.valid_mask(depth, step_idx, total_steps, device,
                                    prev_token=prev_t, infected_chain_len=icl)
            masked[b][~vmask] = -1e9
        return masked

    def update_infection(self, token: int, infected_chain_len: int) -> int:
        """更新感染链长度，返回新的感染链长度。"""
        if token in self.positive_only_ids:
            return infected_chain_len + 1
        elif token in self.sign_restore_ids:
            return 0
        elif token in self.infected_propagating_ids:
            if infected_chain_len > 0:
                return infected_chain_len + 1
            return 0
        return infected_chain_len  # 非传播/非恢复算子，不改变状态


# ─────────────────────────────────────────────────────────────────────────────
# AlphaEngine — __init__ 与静态辅助方法
# ─────────────────────────────────────────────────────────────────────────────

class AlphaEngine:
    def __init__(self, data_manager=None, use_lord_regularization=True,
                 lord_decay_rate=1e-3, lord_num_iterations=5,
                 n_folds: int | None = None,
                 target_symbol: str | None = None):
        self.data_manager  = data_manager
        # None 时读配置：折数的单一真源是 ModelConfig.WF_N_FOLDS，避免各入口
        # 各写一个默认值（旧代码这里是 5，verify_all_strategies 里却是 4）。
        self.n_folds       = int(
            n_folds if n_folds is not None else ModelConfig.WF_N_FOLDS
        )
        self.target_symbol = target_symbol   # None = 多品种模式，str = 单品种模式
        # 产物命名需要周期；由训练入口在构造后写入（未知时退化为不含周期的命名）
        self.timeframe: str | None = None
        self.model   = AlphaGPT().to(ModelConfig.DEVICE)
        self.opt     = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        self.use_lord = use_lord_regularization
        if self.use_lord:
            self.lord_opt = NewtonSchulzLowRankDecay(
                self.model.named_parameters(),
                decay_rate=lord_decay_rate,
                num_iterations=lord_num_iterations,
                target_keywords=["attention", "qk_norm"],
            )
            self.rank_monitor = StableRankMonitor(
                self.model, target_keywords=["in_proj", "out_proj", "qk_norm"]
            )
        else:
            self.lord_opt = None
            self.rank_monitor = None

        self.vm = StackVM()
        self.bt = MT5Backtest()

        from .vocab import FORMULA_VOCAB as _v
        self.sampler = ConstrainedSampler(
            vocab_size=_v.size, feat_offset=_v.operator_offset,
            arity_map=self.vm.arity_map,
            positive_only_ids=self.vm.positive_only_ids
        )

        self.best_score   = -float('inf')
        self.best_formula = None
        # 冠军当选时的训练段分数。只用于验收对照：forecast 模式下训练段分数常年
        # 为负而验证段上了 1.4，这个落差本身就是「分数没在度量因子好坏」的证据，
        # 但报告里看不见训练段，必须在这里留档。
        self._best_train_score: float | None = None
        self._best_snapshot: dict | None = None
        # 「因子值 → 上涨概率」映射表，训练末尾用验证段样本生成一次
        self.calibration: dict | None = None

        self.training_history = {
            'step': [], 'avg_reward': [], 'best_score': [], 'val_score': [], 'stable_rank': []
        }
        self._restart_count      = 0
        self.factor_pool: list[tuple[float, int, torch.Tensor]] = []
        self._factor_pool_counter = 0

        # Elite Replay pool: (val_score, counter, formula_tokens, birth_step)
        self._elite_pool: list[tuple[float, int, list[int], int]] = []
        self._elite_counter = 0

        # 自适应噪声：记录 best 刷新步数
        self._best_update_step = 0
        self._stagnation_steps = 0

        # Fix 3: EMA reward baseline
        self._reward_ema: float | None = None
        self._reward_ema_step: int = 0

        # ── 并行评估线程池（CPU 利用率优化）──────────────────────────────
        self._eval_pool = None
        self._eval_workers = 1
        if ModelConfig.PARALLEL_EVAL:
            self._init_parallel_eval()

    # ── 并行评估初始化 ──────────────────────────────────────────────────────

    def _init_parallel_eval(self):
        """初始化 ThreadPoolExecutor 用于并行公式评估。

        PyTorch CPU 算子会释放 GIL，多个 worker 线程可以真正并行执行
        vm.execute / bt.evaluate_fold 等纯张量计算。

        线程配置（与 MT5_AlphaGPT 一致）：
        - intra_threads = logical_cpus（保持满，让大张量操作快）
        - inter_threads = workers（允许多 worker 并行调度）
        PyTorch 的 intra-op 线程池会自适应负载，不会真的 8×8=64 全跑满。
        """
        from concurrent.futures import ThreadPoolExecutor

        cpus = _LOGICAL_CPUS
        workers = ModelConfig.EVAL_WORKERS
        if workers <= 0:
            workers = min(cpus, 8)
        intra = ModelConfig.EVAL_INTRA_THREADS
        if intra <= 0:
            intra = cpus  # 保持满线程
        # 线程已在模块 import 时设置，这里只确认
        try:
            torch.set_num_threads(intra)
        except RuntimeError:
            pass

        self._eval_workers = workers
        self._eval_pool = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="alpha-eval",
        )
        print(f"[ParallelEval] workers={workers} intra_threads={intra} "
              f"(logical_cpus={cpus})  pool={'ON' if workers > 1 else 'OFF'}",
              flush=True)

    # ── 单条公式评估任务（线程安全）───────────────────────────────────────

    def _eval_formula_task(
        self,
        idx: int,
        fml: list[int],
        feat: torch.Tensor,
        t_ret: torch.Tensor,
        folds: list[dict],
        use_wf: bool,
        factor_pool_snapshot: list,
        t_mask: torch.Tensor | None = None,
    ) -> dict:
        """评估单条公式（线程安全，可被多个 worker 并发调用）。

        所有共享对象（self.vm, self.bt）在评估路径上都是只读的；
        factor_pool 通过 snapshot 传入只读快照。

        t_mask 为 forecast 模式的有效波动掩码，与 t_ret 同形状；None 表示不启用。
        """
        try:
            with torch.no_grad():
                res = self.vm.execute(fml, feat)

            if res is None:
                return {'idx': idx, 'status': 'none', 'reward': -5.0,
                        'val_score': -5.0, 'fml': fml}
            if res.std() < 1e-4:
                return {'idx': idx, 'status': 'const', 'reward': -2.0,
                        'val_score': -2.0, 'fml': fml}

            with torch.no_grad():
                if use_wf:
                    fold_tr, fold_vl, fold_ic = [], [], []
                    for fold in folds:
                        tr_sc, vl_sc = self.bt.evaluate_fold(
                            res, t_ret,
                            fold["train_start"], fold["train_end"],
                            fold["val_start"],   fold["val_end"],
                            t_mask,
                        )
                        ic_m, _ = AlphaEngine._ic_pair(
                            res[:, fold["train_start"]:fold["train_end"]],
                            t_ret[:, fold["train_start"]:fold["train_end"]],
                            None if t_mask is None
                            else t_mask[:, fold["train_start"]:fold["train_end"]],
                        )
                        tr_adj = AlphaEngine._maybe_ic_gate(tr_sc, ic_m)
                        fold_tr.append(ModelConfig.REWARD_ALPHA * tr_adj)
                        ic_v, _ = AlphaEngine._ic_pair(
                            res[:, fold["val_start"]:fold["val_end"]],
                            t_ret[:, fold["val_start"]:fold["val_end"]],
                            None if t_mask is None
                            else t_mask[:, fold["val_start"]:fold["val_end"]],
                        )
                        vl_adj = AlphaEngine._maybe_ic_gate(vl_sc, ic_v)
                        fold_vl.append(vl_adj)
                        fold_ic.append(ic_m.item())
                    train_score = torch.stack(fold_tr).mean()
                    val_score = torch.stack(fold_vl).mean()
                    ic_i = sum(fold_ic) / len(fold_ic)
                else:
                    T_total = res.shape[1]
                    split_pt = max(int(T_total * 0.8), T_total - 100)
                    train_score, _ = self.bt.evaluate(res, {}, t_ret, t_mask)
                    ic_m0, _ = AlphaEngine._ic_pair(res, t_ret, t_mask)
                    train_score = AlphaEngine._maybe_ic_gate(
                        ModelConfig.REWARD_ALPHA * train_score, ic_m0
                    )
                    if split_pt < T_total - 1:
                        vl_sc, _ = self.bt.evaluate_fold(
                            res, t_ret, 0, split_pt, split_pt, T_total, t_mask,
                        )
                        ic_v0, _ = AlphaEngine._ic_pair(
                            res[:, split_pt:], t_ret[:, split_pt:],
                            None if t_mask is None else t_mask[:, split_pt:],
                        )
                        val_score = AlphaEngine._maybe_ic_gate(vl_sc, ic_v0)
                    else:
                        val_score = train_score
                    ic_i = ic_m0.item()
                ic_full, ic_stab_full = AlphaEngine._ic_pair(res, t_ret, t_mask)

            # 惩罚（纯函数，线程安全）
            reward = train_score
            val_score_out = val_score

            # 重复惩罚
            rp = _repetition_penalty(fml)
            if rp > 0:
                reward = reward - rp
                val_score_out = val_score_out - rp

            # 相关性惩罚（用 step 起始快照）
            if use_wf:
                _corr_slice = (folds[0]["train_start"], folds[0]["train_end"])
            else:
                _corr_slice = (0, max(int(res.shape[1] * 0.8), res.shape[1] - 100))
            reward = self._apply_corr_penalty(reward, res, _corr_slice)
            val_score_out = self._apply_corr_penalty(val_score_out, res, _corr_slice)

            return {
                'idx': idx, 'status': 'ok',
                'reward': reward.item() if isinstance(reward, torch.Tensor) else float(reward),
                'val_score': val_score_out.item() if isinstance(val_score_out, torch.Tensor) else float(val_score_out),
                'ic_full': ic_full.item(), 'ic_stab': ic_stab_full.item(),
                'ic_i': ic_i, 'res': res, 'fml': fml,
            }
        except Exception as e:
            return {'idx': idx, 'status': 'error', 'reward': -5.0,
                    'val_score': -5.0, 'fml': fml,
                    'error': f'{type(e).__name__}: {e}'}

    # ── IC computation ────────────────────────────────────────────────────────

    @staticmethod
    def _check_factor_health(res: torch.Tensor) -> tuple[bool, str, str]:
        """冠军候选的健康度门控。

        交易模式看仓位暴露度：把因子过一遍中性带后如果几乎不持仓，说明信号
        再准也无从获利。预测模式没有仓位概念，改看因子分布本身有没有区分度——
        近似常数、或绝大多数取值挤在一点上的因子，即使 IC 侥幸为正也无法
        分出「哪些时刻更可能涨」，做不出分层和概率校准。

        Returns:
            (是否通过, 用于日志的指标描述, 未通过原因的短标签)
        """
        if ModelConfig.REWARD_MODE != "forecast":
            exposure = compute_target_positions_stateless(res).abs().mean().item()
            detail = f"暴露度={exposure:.1%}"
            if exposure < 0.05:
                return False, detail, "稀疏跳过"
            return True, detail, ""

        flat = res.flatten().float()
        std = flat.std().item()
        if std < ModelConfig.FORECAST_MIN_FACTOR_STD:
            return False, f"标准差={std:.2e}", "因子近似常数跳过"

        # 分位差过窄 = 取值挤在一点上，分十档时档位边界重合，分层与概率校准失效。
        q = torch.quantile(
            flat, torch.tensor([0.1, 0.9], dtype=flat.dtype, device=flat.device)
        )
        spread = (q[1] - q[0]).item() / (std + 1e-12)
        detail = f"P10-P90/标准差={spread:.2f}"
        if spread < ModelConfig.FORECAST_MIN_FACTOR_SPREAD:
            return False, detail, "因子区分度不足跳过"
        return True, detail, ""

    def _check_regime_robustness(
        self,
        res:    torch.Tensor,
        t_ret:  torch.Tensor,
        t_mask: torch.Tensor | None,
        folds:  list[dict],
    ) -> tuple[bool, str]:
        """冠军准入：因子不得在任何一种行情状态里跌破掷硬币。

        为什么放在这里而不是写进奖励：改完评分之后目标函数只剩两个纯时序项
        （0.30*ic + 0.40*hit），而验收脚本查的是 regime 稳健性、分档单调性、
        两侧均衡。两边度量的东西不一样，中间若没有反馈通路，就会一路跑到 9000
        步才发现产出全部不达标。这道门控把验收脚本里**唯一真正有区分度**的那条
        判据前移到冠军准入：实测五轮里精准拦下 16:19（下跌段 48.69%）与 16:43
        （49.31%），放过 16:04 / 16:15 / 16:27。

        判据只用 balanced，不用 regime IC：单组 n_move 只有 237~509，按 H 折算
        后噪声地板是 0.28~0.41，而任何真实因子的单段 IC 都在 0.07~0.34——实测
        5 轮 × 6 组共 30 个组合里 IC 能过地板的只有 3 个，拿它当判据等于全拒。

        注意这里的 balanced 是**全覆盖、以各组自身中位数为阈值**的平衡准确率
        （见 forecast_eval._group_stats），回答的是「因子在这个行情状态里排序
        方向对不对」，与弃权口径的 hit_score 不是一回事，两者不重复。

        只拦冠军，不拦精英池：_update_elite_pool 在准入判定之外，探索仍然自由。
        这道门保护的是要交付的产物（策略 JSON 与校准表）。

        Returns:
            (是否通过, 用于日志的简述)。缺数据或样本不足以判定时一律放行。
        """
        if ModelConfig.REWARD_MODE != "forecast":
            return True, ""

        raw = getattr(self.data_manager, "raw_dict", None)
        opens = None if raw is None else raw.get("open")
        if opens is None or opens.shape != res.shape:
            return True, ""

        from .forecast_eval import _regime_stats, _vol_regime_stats, _atr_pct

        H = int(ModelConfig.TARGET_HORIZON)
        slices = [(f["val_start"], f["val_end"]) for f in folds]
        if not slices:
            return True, ""

        # trail / regime_thr 的构造必须与报告端第 728-735 行逐字一致，否则训练期
        # 拦下的和验收时判掉的不是同一批 bar。
        W = max(20, H * 4)
        worst_name, worst_val = "", 1.0
        for n in range(res.shape[0]):
            log_open = torch.log(opens[n].clamp(min=1e-9))
            trail = torch.zeros_like(log_open)
            if log_open.numel() > W:
                trail[W:] = log_open[W:] - log_open[:-W]

            f_val = torch.cat([res[n, lo:hi] for lo, hi in slices])
            r_val = torch.cat([t_ret[n, lo:hi] for lo, hi in slices])
            trail_val = torch.cat([trail[lo:hi] for lo, hi in slices])
            m_val = (
                None if t_mask is None
                else torch.cat([t_mask[n, lo:hi] for lo, hi in slices]).bool()
            )
            regime_thr = float(trail_val.abs().quantile(0.5).item())

            groups = _regime_stats(f_val, r_val, trail_val, regime_thr, m_val)

            atr = None
            if all(k in raw for k in ("high", "low", "close")):
                try:
                    atr = _atr_pct({
                        "close": raw["close"][n].unsqueeze(0).float(),
                        "high":  raw["high"][n].unsqueeze(0).float(),
                        "low":   raw["low"][n].unsqueeze(0).float(),
                    })
                except (KeyError, IndexError, TypeError, AttributeError):
                    atr = None
            if atr is not None and atr.numel() == log_open.numel():
                atr_val = torch.cat([atr[lo:hi] for lo, hi in slices])
                groups = groups + _vol_regime_stats(f_val, r_val, atr_val, m_val)

            for g in groups:
                bal = g.get("balanced")
                # balanced 为 None：该组 n_move < MIN_BIN_SAMPLES 或单侧为空，
                # 属于「无法判定」，不能当成不达标。
                if bal is None:
                    continue
                if bal < worst_val:
                    worst_val = float(bal)
                    worst_name = str(g.get("regime") or g.get("vol_regime") or "?")

        if worst_name and worst_val < 0.5:
            return False, f"{worst_name}段平衡命中={worst_val:.2%}"
        return True, (f"最弱分段={worst_name} {worst_val:.2%}" if worst_name else "")

    def _move_mask(self, t_ret: torch.Tensor) -> torch.Tensor | None:
        """取数据管理器上的有效波动掩码，仅 forecast 模式使用。

        交易模式返回 None：那里的目标是盈亏，小幅波动照样贡献真实损益，剔除
        反而失真。数据管理器没有 target_mask 属性时（旧的或测试用的假管理器）
        同样返回 None，退回未引入中性带前的行为。
        """
        if ModelConfig.REWARD_MODE != "forecast":
            return None
        mask = getattr(self.data_manager, "target_mask", None)
        if mask is None or tuple(mask.shape) != tuple(t_ret.shape):
            return None
        return mask.to(t_ret.device)

    @staticmethod
    def _ic_pair(factor: torch.Tensor, target_ret: torch.Tensor,
                 mask: torch.Tensor | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
        """按当前奖励模式取 (IC均值, IC稳定性)。

        forecast 模式用 MT5Backtest 里那套对齐正确、按时间分段的实现：
        _compute_ic 把 factor[t] 对到 target_ret[t+1]（错开一根），且稳定性是
        跨品种算的——单只股票训练时恒等于 ±3，没有信息量。交易模式沿用旧口径
        以免改变既有策略的评分。
        """
        if ModelConfig.REWARD_MODE == "forecast":
            from .backtest import MT5Backtest
            dev = factor.device
            return (
                torch.tensor(MT5Backtest._forecast_ic(factor, target_ret, mask),
                             dtype=torch.float32, device=dev),
                torch.tensor(
                    MT5Backtest._forecast_ic_stability(
                        factor, target_ret, mask=mask
                    ),
                    dtype=torch.float32, device=dev),
            )
        return AlphaEngine._compute_ic(factor, target_ret)

    @staticmethod
    def _compute_ic(factor: torch.Tensor, target_ret: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
        """时序 IC（每品种内部 factor[t] vs ret[t+1]）的均值与稳定性。

        对 5 品种宇宙，时序 IC 比横截面 IC 统计意义更强。
        """
        N, T = factor.shape
        if T < 2:
            z = torch.zeros(1, device=factor.device)
            return z, z

        ic_list = []
        for n in range(N):
            x  = factor[n, :-1]
            y  = target_ret[n, 1:]
            xm = x - x.mean()
            ym = y - y.mean()
            sx = (xm ** 2).mean().sqrt()
            sy = (ym ** 2).mean().sqrt()
            if sx < 1e-6 or sy < 1e-6:
                continue
            ic = (xm * ym).mean() / (sx * sy + 1e-8)
            ic_list.append(ic)

        if not ic_list:
            z = torch.zeros(1, device=factor.device)
            return z, z

        ic_tensor = torch.stack(ic_list)
        ic_mean   = ic_tensor.mean()
        ic_stab   = (ic_mean / (ic_tensor.std(unbiased=False) + 1e-6)
                     if ic_tensor.numel() >= 2
                     else torch.zeros(1, device=factor.device))
        return ic_mean, ic_stab

    # ── IC gate: direction-based, dimension-agnostic ──────────────────────────

    @staticmethod
    def _apply_ic_gate(reward: torch.Tensor, ic_mean) -> torch.Tensor:
        """IC 门控：用 IC 符号而非量值调整 reward，完全规避量纲问题。
        IC > thresh  → reward × IC_GATE_MULT  (正向预测，奖励)
        IC < -thresh → reward × IC_NEG_MULT   (反向预测，惩罚)
        |IC| ≤ thresh→ 不修改                  (噪声区)
        """
        ic_val = ic_mean.item() if isinstance(ic_mean, torch.Tensor) else float(ic_mean)
        t = ModelConfig.IC_GATE_THRESH
        if ic_val > t:
            return reward * ModelConfig.IC_GATE_MULT
        elif ic_val < -t:
            return reward * ModelConfig.IC_NEG_MULT
        return reward

    @staticmethod
    def _maybe_ic_gate(reward: torch.Tensor, ic_mean) -> torch.Tensor:
        """交易模式下施加 IC 门控；forecast 模式下不施加。

        预测模式的得分本身就以 IC 为主项（权重 0.30），再乘一次 IC 门控等于对
        同一个信号重复计价，还会把连续得分打成台阶。折内 _evaluate_fold_forecast
        的乘子出于同样的理由已在 2026-08-14 收窄成只惩罚方向翻转。
        """
        if ModelConfig.REWARD_MODE == "forecast":
            return reward
        return AlphaEngine._apply_ic_gate(reward, ic_mean)


    # ── Elite pool ────────────────────────────────────────────────────────────

    @staticmethod
    def _dedup_elite_pool(
        pool: list[tuple[float, int, list[int], int]]
    ) -> list[tuple[float, int, list[int], int]]:
        """对精英池去重：相同 tokens 只保留得分最高的一条，重建最小堆。"""
        best: dict[str, tuple[float, int, list[int], int]] = {}
        for sc, cnt, toks, birth in pool:
            key = str(toks)
            if key not in best or sc > best[key][0]:
                best[key] = (sc, cnt, toks, birth)
        deduped = list(best.values())
        heapq.heapify(deduped)
        return deduped

    def _update_elite_pool(self, val_score: float, formula: list[int], step: int = 0) -> None:
        """维护精英公式池（最小堆，Top-ELITE_POOL_SIZE 个历史最优公式，自动去重）。

        去重逻辑：若 formula 已在池中，只在新得分更高时原地更新，不插入重复副本。
        这防止了单一公式垄断 elite pool，保持多样性。
        新增：记录 birth_step 用于 elite decay。
        """
        k = ModelConfig.ELITE_POOL_SIZE

        # 检查是否已有相同公式
        for idx, (sc, cnt, toks, birth) in enumerate(self._elite_pool):
            if toks == formula:
                if val_score <= sc:
                    return  # 已有更高分的相同公式，不更新
                # 分数更高：从堆中移除旧条目，插入新条目
                self._elite_pool[idx] = self._elite_pool[-1]
                self._elite_pool.pop()
                heapq.heapify(self._elite_pool)  # O(k)，k≤20，可接受
                break

        entry = (val_score, self._elite_counter, list(formula), step)
        self._elite_counter += 1
        if len(self._elite_pool) < k:
            heapq.heappush(self._elite_pool, entry)
        elif val_score > self._elite_pool[0][0]:
            heapq.heapreplace(self._elite_pool, entry)

    # ── Factor pool ───────────────────────────────────────────────────────────

    def _update_factor_pool(self, val_score: float, factor: torch.Tensor) -> None:
        k     = ModelConfig.FACTOR_TOP_K
        f_gpu = factor.detach()
        entry = (val_score, self._factor_pool_counter, f_gpu)
        self._factor_pool_counter += 1
        if len(self.factor_pool) < k:
            heapq.heappush(self.factor_pool, entry)
        elif val_score > self.factor_pool[0][0]:
            heapq.heapreplace(self.factor_pool, entry)

    def _apply_corr_penalty(
        self,
        reward: torch.Tensor,
        factor: torch.Tensor,
        train_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """相关性惩罚：与因子池中已有因子的相关性超过阈值则惩罚 reward。

        P1-6 修复：相关性只在 train 切片上计算，避免含 val 段数据泄漏。
        train_slice=None 时回退到整段（向后兼容）。
        """
        if not self.factor_pool:
            return reward
        # P1-6: 相关性只在 train 切片上计算，避免 val 信息泄漏
        if train_slice is not None:
            s, e = train_slice
            f = factor.detach()[:, s:e]
        else:
            f = factor.detach()
        f_flat = f.reshape(-1).float()
        if f_flat.std() < 1e-4:
            return reward
        # 因子池中的历史因子也按相同切片取（若形状一致）
        pool_vecs_list = []
        for _, _cnt, pf in self.factor_pool:
            pf_t = pf.detach()
            if train_slice is not None and pf_t.shape[1] >= factor.shape[1]:
                pf_t = pf_t[:, s:e]
            pool_vecs_list.append(pf_t.reshape(-1).float())
        if not pool_vecs_list:
            return reward
        pool_vecs = torch.stack(pool_vecs_list, dim=0)
        f_c  = f_flat - f_flat.mean()
        p_c  = pool_vecs - pool_vecs.mean(dim=1, keepdim=True)
        cov  = (p_c * f_c).sum(dim=1)
        sx   = f_c.norm() + 1e-8
        sy   = p_c.norm(dim=1) + 1e-8
        corr = (cov / (sx * sy)).abs()
        if (corr > ModelConfig.CORR_THRESHOLD).any():
            reward = reward * ModelConfig.CORR_PENALTY
        return reward

    def _distribution_stats(self, prev_dist=None):
        """计算模型初始位置（zero prefix）token 分布的细化指标，用于判断 H 不变时
        分布是否真的在变化。
        """
        vocab_size = FORMULA_VOCAB.size
        with torch.no_grad():
            inp = torch.zeros((1, 1), dtype=torch.long,
                              device=ModelConfig.DEVICE)
            logits, _, _ = self.model(inp)
            logits = self.sampler.apply_mask_to_logits(
                logits, [0], 0, ModelConfig.MAX_FORMULA_LEN
            )
            dist = F.softmax(logits, dim=-1).squeeze(0)
            ent = -(dist * torch.log(dist + 1e-12)).sum().item()
            log_v = math.log(vocab_size)
            kl_uniform = log_v - ent
            top1 = dist.max().item()
            top5 = dist.topk(5, dim=-1).values.sum().item()
            eff_vocab = math.exp(ent)
            prob_std = dist.std(unbiased=False).item()
            kl_prev = 0.0
            if prev_dist is not None:
                kl_prev = (
                    dist * (torch.log(dist + 1e-12) -
                            torch.log(prev_dist.to(dist.device) + 1e-12))
                ).sum().item()
        return {
            'dist': dist.cpu(),
            'entropy': ent,
            'kl_uniform': kl_uniform,
            'top1_prob': top1,
            'top5_prob': top5,
            'eff_vocab': eff_vocab,
            'prob_std': prob_std,
            'kl_prev': kl_prev,
        }

    # ── Main training loop ────────────────────────────────────────────────────

    def train(self, start_step: int = 0, end_step: int | None = None,
              migration_hook=None, verbose_header: bool = True):
        if self.data_manager is None:
            raise RuntimeError("AlphaEngine requires a data_manager.")

        if end_step is None:
            end_step = ModelConfig.TRAIN_STEPS

        if verbose_header:
            print("开始 Alpha 因子挖掘训练" +
                  ("（含 LoRD 正则化）..." if self.use_lord else "..."))
            print(f"   策略熵: 坍塌阈值={ModelConfig.ENTROPY_COLLAPSE_THRESH}  "
                  f"系数上限={ModelConfig.ENTROPY_COEFF_MAX}  "
                  f"连续坍塌步数={ModelConfig.ENTROPY_COLLAPSE_STEPS}")
            print(f"   精英回放: 比例={ModelConfig.ELITE_REPLAY_FRAC}  "
                  f"池大小={ModelConfig.ELITE_POOL_SIZE}")
            print(f"   IC门控: 阈值±{ModelConfig.IC_GATE_THRESH}  "
                  f"正向×{ModelConfig.IC_GATE_MULT}  负向×{ModelConfig.IC_NEG_MULT}")
            print(f"   最大重启: {ModelConfig.MAX_RESTARTS}  "
                  f"噪声={ModelConfig.RESTART_NOISE}")

        T     = self.data_manager.target_ret.shape[1]
        folds = _build_walk_forward_folds(T, self.n_folds,
                                          gap=getattr(ModelConfig, 'WF_GAP', 20))
        use_wf = len(folds) > 1 and not (
            folds[0]["train_start"] == 0 and folds[0]["train_end"] == T
        )
        if verbose_header:
            if use_wf:
                print(f"   滚动验证: {len(folds)} 折  共 {T} 根K线")
                for k, f in enumerate(folds):
                    print(f"  第{k+1}折: 训练[{f['train_start']},{f['train_end']}) "
                          f"间隔={f['gap']} 验证[{f['val_start']},{f['val_end']})")
            else:
                print(f"   退化为全量评估（共 {T} 根K线）")

        # 因果安全：features.py 的 _robust_norm 已改为滚动因果实现
        # 每个 t 的归一化参数只用 [t-w+1..t]，walk-forward 折叠切片无泄露
        feat  = self.data_manager.feat_tensor.to(ModelConfig.DEVICE)
        t_ret = self.data_manager.target_ret.to(ModelConfig.DEVICE)

        # 有效波动中性带：只在 forecast 模式下参与评分。交易模式仍用全量样本，
        # 因为那里的目标是盈亏，小幅波动照样贡献真实损益，不该被剔除。
        t_mask = self._move_mask(t_ret)
        if verbose_header:
            if t_mask is None:
                print("   有效波动中性带: 关闭（全部样本参与评分）")
            else:
                keep = float(t_mask.float().mean().item())
                up = float((t_ret[t_mask] > 0).float().mean().item()) \
                    if bool(t_mask.any()) else 0.0
                print(f"   有效波动中性带: {ModelConfig.FORECAST_DEADZONE_ATR}×ATR"
                      f"×sqrt({ModelConfig.TARGET_HORIZON})  "
                      f"保留 {keep * 100:.1f}% 样本  其中上涨 {up * 100:.1f}%")

        # 数据驱动年化因子：按训练数据的实际时间戳估计每年 bar 数，
        # 替代 MT5Backtest 默认的 H1=6240。A 股日线/15min、加密日线等
        # 非 H1 周期不再被按 H1 年化（否则 Sharpe/年化收益被放大数倍）。
        _dm_raw = getattr(self.data_manager, "raw_dict", None) or {}
        _dm_time = _dm_raw.get("time", None)
        if _dm_time is not None:
            try:
                _ppy = estimate_periods_per_year(_dm_time)
                if _ppy != self.bt.periods_per_year:
                    if verbose_header:
                        print(f"   年化因子: {_ppy} bar/年（按数据周期自动估计）")
                    self.bt.periods_per_year = _ppy
            except Exception:
                pass  # 估计失败则保留默认 6240

        bs      = ModelConfig.BATCH_SIZE
        n_elite = max(1, int(bs * ModelConfig.ELITE_REPLAY_FRAC))
        n_new   = bs - n_elite

        remaining = end_step - start_step
        if remaining <= 0:
            print(f"[训练] 起始步 {start_step} 已达目标步 {end_step}，无需继续训练。")
            return

        # 非交互/重定向输出时关闭 tqdm 进度条，避免进度条刷屏把自定义日志淹掉。
        # tqdm.write 仍然可用，详细 step 日志会继续输出。
        pbar               = tqdm(range(start_step, end_step),
                                  total=end_step,
                                  initial=start_step,
                                  disable=not sys.stderr.isatty(),
                                  leave=False,
                                  mininterval=5.0)
        low_entropy_streak = 0
        prev_init_dist     = None  # 用于计算相邻步分布差异 KL

        for step in pbar:
            # ── Part A: Sample n_new new formulas ────────────────────
            inp_new = torch.zeros((n_new, 1), dtype=torch.long,
                                  device=ModelConfig.DEVICE)
            lp_new, tok_new, ent_new = [], [], []
            sd_new = [0] * n_new
            prev_tokens_new: list[int | None] = [None] * n_new
            infected_chain_new: list[int] = [0] * n_new

            for si in range(ModelConfig.MAX_FORMULA_LEN):
                lg, _, _ = self.model(inp_new)
                lg = self.sampler.apply_mask_to_logits(lg, sd_new, si,
                                                       ModelConfig.MAX_FORMULA_LEN,
                                                       prev_tokens=prev_tokens_new,
                                                       infected_chain_lens=infected_chain_new)
                d  = Categorical(logits=lg)
                a  = d.sample()
                lp_new.append(d.log_prob(a))
                tok_new.append(a)
                ent_new.append(d.entropy())
                inp_new = torch.cat([inp_new, a.unsqueeze(1)], dim=1)
                for b in range(n_new):
                    sd_new[b] += self.sampler.delta[a[b].item()]
                    prev_tokens_new[b] = a[b].item()
                    infected_chain_new[b] = self.sampler.update_infection(
                        a[b].item(), infected_chain_new[b])

            seqs_new = torch.stack(tok_new, dim=1)


            # ── Part B: Elite Replay ─────────────────────────────────
            elite_formulas: list[list[int]] = []
            if self._elite_pool and n_elite > 0:
                ps = []
                pt = []
                weights = []
                for sc, cnt, toks, birth in self._elite_pool:
                    age = max(0, step - birth)
                    decay = 1.0
                    if ModelConfig.ELITE_DECAY:
                        half = max(1, ModelConfig.ELITE_DECAY_HALF_LIFE)
                        decay = 0.5 ** (age / half)
                    ps.append(sc)
                    pt.append(toks)
                    weights.append(decay)
                ps_min  = min(ps)
                ps_max  = max(ps)
                # 软温度采样：避免最高分公式垄断
                # 先归一到 [0,1]，再除以温度 T=0.5 后做 softmax
                # T<1 → 高分公式仍被偏好，但不再独占
                if ps_max > ps_min:
                    normalized = [(s - ps_min) / (ps_max - ps_min + 1e-8) for s in ps]
                else:
                    normalized = [1.0] * len(ps)
                temp = 0.5
                exp_s = [weights[i] * (2.0 ** (normalized[i] / temp)) for i in range(len(ps))]
                exp_sum = sum(exp_s)
                probs = [e / exp_sum for e in exp_s]
                idx_e   = random.choices(range(len(self._elite_pool)),
                                         weights=probs, k=n_elite)
                elite_formulas = [pt[i] for i in idx_e]

                # 详细日志：Elite Replay 衰减状态（每 100 步打印一次）
                if step % 100 == 0:
                    avg_decay = sum(weights) / len(weights)
                    max_age = max(max(0, step - birth) for _, _, _, birth in self._elite_pool)
                    age_list = sorted([max(0, step - birth) for _, _, _, birth in self._elite_pool])
                    tqdm.write(
                        f"[精英回放 @ 第{step}步] 池大小={len(self._elite_pool)} "
                        f"平均衰减={avg_decay:.3f} 最大龄期={max_age} 龄期列表={age_list} "
                        f"抽样分数=[{', '.join(f'{ps[i]:.3f}' for i in idx_e[:3])}...]"
                    )
            else:
                elite_formulas = seqs_new[:n_elite].tolist()

            lp_elite, ent_elite = [], []
            if elite_formulas:
                ne     = len(elite_formulas)
                inp_e  = torch.zeros((ne, 1), dtype=torch.long,
                                     device=ModelConfig.DEVICE)
                sd_e   = [0] * ne
                prev_tokens_elite: list[int | None] = [None] * ne
                infected_chain_elite: list[int] = [0] * ne
                tok_e_t = torch.tensor(elite_formulas, dtype=torch.long,
                                       device=ModelConfig.DEVICE)
                for si in range(ModelConfig.MAX_FORMULA_LEN):
                    lg_e, _, _ = self.model(inp_e)
                    lg_e = self.sampler.apply_mask_to_logits(
                        lg_e, sd_e, si, ModelConfig.MAX_FORMULA_LEN,
                        prev_tokens=prev_tokens_elite,
                        infected_chain_lens=infected_chain_elite
                    )
                    d_e  = Categorical(logits=lg_e)
                    tk   = tok_e_t[:, si]
                    lp_elite.append(d_e.log_prob(tk))
                    ent_elite.append(d_e.entropy())
                    inp_e = torch.cat([inp_e, tk.unsqueeze(1)], dim=1)
                    for b in range(ne):
                        sd_e[b] += self.sampler.delta[tk[b].item()]
                        prev_tokens_elite[b] = tk[b].item()
                        infected_chain_elite[b] = self.sampler.update_infection(
                        tk[b].item(), infected_chain_elite[b])


            # ── Part C: Evaluate all formulas (并行评估) ────────────────
            all_fmls = seqs_new.tolist() + elite_formulas
            tot      = len(all_fmls)
            rewards    = torch.zeros(tot, device=ModelConfig.DEVICE)
            val_scores = torch.zeros(tot, device=ModelConfig.DEVICE)

            ok_cnt = none_cnt = const_cnt = 0
            step_max_val = -float('inf');  step_best_f = None
            bic, bis, bsor = [], [], []

            # factor_pool 快照：所有 worker 看到同一份只读视图
            factor_pool_snapshot = list(self.factor_pool)

            # 并行提交所有公式评估任务
            if self._eval_pool is not None and self._eval_workers > 1 and tot > 1:
                from concurrent.futures import ThreadPoolExecutor
                futures = [
                    self._eval_pool.submit(
                        self._eval_formula_task, i, fml, feat, t_ret,
                        folds, use_wf, factor_pool_snapshot, t_mask,
                    )
                    for i, fml in enumerate(all_fmls)
                ]
                results_by_idx: dict[int, dict] = {}
                for fut in futures:
                    r = fut.result()
                    results_by_idx[r['idx']] = r
                results = [results_by_idx[i] for i in range(tot)]
            else:
                # 串行回退
                results = [
                    self._eval_formula_task(
                        i, fml, feat, t_ret,
                        folds, use_wf, factor_pool_snapshot, t_mask,
                    )
                    for i, fml in enumerate(all_fmls)
                ]

            # ── 串行后处理：写入 rewards/val_scores，更新冠军/池 ─────────
            for r in results:
                i = r['idx']
                status = r.get('status', 'error')
                rewards[i] = r['reward']
                val_scores[i] = r['val_score']

                if status == 'none':
                    none_cnt += 1
                    bic.append(0.0); bis.append(0.0); bsor.append(r['val_score'])
                    continue
                if status == 'const':
                    const_cnt += 1
                    bic.append(0.0); bis.append(0.0); bsor.append(r['val_score'])
                    continue
                if status == 'error':
                    none_cnt += 1
                    bic.append(0.0); bis.append(0.0); bsor.append(r['val_score'])
                    continue

                ok_cnt += 1
                bic.append(r['ic_full']); bis.append(r['ic_stab']); bsor.append(r['val_score'])
                fml = r['fml']
                res = r['res']
                ic_i = r.get('ic_i', 0.0)
                final_val = r['val_score']

                if final_val > step_max_val:
                    step_max_val = final_val; step_best_f = fml

                if final_val > self.best_score:
                    # OOS 泛化门控：val_score / train_score < 0.5 说明过拟合
                    train_val = r['reward']
                    if train_val > 0.5 and final_val < train_val * 0.5:
                        tqdm.write(
                            f"[过拟合跳过 @ 第{step}步] 验证={final_val:.3f} "
                            f"训练={train_val:.3f} 比值={final_val/train_val:.2f} | 样本外表现过差"
                        )
                        pass
                    else:
                        healthy, health_info, why = self._check_factor_health(res)
                        regime_ok, regime_info = (
                            self._check_regime_robustness(res, t_ret, t_mask, folds)
                            if healthy else (True, "")
                        )
                        if not healthy:
                            tqdm.write(
                                f"[{why} @ 第{step}步] 验证={final_val:.3f} "
                                f"IC={ic_i:.4f} {health_info} | 不更新最优"
                            )
                            pass
                        elif not regime_ok:
                            # 只在某些行情状态里有效的因子不交付：实时端不会挑
                            # 行情，下跌段掷硬币的因子上线就是在那段时间里瞎报。
                            tqdm.write(
                                f"[分段稳健性不足 @ 第{step}步] 验证={final_val:.3f} "
                                f"IC={ic_i:.4f} {regime_info} | 不更新最优"
                            )
                            pass
                        else:
                            old_best = self.best_score
                            self.best_score   = final_val
                            self.best_formula = fml
                            self._best_train_score = float(train_val)
                            self._best_snapshot = copy.deepcopy(self.model.state_dict())
                            self._best_update_step = step
                            self._stagnation_steps = 0
                            self._update_factor_pool(final_val, res)
                            # 校准表的分档绑定具体公式，换了公式就必须跟着换。
                            # 这里必须无条件赋值：新公式退化导致建表失败时要变成
                            # None，否则上一条公式的分档会被挂到新因子上，数值完全
                            # 对不上号。res 已算好，传进去可免掉一次全量 vm.execute。
                            self.calibration = self._build_calibration(res)
                            self._save_strategy_live(step)
                            cal_info = (
                                f"概率表={self.calibration['n_bins']}档/"
                                f"{self.calibration['n_samples']}样本/"
                                f"开口{self.calibration.get('coverage', 1.0):.0%} "
                                if self.calibration else "概率表=建表失败 "
                            )
                            tqdm.write(
                                f"[!] 新最优 @ 第{step}步: 验证={final_val:.3f} "
                                f"(原 {old_best:.3f}，+{final_val-old_best:.3f}) "
                                f"IC={ic_i:.4f} {health_info} {cal_info}"
                                f"{regime_info + ' ' if regime_info else ''}| "
                                f"{fml}\n    {self._decode_formula(fml)}"
                            )
                self._update_elite_pool(final_val, fml, step)


            # ── Part D: REINFORCE gradient update ────────────────────
            # Fix 3: EMA baseline 替代 batch mean，避免全负 batch 的相对优选问题
            batch_mean = rewards.mean().item()
            batch_std  = rewards.std().clamp(min=0.1)
            if ModelConfig.REWARD_EMA_BASELINE and self._reward_ema_step >= ModelConfig.REWARD_EMA_WARMUP:
                baseline = self._reward_ema
                adv = (rewards - baseline) / (batch_std + 1e-5)
            else:
                adv = (rewards - batch_mean) / (batch_std + 1e-5)
            # 更新 EMA
            if self._reward_ema is None:
                self._reward_ema = batch_mean
            else:
                self._reward_ema = ModelConfig.REWARD_EMA_DECAY * self._reward_ema + (1.0 - ModelConfig.REWARD_EMA_DECAY) * batch_mean
            self._reward_ema_step += 1
            adv_new   = adv[:n_new]
            adv_elite = adv[n_new:]

            policy_loss = torch.zeros(1, device=ModelConfig.DEVICE)
            for ti in range(len(lp_new)):
                policy_loss += (-lp_new[ti] * adv_new).mean()
            if lp_elite and adv_elite.shape[0] > 0:
                for ti in range(len(lp_elite)):
                    lpe = lp_elite[ti]
                    if lpe.shape[0] == adv_elite.shape[0]:
                        policy_loss += (-lpe * adv_elite
                                        * ModelConfig.ELITE_REWARD_SCALE).mean()

            if ent_new:
                mean_ent_new = torch.stack(ent_new).mean()
            else:
                mean_ent_new = torch.zeros(1, device=ModelConfig.DEVICE)
            if ent_elite:
                mean_ent_elite = torch.stack(ent_elite).mean()
                mean_ent = (
                    mean_ent_new * n_new + mean_ent_elite * n_elite
                ) / (n_new + n_elite)
            else:
                mean_ent = mean_ent_new
            ent_val   = mean_ent.item()
            ent_coeff = ModelConfig.ENTROPY_COEFF_MAX / (
                (1.0 + ent_val) ** ModelConfig.ENTROPY_COEFF_POWER
            )
            # Fix 1: 熵下限惩罚——当 H < threshold 时加入固定惩罚，确保探索压力不归零
            ent_floor_loss = torch.zeros(1, device=ModelConfig.DEVICE)
            if ModelConfig.ENTROPY_FLOOR and ent_val < ModelConfig.ENTROPY_FLOOR_THRESH:
                floor_gap = ModelConfig.ENTROPY_FLOOR_THRESH - ent_val
                ent_floor_loss = ModelConfig.ENTROPY_FLOOR_LAMBDA * torch.tensor(
                    floor_gap, device=ModelConfig.DEVICE, dtype=mean_ent.dtype
                )
            loss = policy_loss - ent_coeff * mean_ent + ent_floor_loss

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.opt.step()
            if self.use_lord:
                self.lord_opt.step()

            # ── Part D2: 分布细化指标 ────────────────────────────────
            dst = self._distribution_stats(prev_init_dist)
            prev_init_dist = dst['dist']
            with torch.no_grad():
                uniq_tokens = seqs_new.unique().numel()
                uniq_fmls   = torch.unique(seqs_new, dim=0).shape[0]
                fml_div     = uniq_fmls / max(1, n_new)

            # ── Part E: Logging & history & checkpoint ───────────────
            avg_rew = rewards.mean().item()
            avg_val = val_scores.mean().item()
            bim  = sum(bic)  / len(bic)  if bic  else 0.0
            bis_ = sum(bis)  / len(bis)  if bis  else 0.0
            bsor_= sum(bsor) / len(bsor) if bsor else 0.0

            self._stagnation_steps = step - self._best_update_step
            tqdm.write(
                f"[{step+1}/{end_step}] "
                f"新公式={n_new} 精英={n_elite} | "
                f"有效={ok_cnt} 无效={none_cnt} 常数={const_cnt} | "
                f"奖励={avg_rew:.3f} 验证={avg_val:.3f} | "
                f"IC={bim:.4f} | 熵={ent_val:.3f}(系数={ent_coeff:.3f}) | "
                f"最优={self.best_score:.3f} 停滞={self._stagnation_steps} "
                f"精英池={len(self._elite_pool)} 重启={self._restart_count}"
            )
            tqdm.write(
                f"   分布: 初始熵={dst['entropy']:.3f} KL均匀={dst['kl_uniform']:.3f} "
                f"KL上步={dst['kl_prev']:.4f} 最高概率={dst['top1_prob']:.3f} "
                f"前五概率={dst['top5_prob']:.3f} 有效词汇={dst['eff_vocab']:.2f} "
                f"标准差={dst['prob_std']:.4f} | "
                f"本批: 唯一符号={uniq_tokens}/{FORMULA_VOCAB.size} "
                f"唯一公式={uniq_fmls}/{n_new} 多样性={fml_div:.2f}"
            )
            pbar.set_postfix({
                '验证': f"{avg_val:.3f}", '最优': f"{self.best_score:.3f}",
                '熵':   f"{ent_val:.2f}", 'IC':   f"{bim:.4f}",
                '停滞': f"{self._stagnation_steps}",
                '初始熵':  f"{dst['entropy']:.2f}",
                'KL上步': f"{dst['kl_prev']:.3f}",
            })

            if self.use_lord and step % 10 == 0:
                sr = self.rank_monitor.compute()
                self.training_history['stable_rank'].append(sr)

            self.training_history['step'].append(step)
            self.training_history['avg_reward'].append(avg_rew)
            self.training_history['val_score'].append(avg_val)
            self.training_history['best_score'].append(self.best_score)
            self.training_history.setdefault('entropy', []).append(ent_val)
            self.training_history.setdefault('ic_mean', []).append(bim)
            self.training_history.setdefault('ic_stability', []).append(bis_)
            self.training_history.setdefault('sortino', []).append(bsor_)
            self.training_history.setdefault('elite_pool_size', []).append(
                len(self._elite_pool))
            self.training_history.setdefault('init_entropy', []).append(dst['entropy'])
            self.training_history.setdefault('kl_uniform', []).append(dst['kl_uniform'])
            self.training_history.setdefault('kl_prev', []).append(dst['kl_prev'])
            self.training_history.setdefault('top1_prob', []).append(dst['top1_prob'])
            self.training_history.setdefault('eff_vocab', []).append(dst['eff_vocab'])
            self.training_history.setdefault('batch_uniq_tokens', []).append(uniq_tokens)
            self.training_history.setdefault('batch_uniq_fmls', []).append(uniq_fmls)
            self.training_history.setdefault('batch_fml_div', []).append(fml_div)

            # 走统一保存：按品种 + 周期命名，并保留 data_file/timeframe 等元数据
            self._save_strategy_live()

            self._save_training_history_live()

            if (step + 1) % 20 == 0 or (step + 1) == end_step:
                ckpt = self.save_checkpoint(step + 1)
                tqdm.write(f"[检查点] → {ckpt} (最优={self.best_score:.3f})")

            # ── Part F: Migration hook（多岛训练时交换精英）────────────
            if migration_hook is not None and (step + 1) % ModelConfig.MIGRATION_INTERVAL == 0:
                tqdm.write(f"[迁移钩子 @ 第{step+1}步] 调用已注册钩子")
                migration_hook(self, step + 1)

            # ── Part G: Entropy collapse detection & restart ─────────
            if ent_val < ModelConfig.ENTROPY_COLLAPSE_THRESH:
                low_entropy_streak += 1
            else:
                low_entropy_streak  = 0

            if low_entropy_streak >= ModelConfig.ENTROPY_COLLAPSE_STEPS:
                # ── 自适应噪声：根据 stagnation 调整 ─────────────────────
                self._stagnation_steps = step - self._best_update_step
                stagnation_ratio = self._stagnation_steps / max(1, ModelConfig.STAGNATION_WINDOW)
                base_noise = ModelConfig.RESTART_NOISE
                if ModelConfig.ADAPTIVE_NOISE:
                    raw_noise = base_noise + ModelConfig.NOISE_BOOST_FACTOR * 0.1 * min(stagnation_ratio, 3.0)
                    noise = max(ModelConfig.NOISE_MIN, min(ModelConfig.NOISE_MAX, raw_noise))
                else:
                    noise = base_noise

                max_r = ModelConfig.MAX_RESTARTS
                if self._restart_count < max_r:
                    self._restart_count  += 1
                    low_entropy_streak    = 0

                    # Fix 2: 每 N 次重启做一次完全随机初始化，逃离 best_snapshot 吸引子
                    # 深度坍塌 (H < 0.3) 时强制 full reset，不给 best_snapshot 恢复的机会
                    do_full_reset = (
                        self._restart_count % ModelConfig.FULL_RESET_EVERY == 0
                        or ent_val < 0.3
                    )

                    if do_full_reset:
                        # 完全重新初始化模型参数
                        for layer in self.model.modules():
                            if hasattr(layer, 'reset_parameters'):
                                layer.reset_parameters()
                        tqdm.write(
                            f"[重启 {self._restart_count}/{max_r} @ 第{step}步] "
                            f"模式=完全重置（脱离最优快照吸引子） "
                            f"停滞={self._stagnation_steps} "
                            f"熵={ent_val:.3f}"
                        )
                    elif self._best_snapshot is not None:
                        self.model.load_state_dict(self._best_snapshot)
                        with torch.no_grad():
                            if ModelConfig.PARTIAL_RESET:
                                perturbed_layers = []
                                for nm, p in self.model.named_parameters():
                                    if any(k in nm for k in ModelConfig.PARTIAL_RESET_LAYERS):
                                        p.add_(torch.randn_like(p) * noise)
                                        perturbed_layers.append(nm)
                            else:
                                perturbed_layers = []
                                for nm, p in self.model.named_parameters():
                                    if 'ffn' in nm or 'attention' in nm or nm.startswith('blocks'):
                                        p.add_(torch.randn_like(p) * noise)
                                        perturbed_layers.append(nm)
                        tqdm.write(
                            f"[重启 {self._restart_count}/{max_r} @ 第{step}步] "
                            f"模式={'部分层' if ModelConfig.PARTIAL_RESET else 'FFN/注意力'} "
                            f"噪声={noise:.4f}(基准={base_noise:.3f}，比率={stagnation_ratio:.2f}) "
                            f"停滞={self._stagnation_steps} "
                            f"熵={ent_val:.3f} "
                            f"扰动层数={len(perturbed_layers)}"
                        )
                    else:
                        with torch.no_grad():
                            for p in self.model.parameters():
                                p.add_(torch.randn_like(p) * noise)
                        tqdm.write(
                            f"[重启 {self._restart_count}/{max_r} @ 第{step}步] "
                            f"模式=全参数 "
                            f"噪声={noise:.4f}(基准={base_noise:.3f}，比率={stagnation_ratio:.2f}) "
                            f"停滞={self._stagnation_steps} "
                            f"熵={ent_val:.3f} | 无最优快照"
                        )
                    self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
                else:
                    # 训练时间不敏感：超过重启上限后不再 Early Stop 终止，
                    # 改为「全参数强扰动 + 重置流计数」继续探索，直到跑满 TRAIN_STEPS。
                    # 从 best_snapshot 恢复（若有）以保住已发现的最优结构，再加大扰动。
                    low_entropy_streak = 0
                    hard_noise = min(ModelConfig.NOISE_MAX, noise * 2.0)
                    if self._best_snapshot is not None:
                        self.model.load_state_dict(self._best_snapshot)
                    with torch.no_grad():
                        for p in self.model.parameters():
                            p.add_(torch.randn_like(p) * hard_noise)
                    self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
                    tqdm.write(
                        f"[强重启 @ 第{step}步] 已达最大重启次数={max_r} "
                        f"熵={ent_val:.3f} 强噪声={hard_noise:.4f} "
                        f"继续训练，不提前停止"
                    )

        # ── End of training ──────────────────────────────────────────
        # 仅当跑满最终步时才保存最终 strategy 和历史
        if end_step == ModelConfig.TRAIN_STEPS:
            # 表通常已由最后一次「新最优」建好，打个标记即可，省掉一次全量
            # vm.execute。只有从 checkpoint 恢复且全程没出现新最优时才需要现算。
            if self.calibration:
                self.calibration["is_final"] = True
            else:
                self.calibration = self._build_calibration(is_final=True)
            self._save_strategy_live()
            strategy_path = _strategy_file_for_symbol(self.target_symbol, self.timeframe)

            sym_tag = f"[{self.target_symbol}] " if self.target_symbol else ""
            self.training_history.pop('_low_entropy_streak', None)
            hist_path = (
                history_filename(self.target_symbol, self.timeframe)
                if self.target_symbol else "training_history.json"
            )
            # P1-3: 原子写入
            tmp_hist = hist_path + ".tmp"
            with open(tmp_hist, "w", encoding="utf-8") as fp:
                json.dump(self.training_history, fp)
            os.replace(tmp_hist, hist_path)

            print(f"\n[完成] {sym_tag}训练结束！")
            print(f"  最优验证分数 : {self.best_score:.4f}")
            print(f"  最优公式令牌 : {self.best_formula}")
            print(f"  可读公式     : {self._decode_formula(self.best_formula)}")
            print(f"  精英池大小   : {len(self._elite_pool)}")
            print(f"  精英衰减     : 启用={ModelConfig.ELITE_DECAY}，半衰期={ModelConfig.ELITE_DECAY_HALF_LIFE}")
            print(f"  自适应噪声   : 启用={ModelConfig.ADAPTIVE_NOISE}，范围=[{ModelConfig.NOISE_MIN}, {ModelConfig.NOISE_MAX}]")
            print(f"  部分层重置   : 启用={ModelConfig.PARTIAL_RESET}，层={ModelConfig.PARTIAL_RESET_LAYERS}")
            print(f"  重启次数     : {self._restart_count}")
            if self.calibration:
                print(f"  概率校准表   : {self.calibration['n_bins']} 档 / "
                      f"{self.calibration['n_samples']} 个验证样本，"
                      f"样本自然上涨率 {self.calibration['base_rate']:.1%}")
            else:
                print("  概率校准表   : 未生成（验证样本不足），实时页将退回仓位口径")
            print(f"  策略已保存   : {strategy_path}")


    # ── 实时保存最优公式（防进程意外退出丢失）────────────────────────────────
    def _save_training_history_live(self) -> None:
        """周期性写入训练曲线 JSON，供 Web UI 实时展示。

        P1-3 修复：原子写入（tmp + os.replace），避免 Ctrl+C / OOM 打断写入
        导致 history 文件损坏。异常打印告警而非静默吞掉。
        """
        if not self.target_symbol:
            return
        try:
            hist_path = history_filename(self.target_symbol, self.timeframe)
            payload = {
                k: v for k, v in self.training_history.items()
                if k != "_low_entropy_streak"
            }
            # 原子写入：先写 tmp，再 os.replace 覆盖（POSIX/Windows 均原子）
            tmp_path = hist_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fp:
                json.dump(payload, fp)
            os.replace(tmp_path, hist_path)
        except Exception as exc:  # noqa: BLE001
            # 静默吞掉会掩盖磁盘满/权限错误，至少打印告警
            try:
                tqdm.write(f"[警告] 训练历史保存失败: {exc}")
            except Exception:
                pass

    def _build_calibration(
        self,
        factor: torch.Tensor | None = None,
        *,
        is_final: bool = False,
    ) -> dict | None:
        """用验证段样本生成「因子值 → 上涨概率」的等频校准表。

        实时页要回答的是「涨的概率多大」，而 tanh(factor) 只是把因子压到 [-1, 1]
        的仓位比例，数值范围碰巧也像概率但没有任何频率含义。唯一合法的换算方式是
        回头数：把历史上因子值落在同一档的样本翻出来，看其中有多少比例后来真的涨了。

        只用 walk-forward 的**验证段**，且排除末尾 H+1 根补零边界——训练段的因子值
        分布已经被模型拟合过，拿它算出来的概率会系统性偏高。

        Args:
            factor:   已算好的因子张量 [N, T]。新最优判定点上这个张量就在手边，
                      传进来可以免掉一次全量 vm.execute；省下的正是本函数最贵的一步，
                      所以每出一次新最优就重建一张表并不会拖慢训练。为 None 时按
                      best_formula 现算（训练收尾的兜底路径仍会走到）。
            is_final: 是否为跑满训练后的最终版本。训练中途建的表随时会被更好的公式
                      顶掉，用这个字段把两者区分开。

        表里带出的 edge_lo / edge_hi 是实时端的弃权切点，必须和训练评分用的
        FORECAST_COVERAGE 同源，否则模型按「只在极端档表态」优化、实时却按别的
        标准开口。

        Returns:
            build_calibration_table 的结果，另附 horizon / n_folds / built_at /
            is_final；无数据或计算失败时返回 None。
        """
        if self.best_formula is None or self.data_manager is None:
            return None
        try:
            from .forecast_eval import build_calibration_table, DEFAULT_N_BINS

            t_ret = self.data_manager.target_ret
            t_mask = self._move_mask(t_ret)
            if factor is None:
                with torch.no_grad():
                    feat = self.data_manager.feat_tensor.to(ModelConfig.DEVICE)
                    factor = self.vm.execute(self.best_formula, feat)
            if factor is None:
                return None
            factor = factor.detach().cpu().float()
            t_ret = t_ret.detach().cpu().float()
            if t_mask is not None:
                t_mask = t_mask.detach().cpu().bool()

            T = int(t_ret.shape[1])
            H = int(getattr(ModelConfig, "TARGET_HORIZON", 1))
            valid_end = max(0, T - H - 1)
            folds = _build_walk_forward_folds(
                T, self.n_folds, gap=getattr(ModelConfig, "WF_GAP", 20)
            )

            xs, ys, ms = [], [], []
            for f in folds:
                lo, hi = f["val_start"], min(f["val_end"], valid_end)
                if hi <= lo:
                    continue
                xs.append(factor[:, lo:hi].reshape(-1))
                ys.append(t_ret[:, lo:hi].reshape(-1))
                if t_mask is not None:
                    ms.append(t_mask[:, lo:hi].reshape(-1))
            if not xs:
                return None

            table = build_calibration_table(
                torch.cat(xs), torch.cat(ys),
                n_bins=DEFAULT_N_BINS,
                mask=torch.cat(ms) if ms else None,
                coverage=getattr(ModelConfig, "FORECAST_COVERAGE", 1.0),
            )
            if not table.get("bins"):
                return None
            table["horizon"] = H
            table["n_folds"] = len(xs)
            table["built_at"] = int(time.time())
            table["is_final"] = is_final
            # 折叠口径：这张表的每一档 prob_up 都只统计验证段样本，所以验证段怎么切
            # 直接决定这些概率。旧的重叠口径下 75% 的「验证段」其实被别的折训练过，
            # 概率系统性偏高；缺这个字段即为那批需要作废的旧表。
            table["wf_scheme"] = ModelConfig.WF_SCHEME
            table["wf_gap"] = int(folds[0].get("gap", 0)) if folds else 0
            # 评分口径：决定了「哪条公式当上冠军、这张表给谁建」，因此也是这张表
            # 的一部分身份信息。缺这个字段即为 fc_v1 时代的产物。
            table["forecast_score_version"] = ModelConfig.FORECAST_SCORE_VERSION
            # 口径标记：实时端据此判断这张表的 prob_up 是不是「有效波动条件下」的
            # 概率。缺这个字段即为引入中性带之前的旧表。
            table["deadzone_atr"] = (
                0.0 if t_mask is None
                else float(getattr(ModelConfig, "FORECAST_DEADZONE_ATR", 0.0))
            )
            return table
        except Exception as exc:  # noqa: BLE001
            try:
                tqdm.write(f"[警告] 概率校准表生成失败: {exc}")
            except Exception:
                pass
            return None

    def _save_strategy_live(self, step: int | None = None) -> None:
        """每次 best_formula 更新时立即保存 strategy json。
        即使训练中途进程被杀（OOM/终端回收/Ctrl+C），也能保留最新最优公式。

        同时按 export_filename 再写一份不会被下次覆盖的快照，方便回退到
        某一任冠军。best_*.json 仍是当前最优，策略列表只扫那一类。

        P1-3 修复：原子写入（tmp + os.replace），避免写入中途被打断导致
        strategy JSON 截断损坏——既丢新最优也丢旧最优。异常打印告警。
        """
        if self.best_formula is None:
            return
        try:
            from .vocab import VOCAB_VERSION
            save_path = _strategy_file_for_symbol(self.target_symbol, self.timeframe)
            pathlib.Path(save_path).parent.mkdir(parents=True, exist_ok=True)

            existing: dict = {}
            p = pathlib.Path(save_path)
            if p.exists():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        existing = raw
                except Exception:
                    existing = {}

            train_step = int(
                step if step is not None else getattr(self, "_best_update_step", 0) or 0
            )
            strategy_data = {
                "vocab_version": VOCAB_VERSION,
                "symbol": self.target_symbol,
                "formula": self.best_formula,
                "best_score": self.best_score,
                "train_step": train_step,
                **score_provenance(self),
                "formula_decoded": self._decode_formula(self.best_formula),
            }
            # 保留训练数据路径等元数据，避免 live 保存把 data_file 冲掉
            for key in ("timeframe", "data_file", "mode", "train_steps"):
                val = getattr(self, key, None)
                if val is None:
                    val = existing.get(key)
                if val is not None:
                    strategy_data[key] = val
            if not strategy_data.get("data_file") and self.target_symbol:
                data_file, tf = _fallback_data_file_for_symbol(self.target_symbol)
                if data_file:
                    strategy_data["data_file"] = data_file
                if tf and not strategy_data.get("timeframe"):
                    strategy_data["timeframe"] = tf
                if data_file and not strategy_data.get("mode"):
                    strategy_data["mode"] = "parquet_file"

            # 校准表由训练末尾统一生成（见 _build_calibration）。这里只做透传，
            # 因为本函数每步都会被调用，每次重算校准表会拖慢训练。
            # 文件里的旧表只有在公式没变时才复用——分档是绑定公式的，换了因子就对不上。
            cal = self.calibration
            if not cal and existing.get("formula") == self.best_formula:
                cal = existing.get("calibration")
            if cal:
                strategy_data["calibration"] = cal

            # 原子写入：先写 tmp，再 os.replace 覆盖
            tmp_path = save_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fp:
                json.dump(strategy_data, fp, indent=2, ensure_ascii=False)
            os.replace(tmp_path, save_path)

            snap_name = export_filename(
                self.target_symbol,
                strategy_data.get("timeframe") or self.timeframe,
                train_step,
                self.best_score,
            )
            snap_path = str(pathlib.Path(save_path).parent / snap_name)
            snap_tmp = snap_path + ".tmp"
            with open(snap_tmp, "w", encoding="utf-8") as fp:
                json.dump(strategy_data, fp, indent=2, ensure_ascii=False)
            os.replace(snap_tmp, snap_path)
            tqdm.write(f"[策略] 已留档 {snap_path}")
        except Exception as exc:  # noqa: BLE001
            # 静默吞掉会让用户误以为策略已保存，实则没有
            try:
                tqdm.write(f"[警告] 策略保存失败: {exc}")
            except Exception:
                pass

    # ── Checkpoint save / load ────────────────────────────────────────────────

    def save_checkpoint(self, step: int, path: str | None = None) -> str:
        _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        if path is None:
            path = str(
                _CHECKPOINT_DIR
                / checkpoint_filename(self.target_symbol, self.timeframe, step)
            )
        ckpt = {
            "step":                 step,
            "vocab_version":        VOCAB_VERSION,   # task 12.2: 版本校验所需
            # 折叠口径与评分口径版本：best_score / elite pool 的排序全部来自
            # val_score，换了任一口径这些分数就不可比。load_checkpoint 据此拒绝沿用。
            "wf_scheme":            ModelConfig.WF_SCHEME,
            "wf_n_folds":           self.n_folds,
            "wf_gap":               ModelConfig.WF_GAP,
            "wf_train_ratio":       ModelConfig.WF_TRAIN_RATIO,
            "forecast_score_version": ModelConfig.FORECAST_SCORE_VERSION,
            "model_state_dict":     self.model.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
            "best_score":           self.best_score,
            "best_train_score":     self._best_train_score,
            "best_formula":         self.best_formula,
            "best_snapshot":        self._best_snapshot,
            "factor_pool":          self.factor_pool,
            "factor_pool_counter":  self._factor_pool_counter,
            "elite_pool":           self._elite_pool,
            "elite_counter":        self._elite_counter,
            "restart_count":        self._restart_count,
            "training_history":     {
                k: v for k, v in self.training_history.items()
                if k != '_low_entropy_streak'
            },
        }
        # P1-3: 原子写入（tmp + os.replace），避免 Ctrl+C / OOM 打断导致
        # checkpoint 文件截断损坏——既丢新最优也丢旧最优
        tmp_path = path + ".tmp"
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, path)
        return path

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=ModelConfig.DEVICE)

        # ── Task 12.2：版本校验（R3.7）──────────────────────────────────────
        # 从 checkpoint 读取 vocab_version；若字段缺失（旧版 checkpoint），视为
        # 版本不匹配并抛错——拒绝加载、不消费任何 token。
        artifact_version = ckpt.get("vocab_version")
        if artifact_version is None:
            raise VocabVersionMismatchError(
                f"checkpoint '{path}' 不含 vocab_version 字段（旧版产物），"
                f"当前词表版本 {FORMULA_VOCAB.version!r}；需重新训练后加载"
            )
        # verify() 版本不匹配时抛 VocabVersionMismatchError，拒绝加载
        FORMULA_VOCAB.verify(artifact_version)
        # ── 版本校验通过，继续加载 ────────────────────────────────────────

        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.opt.load_state_dict(ckpt["optimizer_state_dict"])

        # ── 口径校验（折叠 + 评分，任一不匹配都要重置）────────────────────
        # 权重和 optimizer 跨口径仍然可用（它们只是参数），但 best_score、
        # best_formula、best_snapshot、elite pool、factor pool 全部由 val_score
        # 排序而来，换了折叠口径或评分口径这些分数就不可比。沿用旧的 best_score
        # 会让新口径下的分数永远刷不过它，冠军再也不更新——必须显式丢弃而不是
        # 静默续训。fc_v1→fc_v2 实测分数整体下移（1.434→1.346 等），旧值一律偏高。
        ckpt_scheme = ckpt.get("wf_scheme")
        ckpt_score_ver = ckpt.get("forecast_score_version")
        wf_ok = ckpt_scheme == ModelConfig.WF_SCHEME
        # 评分口径只对 forecast 模式有意义；交易模式的分数不走 _forecast_objective，
        # 不该被这个字段牵连重置。
        score_ok = (
            ModelConfig.REWARD_MODE != "forecast"
            or ckpt_score_ver == ModelConfig.FORECAST_SCORE_VERSION
        )
        scheme_ok = wf_ok and score_ok
        if scheme_ok:
            self.best_score          = ckpt.get("best_score",  -float('inf'))
            self.best_formula        = ckpt.get("best_formula", None)
            self._best_train_score   = ckpt.get("best_train_score", None)
            self._best_snapshot      = ckpt.get("best_snapshot", None)
            self.factor_pool         = ckpt.get("factor_pool", [])
            self._factor_pool_counter = ckpt.get("factor_pool_counter", 0)
            self._elite_pool         = ckpt.get("elite_pool", [])
            self._elite_counter      = ckpt.get("elite_counter", 0)
        else:
            self.best_score           = -float('inf')
            self.best_formula         = None
            self._best_train_score    = None
            self._best_snapshot       = None
            self.factor_pool          = []
            self._factor_pool_counter = 0
            self._elite_pool          = []
            self._elite_counter       = 0
        self._restart_count      = ckpt.get("restart_count", 0)
        for k, v in ckpt.get("training_history", {}).items():
            self.training_history[k] = v

        # 清理 elite pool 中的重复条目（保留各公式的最高分版本）
        self._elite_pool = self._dedup_elite_pool(self._elite_pool)

        completed = ckpt.get("step", 0)
        if not scheme_ok:
            why = []
            if not wf_ok:
                why.append(
                    f"折叠口径 {ckpt_scheme or '缺失（重叠口径的旧产物）'}"
                    f" → {ModelConfig.WF_SCHEME}"
                )
            if not score_ok:
                why.append(
                    f"评分口径 {ckpt_score_ver or '缺失（四项加权的旧产物）'}"
                    f" → {ModelConfig.FORECAST_SCORE_VERSION}"
                )
            tqdm.write(
                f"[检查点] 口径不匹配（{'；'.join(why)}）。"
                f"已丢弃 best_score / best_formula / 精英池 / 因子池"
                f"（旧分数在新口径下不可比，沿用会导致冠军永不更新）；"
                f"模型权重与 optimizer 仍从第 {completed} 步续用。"
            )
        tqdm.write(f"[检查点] 已从 {path} 恢复。"
                   f" 当前步={completed}  最优={self.best_score:.4f}"
                   f"  精英池={len(self._elite_pool)}（去重后）")
        return completed

    # ── Decode formula tokens to readable string ──────────────────────────────

    def _decode_formula(self, tokens: list[int] | None) -> str:
        if tokens is None:
            return "无"
        from .vocab import FORMULA_VOCAB
        names = FORMULA_VOCAB.token_names
        return " -> ".join(names[t] if 0 <= t < len(names) else f"?{t}"
                           for t in tokens)
