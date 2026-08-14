"""
model_core/config.py — 模型层配置

仅保留模型训练所需的参数。
品种、数据、风控等全局配置统一由根目录 config.py 的 Config 类管理。
"""
import math

import torch
from .vocab import FORMULA_VOCAB


class ModelConfig:
    # ── 训练设备 ─────────────────────────────────────────────────────────
    # 注意：本任务 CPU 训练速度反而比 GPU 快（实测约 2.3 倍），故强制用 CPU。
    # 原因：
    #   1. 张量太小——forex 组仅 (2 品种 × 3508 × 20 特征)，单个算子的
    #      计算量小于 CUDA kernel 启动开销（数十微秒），GPU 算得快但启动慢。
    #   2. 训练循环是 Python 串行调度：每 step 逐条跑 128 条公式 × 8 个
    #      VM 步 × 4 个 walk-forward 折，GPU 被切成上万个碎片段，吃不满。
    #   3. host↔device 拷贝 + kernel 启动延迟主导总耗时，而非张量计算本身。
    #   4. 实测 GPU 利用率 ~51%，正是 GPU 一半时间在干等 Python 喂下一个
    #      kernel 的证据（不是“还能压榨”，而是“调度瓶颈”）。
    # 基准测试（forex 组, 50 步, RTX 4060, 2026-07-03）：
    #   cuda: 4.48 s/步  Best=4.875
    #   cpu : 1.91 s/步  Best=5.103
    #   加速比 = 0.43x（GPU 反而慢 2.3 倍）
    # 若后续改为批量并行公式评估（一次喂大批张量进 GPU），再切回 cuda。
    DEVICE = torch.device("cpu")

    # ── 训练参数（大搜索空间适配版，2026-07-04 重构）─────────────────────
    # 背景：特征库扩展到 65、算子库扩展到 66（vocab=131），8-token 搜索空间
    #   从旧版 ~7亿 暴增到 ~8.67×10^16（1.2 亿倍）。旧的采样预算（128×3000）
    #   覆盖率趋近于零，导致熵坍塌 Early Stop、公式退化。
    # 对策（训练时间不敏感场景）：
    #   1. 特征剪枝（active_features.json）把 vocab 降到 ~90，空间缩小约 20 倍
    #   2. 放大采样预算：BATCH_SIZE 128→256，TRAIN_STEPS 3000→8000
    #   3. 更大精英池（60）保留更多历史最优
    BATCH_SIZE      = 192   # 每步采样公式数（原 128，1.5x 提升覆盖率）
    TRAIN_STEPS     = 9000  # 每组训练步数（55次重启需要更多步数）
    MAX_FORMULA_LEN = 8     # 公式长度上限：保持 8（10 会导致 CPU 训练慢 3 倍）

    # ── 特征维度（由 vocab.py 自动派生，无需手动修改）──────────────────
    INPUT_DIM: int = FORMULA_VOCAB.feature_count  # == 10

    # ── 预测跨度（target horizon）──────────────────────────────────────
    # target_ret[t] = log(open[t+1+H] / open[t+1])，即「未来 H 根 bar 的累计收益」。
    # H=1 退化为历史默认（单根 bar）。
    # 注意：H > 1 时相邻样本的预测区间重叠 H-1 根，target 存在自相关，
    # WF_GAP 必须 >= H 才能保证验证段不偷看训练段（见下方 WF_GAP）。
    #
    # 5→10（2026-08-11）：跨度越短，方向越接近掷硬币——600028 日线冠军因子在
    # 各跨度上的平衡命中率实测 H=1 → 0.5247，H=3 → 0.5482，H=5 → 0.5655，
    # H=10 → 0.5751，H=20 → 0.5776，H=40 → 0.5420。H=10 起收益开始变平，
    # 再拉长则验证段有效样本数下降得比精度涨得快，故取 10。
    TARGET_HORIZON: int = 10

    # forecast 模式冠军门控：交易模式看仓位暴露度，预测模式没有仓位，
    # 改看因子分布本身有没有区分度。
    #   MIN_FACTOR_STD    ：低于此标准差视为常数因子。
    #   MIN_FACTOR_SPREAD ：(P90-P10)/std 低于此值说明取值挤成一坨，
    #                       分十档时档位边界重合，分层与概率校准都做不出来。
    #                       正态分布该比值约 2.56，取 1.0 只拦极端退化的情形。
    FORECAST_MIN_FACTOR_STD:    float = 1e-3
    FORECAST_MIN_FACTOR_SPREAD: float = 1.0

    # ── 有效波动中性带（dead zone）────────────────────────────────────────
    # 「涨还是跌」这个问题在振幅接近零时是没有答案的：600028 原始股价 4.70 元，
    # 一个最小价位就占 0.213%，M15 未来 5 根收益中位数只有 1.7 个价位，其中
    # 16.1% 的样本收益恰好为 0。而 r > 0 的判定把这些「没动」一律算成「跌」，
    # 实测把上涨占比压到 41.7%，概率校准表每一档的 prob_up 都被系统性拉低。
    #
    # 对策：未来 H 根振幅不足 DEADZONE_ATR × ATR% × sqrt(H) 的样本既不算涨也不算
    # 跌，直接排除在命中率/IC/校准之外。阈值随 ATR 走而不是取固定 bp，才能同时
    # 适配高价股与低价股、放量段与地量段。sqrt(H) 是随机游走下累计振幅的标度。
    #
    # DEADZONE_ATR 实测保留比例（600028）：0.2→约 73%，0.3→约 54~62%，0.5→约 34~43%。
    # 取 0 即关闭中性带，退回「r > 0」的旧口径。
    FORECAST_DEADZONE_ATR: float = 0.3
    FORECAST_ATR_WINDOW:   int   = 14

    # 实时低波动闸门：校准表某一档里「真的走出有效波动」的样本占比低于此值时，
    # 说明因子落在这个区间时行情大概率原地不动，此时再谈涨跌概率没有意义，
    # 强制观望。中性带取 0.3 时全局有效波动率约 0.55，故 0.35 只拦明显偏静的档。
    FORECAST_MIN_MOVE_RATE: float = 0.35

    # ── 表态覆盖率（弃权 / abstention）──────────────────────────────────
    # 只在因子落进分布两端各 COVERAGE/2 时才给方向，中间一律弃权。
    #
    # 与中性带的区别（两者都在收窄样本，但性质完全不同，别混用）：
    #   中性带按「未来振幅够不够」筛，用到了未来信息，只能训练时用；
    #   覆盖率按「因子够不够极端」筛，只用当前信息，实时端可以照搬。
    # 所以把中性带调狠得到的高命中率是拿不到手的，覆盖率收窄得到的才是。
    #
    # 动机：600028 日线冠军因子分十档后，信号全部集中在两端——最低两档上涨占比
    # 0.369/0.400，最高两档 0.633/0.608，中间六档在 0.51~0.58 之间且不单调。
    # 强制对每根 bar 表态等于让中间那 60% 的噪声占掉命中率一半的分母。
    # 实测（H=5）：全覆盖 0.5655，覆盖 40% → 0.6178，20% → 0.6548，10% → 0.6895。
    #
    # 取 0.3 而不是实测更优的 0.2，是为单折样本量：每折验证段约 1213 根 ×
    # 63% 中性带 ≈ 764 个样本，取 20% 只剩 153 个，H=10 重叠后有效独立样本仅约
    # 15，单折奖励噪声过大；0.3 约 229 个（有效约 23），精度与稳定的折中。
    # 取 1.0 即关闭弃权，退回「因子高于中位数就看涨」的旧口径。
    FORECAST_COVERAGE: float = 0.3

    # ── Reward：Sortino 为主，IC 做门控 ──────────────────────────────────
    # IC_NEG_MULT 0.30→0.50：0.30 对反向因子惩罚过重，可能误杀非线性高收益因子。
    # 收益优先模式下，只要年化收益是正的，适当负 IC 可以接受。
    REWARD_ALPHA:      float = 1.0
    IC_GATE_THRESH:    float = 0.01
    IC_GATE_MULT:      float = 1.15
    IC_NEG_MULT:       float = 0.75   # 收益优先：不过度误杀反向/非线性高收益因子

    # ── FTMO 专属奖励模式 ─────────────────────────────────────────────
    # "standard": 收益+风险平衡（默认，原权重）
    # "ftmo":     FTMO 考试盘专属——年化收益权重 0.60→0.75，Calmar 0.05→0.10
    #             （控制 MDD 贴近 10% Max Loss 上限），其余指标权重下调。
    #             目标：在 10% Max Loss 约束下最大化年化收益，快速达标。
    # "forex":    外汇均值回归专属（2026-07-08）——
    #             降年化收益权重(0.80→0.25)、提IC权重(0.03→0.25)、
    #             新增反转奖励(0.20，奖励低/负因子自相关)和多空对称检查(0.15)。
    #             原因：外汇H1以震荡为主，趋势算子效果差，需引导模型偏好
    #             均值回归信号而非追涨杀跌。
    # "forecast": 纯预测（2026-08-10）——不模拟下单，只回答「未来 TARGET_HORIZON
    #             根 bar 更可能涨还是跌」。评分只含 IC、分段 IC 稳定性、方向命中率
    #             超基线部分、前后半段一致性；年化收益/Sortino/Calmar/换手/成本
    #             全部剔除。A 股 T+1 且只能做多，交易类指标既不可执行也会把搜索
    #             带偏到「恰好在历史行情下赚钱」的因子上。
    #             2026-08-11：命中率改为弃权口径（只统计因子进入 FORECAST_COVERAGE
    #             极端区间的样本），权重从 0.25 提到 0.40，IC 稳定性从 0.25 降到
    #             0.15。此前分数能在命中率不动的情况下靠 IC 稳定性一路走高。
    #             注意：该模式的 best_score 与其它模式不可比，需重新训练。
    REWARD_MODE:       str = "forecast"

    # ── 熵保护（大空间加强版）──────────────────────────────────────────
    # ENTROPY_COEFF_MAX 0.5→1.0：加倍探索压力，对抗大 vocab 的过早收敛。
    # ENTROPY_COLLAPSE_THRESH 改为相对阈值 0.15×ln(vocab)：大 vocab 最大熵更高
    #   （ln(131)≈4.87 vs ln(54)≈3.99），绝对阈值 0.5 不再合理。
    # ENTROPY_COLLAPSE_STEPS 15→40：给模型更长的自我恢复窗口，不急于重启。
    ENTROPY_COEFF_MAX:   float = 1.0
    ENTROPY_COEFF_POWER: float = 1.0  # 降低幂次，让低熵时系数更激进（原1.3）
    ENTROPY_COLLAPSE_THRESH: float = 0.15 * math.log(FORMULA_VOCAB.size)
    ENTROPY_COLLAPSE_STEPS:  int   = 20  # 更快检测坍塌并重启

    # ── 熵下限惩罚（Fix 1: H→0 时熵项归零问题）──────────────────────────
    # 当 H < ENTROPY_FLOOR_THRESH 时，加入固定惩罚 λ×(thresh-H)。
    # 这确保即使 mean_ent→0，loss 中仍有非零探索压力。
    ENTROPY_FLOOR:        bool  = True
    ENTROPY_FLOOR_THRESH: float = 1.0   # 熵低于此值时触发固定惩罚（提高介入时机）
    ENTROPY_FLOOR_LAMBDA: float = 5.0   # 惩罚强度系数（加大力度对抗坍塌）

    # ── Elite Replay ──────────────────────────────────────────────────
    ELITE_REPLAY_FRAC:  float = 0.25
    ELITE_POOL_SIZE:    int   = 60    # 30→60：大空间需要更大的精英记忆
    ELITE_REWARD_SCALE: float = 1.2

    # ── 坍塌重启（大空间加强版）─────────────────────────────────────────
    # MAX_RESTARTS 8→25→55、RESTART_NOISE 0.05→0.1→0.25：时间不敏感，多给机会+更强扰动。
    # 配合 engine.py：超过 MAX_RESTARTS 后不再 Early Stop，改为强扰动继续训练。
    # 2026-07-09: US100 训练 24/25 重启仍有突破，扩到 55 次。
    MAX_RESTARTS:   int   = 55
    RESTART_NOISE:  float = 0.25

    # ── 自适应噪声：Best 停滞时自动增大扰动 ─────────────────────────────
    # stagnation_window: 判断停滞的步数窗口
    # noise_min / noise_max: 噪声下界和上界
    # noise_boost: 停滞时噪声提升倍率
    ADAPTIVE_NOISE:      bool  = True
    STAGNATION_WINDOW:   int   = 500
    NOISE_MIN:           float = 0.15
    NOISE_MAX:           float = 0.60
    NOISE_BOOST_FACTOR:  float = 2.0   # noise += 0.2 * (stagnation / window)

    # ── 重启多样性（Fix 2: best_snapshot 吸引子效应）─────────────────────
    # 每 FULL_RESET_EVERY 次重启中，做 1 次完全随机初始化而非从 best_snapshot 恢复。
    FULL_RESET_EVERY:    int   = 3     # 每 3 次重启中第 3 次做 full reset

    # ── Reward baseline（Fix 3: 全负 batch 相对优选问题）──────────────────
    # 用 EMA baseline 替代 batch mean 计算 advantage，避免全负 batch 的问题。
    REWARD_EMA_BASELINE:     bool  = True
    REWARD_EMA_DECAY:        float = 0.95   # EMA 衰减系数
    REWARD_EMA_WARMUP:       int   = 10     # 前 N 步用 batch mean（EMA 未稳定）

    # ── 重启时部分重置参数：保留底层，扰动顶层 ───────────────────────────
    PARTIAL_RESET:       bool  = True
    PARTIAL_RESET_LAYERS: tuple = ("ln_f", "mtp_head", "head_critic", "blocks", "token_emb")

    # ── Elite Replay 衰减：旧 elite 采样权重随时间衰减 ──────────────────
    ELITE_DECAY:         bool  = True
    ELITE_DECAY_HALF_LIFE: int = 300   # 每 300 步旧 elite 权重减半

    # ── 多起点并行（Island）──────────────────────────────────────────────
    # 注意：Island 模式在 CPU 训练下会让总时间变成 N 倍（islands 串行），
    # 对于 index 这类大数组（T=32076）会变得极慢。当前默认关闭，保留配置开关。
    N_ISLANDS:              int   = 1
    MIGRATION_INTERVAL:     int   = 500
    MIGRATION_TOP_K:        int   = 5
    # island 默认关闭，避免用户误开导致速度爆炸

    # ── 因子去相关参数 ────────────────────────────────────────────────
    FACTOR_TOP_K:     int   = 25
    CORR_THRESHOLD:   float = 0.85
    CORR_PENALTY:     float = 0.8

    # ── Walk-Forward 折叠：折内切分 + 双侧 purge ────────────────────────
    # 2026-08-12 重写。旧实现（rolling window，fold_size = T // n_folds）有两个
    # 叠在一起的缺陷，实测 600028 M15（T=25600）：
    #   1. gap 永远被吞成 0。旧代码先用 fold_size = T // n_folds 把 T 分完，再判
    #      total_required = fold_size*n_folds + gap*(n_folds-1) > T。因为
    #      T - fold_size*n_folds 最多只有 n_folds-1 根，该判断几乎恒真，于是 gap
    #      被重算成 (T - fold_size*n_folds) // n_folds ≡ 0。WF_GAP 从未生效过。
    #   2. gap=0 时 val_start = train_end，而下一折 train_start = k*fold_size 正好
    #      等于本折 val_start，两段完全重合。实测 4 折里只有最后一折的 val 是真
    #      样本外，val_score 取四折均值 → 75% 被污染。连带后果是 engine.py 里
    #      「val < train*0.5 判过拟合」的门控形同虚设：两个分数算的是同一批 bar。
    #
    # 新布局把 T 切成 WF_N_FOLDS 个等长块，块内前 WF_TRAIN_RATIO 训练、后段验证：
    #   [ train | gap | val | gap ][ train | gap | val | gap ] ...
    # slice = (T - 2*K*gap) // K，stride = slice + 2*gap。
    # 保证：所有 train 区间与所有 val 区间的并集互不相交。
    #
    # 两侧都要留 gap：target_ret 用 log(open[t+1+H]/open[t+1]) 向前看 H 根，所以
    # train 尾部样本的答案会落进 val（需要 train→val 的 gap），val 尾部样本的答案
    # 也会落进下一折的 train（需要 val→train 的 gap——这一侧旧实现完全没考虑）。
    # 因此 gap 取 max(20, 2H)：既保留原先 H1 数据的经验值，又随 horizon 放大。
    #
    # 调整时同时检查：
    #   1. engine.py _build_walk_forward_folds 仍须维持 val_start == train_end + gap
    #      （tests/property/test_prop_engine.py 的 Property 10 依赖这条）
    #   2. slice 应 >> gap（建议 slice >= 5*gap）以保证 val 段有效
    #   3. 改动任一项都要同步 WF_SCHEME，否则旧 checkpoint 的 best_score 会被误当
    #      成可比的分数继续用
    WF_GAP:          int   = max(20, 2 * TARGET_HORIZON)
    WF_N_FOLDS:      int   = 4      # 折数。新语义：直接等于折数（旧实现是 n_folds-1）
    WF_TRAIN_RATIO:  float = 0.75   # 每块内训练段占比，其余留给验证段

    # 折叠口径版本号。写进 checkpoint 与校准表；加载 checkpoint 时不匹配就拒绝
    # 沿用旧的 best_score / best_formula / elite pool（分数跨口径不可比）。
    #   "intra_v1"：折内切分 + 双侧 purge（2026-08-12 起）
    # 此前的重叠口径没有这个字段，缺失即视为不匹配。
    WF_SCHEME:       str   = "intra_v1"

    # 评分口径版本号。与 WF_SCHEME 同样写进 checkpoint 与策略 JSON；加载
    # checkpoint 时**任一**不匹配就丢弃 best_score / best_formula / 精英池 /
    # 因子池（跨口径的分数不可比，沿用会让冠军永远刷不过旧分数）。
    #   "fc_v2"：2026-08-14 起。相对 fc_v1 的改动：
    #     1. 折内乘子只剩「方向翻转→0.1」，去掉 min(1.2,1+|ic_val|) 的 IC 二次
    #        计价与 ×0.5 分支；反号判定要求两段 IC 各自越过自己的噪声地板
    #     2. _ic_noise_floor 按 horizon 折算成有效样本数
    #     3. 验证段命中率改用**训练段**切点，单侧开口不足时按无条件基准率填充
    #     4. 目标函数从四项砍到两项：0.30*ic_score + 0.40*hit_score（和 0.70，
    #        不归一化），ic_stab 与 consist 已证实测不出东西，删除
    #   "fc_v1"：此前的四项加权 + 2.4 倍乘子区间。没有这个字段即视为 fc_v1。
    FORECAST_SCORE_VERSION: str = "fc_v2"

    # ── 公式结构约束（2026-07-05 新增）──────────────────────────────────
    # 背景：index 组因子因 TS_RANK 连续使用退化为 beta 因子（91.8% 做多），
    # 前半段市场跌亏钱、后半段市场涨赚钱，不是 alpha 而是 beta。
    # 对策：在采样阶段禁止恒正算子链，在评分阶段添加 beta 中性 + 前后一致性奖惩。
    ENABLE_FORMULA_STRUCTURE_CONSTRAINT: bool = True   # 总开关
    BETA_NEUTRAL_PENALTY:     bool  = True             # 多空比例失衡惩罚
    HALF_CONSISTENCY_BONUS:   bool  = True             # 前后一致性奖惩
    BETA_NEUTRAL_THRESH:      float = 0.85             # 超过此比例同方向触发重罚
    BETA_NEUTRAL_LIGHT_THRESH: float = 0.70            # 轻度失衡阈值

    # ── 并行评估（已实测关闭）──────────────────────────────────────────
    # 曾尝试将 Part C 公式评估并行化到 ThreadPoolExecutor，设想 PyTorch CPU
    # 算子释放 GIL 可多线程并行。但基准测试（8 逻辑核，5 品种，T=6000）证明
    # 并行反而更慢：
    #   串行(intra=8)          21.8 s/步   ← 最快
    #   并行 8 workers×8 intra  33.9 s/步   (+55%)
    #   并行 4 workers×2 intra  36.7 s/步   (+69%)
    #   并行 8 workers×1 intra  >60 s/步    (更差)
    # 根因：每条公式的 Python 编排（遍历 WF 折、.item()、IC、惩罚）全程持 GIL，
    # 释放 GIL 的张量核算子太小，收益抵不过线程池 + 线程超订阅开销；串行下
    # 每个算子用满 intra-op 线程池反而最高效。故保持 False。
    # 串行回退路径复用 _eval_formula_task，逻辑与并行完全一致，仅执行方式不同。
    # 下面两项只在 PARALLEL_EVAL=True 时被 engine._init_parallel_eval 读取，
    # 而它仅由 AlphaEngine.__init__ 在该开关为真时调用。当前开关为 False，
    # 所以这两项是死配置：改它们不会影响线程数。真正生效的是 engine.py 顶部
    # 的 torch.set_num_threads（默认逻辑处理器数，可用 OMP_NUM_THREADS 覆盖）。
    PARALLEL_EVAL:        bool = False
    EVAL_WORKERS:         int  = 0    # 0=auto (logical cpus, cap 8)
    EVAL_INTRA_THREADS:   int  = 0    # 0=auto (logical cpus)
