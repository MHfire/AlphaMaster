"""预测质量验收：读预测体检报告，逐项判定这轮训练有没有真的变准。

弃权改造（TARGET_HORIZON 10 + FORECAST_COVERAGE 0.3 + 弃权式命中率）之后，
best_score 与改造前不可比，必须换一套指标来判断训练成没成功。本脚本把
backtest_output/forecast_report.json 里的数字按验收标准逐条打分。

判定的是**验证段**（walk-forward 的 out-of-sample 片段），不是训练段；
切点也一律取自各折训练段，与实时端的处境一致。

用法:
    python scripts/check_forecast_quality.py
        # 读现成的 backtest_output/forecast_report.json

    python scripts/check_forecast_quality.py --run
        # 先跑一次预测体检再判（需要 strategies/ 下有训练好的策略）

    python scripts/check_forecast_quality.py --run --strategy-file strategies/best_SH600028_D1.json
    python scripts/check_forecast_quality.py --report path/to/forecast_report.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_REPORT = ROOT / "backtest_output" / "forecast_report.json"

# 改造前（H=5、全覆盖、旧评分）600028 日线的实测水平，用来看这轮有没有进步。
# 注意 0.5655 是全覆盖口径，与 balanced_cond 不同口径，只作参照不作达标线。
BASELINE_FULL_HIT = 0.5655

PASS, WARN, FAIL, SKIP = "达标", "观察", "不达标", "跳过"
_MARK = {PASS: "[OK]  ", WARN: "[??]  ", FAIL: "[FAIL]", SKIP: "[--]  "}


class Check:
    """一条验收项：名字、实测值、判定、以及这个判定意味着什么。"""

    def __init__(self, name: str, value: str, verdict: str, note: str) -> None:
        self.name, self.value, self.verdict, self.note = name, value, verdict, note


def _fmt(v: float | None, nd: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def check_symbol(sym: str, st: dict) -> list[Check]:
    """对单个品种跑全部验收项。"""
    hit = st.get("hit") or {}
    out: list[Check] = []

    # ---- 1. 表态命中率：这轮改造的主目标 ----
    cond = hit.get("balanced_cond")
    if cond is None:
        out.append(Check(
            "表态命中率", "n/a", FAIL,
            "报告里没有 balanced_cond：说明验证段某一侧一次都没表态，"
            "因子退化成常数或开口率被压到 0。这轮训练作废。",
        ))
    else:
        v = PASS if cond >= 0.65 else (WARN if cond >= 0.60 else FAIL)
        out.append(Check(
            "表态命中率", _fmt(cond), v,
            "只在因子进入两端极值区（开口）时才表态的平衡准确率，基线 0.5。"
            f" ≥0.65 达标，0.60~0.65 观察，<0.60 说明弃权没换来精度。",
        ))

    # ---- 2. 统计显著性：命中率高会不会只是样本少碰巧 ----
    p = hit.get("p_value_cond")
    n_calls = hit.get("n_calls") or 0
    if p is None:
        out.append(Check("显著性 p 值", "n/a", SKIP, "无表态样本，测不了。"))
    else:
        v = PASS if p < 0.01 else (WARN if p < 0.05 else FAIL)
        out.append(Check(
            "显著性 p 值", f"{p:.2e}", v,
            "已按 horizon 折算过重叠窗口导致的样本膨胀。"
            " <0.01 达标；>0.05 说明高命中率可能是噪声。",
        ))
    v = PASS if n_calls >= 300 else (WARN if n_calls >= 100 else FAIL)
    out.append(Check(
        "表态样本数", str(n_calls), v,
        "验证段里真正表了态的 bar 数。<100 时命中率数字本身不可信。",
    ))

    # ---- 3. 开口率：训练段切点套到验证段还准不准 ----
    cov_t = st.get("coverage") or hit.get("coverage")
    cov_a = hit.get("coverage_actual")
    if cov_a is None or cov_t is None:
        out.append(Check("开口率", "n/a", SKIP, "报告缺字段。"))
    else:
        drift = abs(cov_a - cov_t)
        v = PASS if drift <= 0.08 else (WARN if drift <= 0.15 else FAIL)
        out.append(Check(
            "开口率", f"{cov_a:.3f} (标称 {cov_t:.2f})", v,
            "训练段定的切点搬到验证段后实际开口的比例。偏离标称值 >0.15 "
            "说明因子分布在漂移，实时端的开口频率会和训练时对不上。",
        ))

    # ---- 4. 两侧均衡：是真会判方向，还是单边押注 ----
    a_up, a_dn = hit.get("acc_on_long_call"), hit.get("acc_on_short_call")
    if a_up is None or a_dn is None:
        out.append(Check("两侧均衡", "n/a", SKIP, "无表态样本。"))
    else:
        gap = abs(a_up - a_dn)
        worst = min(a_up, a_dn)
        # 光看差距会把「两侧双双平庸」判成完美均衡：52%/52% 差距为 0，却是
        # 两边都不会判方向。所以差距与下限要同时满足，取两者里更差的判定。
        v_gap = PASS if gap <= 0.12 else (WARN if gap <= 0.20 else FAIL)
        v_floor = PASS if worst >= 0.60 else (WARN if worst >= 0.55 else FAIL)
        v = FAIL if FAIL in (v_gap, v_floor) else (
            WARN if WARN in (v_gap, v_floor) else PASS
        )
        out.append(Check(
            "两侧均衡", f"说涨准 {a_up:.3f} / 说跌准 {a_dn:.3f}"
                        f"（差距 {gap:.3f}，弱侧 {worst:.3f}）", v,
            "两边差距 >0.20 说明模型只是在押一个方向，"
            "另一边的表态是拿来凑数的，实盘会单边亏。"
            " 弱侧还要 ≥0.60：差距为 0 也可能是两边都在掷硬币。",
        ))

    # ---- 4b. 分侧开口数：有没有一侧几乎不开口 ----
    c_up, c_dn = hit.get("n_long_calls"), hit.get("n_short_calls")
    if c_up is None or c_dn is None:
        out.append(Check(
            "分侧开口数", "n/a", SKIP,
            "报告缺 n_long_calls/n_short_calls，是补上这两个字段之前的旧报告。",
        ))
    else:
        few = min(c_up, c_dn)
        v = PASS if few >= 100 else (WARN if few >= 30 else FAIL)
        out.append(Check(
            "分侧开口数", f"看涨 {c_up} / 看跌 {c_dn}", v,
            "某一侧开口过少时，那一侧的精确率只是几次巧合。"
            " 训练端遇到同样情况会把该侧按无条件基准率填充"
            "（见 MT5Backtest._hit_rate），等于那一半分数根本没被测量。",
        ))

    # ---- 5. 弃权到底有没有用：与全覆盖口径对比 ----
    full = hit.get("balanced")
    if cond is not None and full is not None:
        lift = cond - full
        v = PASS if lift >= 0.04 else (WARN if lift >= 0.01 else FAIL)
        out.append(Check(
            "弃权增益", f"{lift:+.4f} (全覆盖 {full:.4f})", v,
            "表态命中率减去对每根 bar 都表态的命中率。这就是「闭嘴」换来的精度。"
            " <0.01 说明因子的预测力不集中在极值区，弃权是白费的。",
        ))
        v2 = PASS if full >= BASELINE_FULL_HIT else WARN
        out.append(Check(
            "全覆盖同口径对比", f"{full:.4f} (改造前 {BASELINE_FULL_HIT:.4f})", v2,
            "与改造前唯一可比的量。低于改造前不算失败（目标已换成表态命中率），"
            "但两个都低就是这轮公式本身差。",
        ))

    # ---- 6. IC 与单调性：命中率之外的独立佐证 ----
    ic = st.get("ic")
    n = hit.get("n_samples") or st.get("n_samples") or 0
    if ic is None:
        out.append(Check("IC", "n/a", SKIP, "报告缺字段。"))
    else:
        floor = 2.0 / max(1.0, (max(n, 1) / max(1, st.get("horizon") or 1)) ** 0.5)
        v = PASS if abs(ic) >= floor else WARN
        out.append(Check(
            "IC", f"{ic:+.4f} (噪声地板 {floor:.4f})", v,
            "因子与未来收益的相关系数。低于噪声地板说明相关性和随机数没区别。",
        ))
    dec = st.get("deciles") or {}
    mono = dec.get("monotonicity")
    rows = dec.get("bins") or []
    n_bins = dec.get("n_bins") or len(rows)
    if mono is None:
        out.append(Check(
            "分档单调性", "n/a", SKIP,
            "档位不足 3 档，测不出来。含 IF_GT 等比较算子的公式输出是阶梯状的，"
            "属正常现象，不是失败。",
        ))
    else:
        v = PASS if mono >= 0.6 else (WARN if mono >= 0.3 else FAIL)
        out.append(Check(
            "分档单调性", f"{mono:.3f}（实际 {n_bins} 档）", v,
            f"因子分档后「档位越高未来收益越高」的秩相关。"
            f"IC 高但不单调说明相关性只来自少数极端样本，实时端会踩空。"
            f" 注意标称是十档但等频分位点会因取值重复而合并，"
            f"这轮实际只有 {n_bins} 档——秩相关是在这 {n_bins} 个点上算的。",
        ))

    # ---- 6b. 单调性那个标量掩盖了什么：倒挂幅度与档内样本失衡 ----
    if len(rows) >= 3:
        mr = [r.get("mean_ret", 0.0) for r in rows]
        ns = [r.get("n", 0) or 0 for r in rows]
        inv = max([mr[i] - mr[i + 1] for i in range(len(mr) - 1)] + [0.0])
        spread = abs(dec.get("top_minus_bottom") or 0.0)
        ratio = inv / spread if spread > 0 else None
        if ratio is None:
            out.append(Check("相邻档倒挂", "n/a", SKIP, "首尾档收益差为 0，没法归一。"))
        else:
            v = PASS if ratio <= 0.25 else (WARN if ratio <= 0.50 else FAIL)
            out.append(Check(
                "相邻档倒挂", f"最大回退 {inv:.5f}，占首尾差 {ratio:.1%}", v,
                "秩相关是个标量，0.75 这样的分数可以由「一处严重倒挂」或"
                "「整体略微不齐」造成，两者含义完全不同。这一项直接量最坏的那"
                "一步倒退有多大。600028 H1 五轮实测在 2%~19% 之间，所以这是一道"
                "防止将来恶化的护栏，不是用来重判那五轮的。",
            ))
        if min(ns) > 0:
            imb = max(ns) / min(ns)
            # 只警告不判死：档内失衡说明因子取值粘、等频分位点重合，这解释了
            # 为什么单调性不可靠，但它本身不构成「不能上线」。
            v = PASS if imb <= 2.0 else WARN
            out.append(Check(
                "档内样本均衡", f"最大/最小 = {max(ns)}/{min(ns)} = {imb:.1f}x", v,
                "等频分档本应各档样本相当（比值≈1）。比值大说明因子取值大量重复，"
                "分位点被挤到一起——TS_MIN/TS_MAX 这类「地板型」算子最容易造成"
                "这种粘滞。此时上面那个单调性要打折扣看。",
            ))

    # ---- 7. 校准表：实时端换算概率的依据 ----
    cal = st.get("calibration") or {}
    e_lo, e_hi = cal.get("edge_lo"), cal.get("edge_hi")
    if e_lo is None or e_hi is None:
        out.append(Check(
            "校准表开口边界", "缺失", FAIL,
            "没有 edge_lo/edge_hi，实时端的弃权闸门会整个失效（退化成永远表态）。",
        ))
    else:
        v = PASS if e_hi > e_lo else FAIL
        out.append(Check(
            "校准表开口边界", f"[{e_lo:.4f}, {e_hi:.4f}]", v,
            "实时端只有因子跌破 edge_lo 或涨过 edge_hi 才表态。"
            "上下界重合说明因子取值太集中，闸门形同虚设。",
        ))

    # ---- 8. 分段稳健性：是不是只在某一种行情里有效 ----
    out.append(_check_regimes(st))

    # ---- 9. 分数背离：分数说好，报告说一般 ----
    out.extend(_check_divergence(sym, st))

    return out


def _check_regimes(st: dict) -> Check:
    """行情分段与波动分段里都不能跌破掷硬币。

    这是本脚本此前最大的盲区：600028 H1 实测有整轮因子在下跌段只有 48.69% /
    49.31%（IC 约等于 0），却因为上涨段和震荡段拉高了总平均而全项通过。实时端
    不会挑行情，某一段掷硬币就意味着那段时间里全是瞎报。

    判据只用 balanced，不用分段 IC：单段 n_move 只有 200~500，按 horizon 折算后
    IC 噪声地板是 0.28~0.41，而真实因子的单段 IC 在 0.07~0.34——实测 5 轮 × 6 组
    共 30 个组合里能过地板的只有 3 个，拿它当判据等于全拒。

    balanced 为 None 的组（样本不足或单侧为空）属于「无法判定」，跳过不计。
    """
    groups = (st.get("regimes") or []) + (st.get("vol_regimes") or [])
    scored = [
        (str(g.get("regime") or g.get("vol_regime") or "?"), g["balanced"], g)
        for g in groups if g.get("balanced") is not None
    ]
    if not scored:
        return Check(
            "分段稳健性", "n/a", SKIP,
            "报告里没有 regimes/vol_regimes，或每一组的样本都不足以判定。",
        )
    name, worst, row = min(scored, key=lambda x: x[1])
    skipped = len(groups) - len(scored)
    v = FAIL if worst < 0.5 else (WARN if worst < 0.52 else PASS)
    ic = row.get("ic")
    tail = f"，共 {len(scored)} 组可判" + (f"、{skipped} 组样本不足" if skipped else "")
    return Check(
        "分段稳健性",
        f"最弱 {name} 段 {worst:.2%}"
        f"（IC {ic:+.4f}，n={row.get('n_move')}）{tail}" if ic is not None
        else f"最弱 {name} 段 {worst:.2%}{tail}",
        v,
        "把验证段按行情（上涨/震荡/下跌）与波动（低/中/高）各分三组，"
        "每组内以该组因子中位数为界算平衡准确率。"
        " 任何一组 <0.5 即不达标：实时端不会挑行情，那一段就是在瞎报。"
        " 训练端的冠军准入已经用同一条判据把关"
        "（见 AlphaEngine._check_regime_robustness），"
        "所以这里报不达标通常意味着报告与训练用的不是同一批数据或同一个口径。",
    )


def _check_divergence(sym: str, st: dict) -> list[Check]:
    """分数与报告背离：评分函数被钻空子的直接特征。

    五轮实测里最该报警的信号，恰恰是 best_score 一路涨而表态命中、弃权增益、
    p 值一路跌。任何单项检查都看不见这件事，因为它是**两个体系之间**的矛盾。
    """
    out: list[Check] = []
    meta = _load_strategy_meta(sym)
    if meta is None:
        out.append(Check(
            "分数口径", "n/a", SKIP,
            f"没找到 {sym} 对应的策略 JSON，或它没有 forecast_score_version 字段"
            f"（fc_v1 时代的旧产物，分数与当前口径不可比，跳过而不是照单比较）。",
        ))
        return out

    ver, best, train = (
        meta.get("forecast_score_version"),
        meta.get("best_score"),
        meta.get("train_score"),
    )
    out.append(Check(
        "分数口径", f"{ver}，验证段分数 {best:.4f}" if best is not None else str(ver),
        PASS,
        "评分口径版本。跨版本的 best_score 不可比，"
        "换代时 load_checkpoint 会主动丢弃旧分数。",
    ))

    if train is None:
        out.append(Check(
            "训练/验证分数落差", "n/a", SKIP,
            "策略 JSON 里没有 train_score，是补上这个字段之前的旧产物。",
        ))
    else:
        gap = (best or 0.0) - train
        # forecast 模式下训练段分数常年为负而验证段上到 1.4，这个落差不是
        # 「泛化得好」，而是两段的样本结构不同（训练段长 3 倍、切点在自己身上
        # 拟合）。engine 里那道 val < train*0.5 的过拟合门控因为 train_score
        # 极少 >0.5 而基本不触发，这里补上可见性。
        v = WARN if (train < 0 and (best or 0.0) > 0.5) else PASS
        out.append(Check(
            "训练/验证分数落差",
            f"训练 {train:+.4f} → 验证 {best:+.4f}（落差 {gap:+.4f}）", v,
            "验证段分数远高于训练段不代表泛化好。训练段更长、切点又是在它自己"
            "身上定的，两段口径本就不同。"
            " 训练段为负而验证段很高时，说明分数主要来自两段的结构差异而不是"
            "因子的预测力，engine 那道 val<train*0.5 的过拟合门控在这种情况下"
            "也不会触发。",
        ))
    return out


def _load_strategy_meta(sym: str) -> dict | None:
    """找该品种的策略 JSON；缺评分口径版本的旧文件一律当成找不到。

    文件名、报告里的键、JSON 里的 symbol 字段三者未必一致（实测文件叫
    best_SH600028_H1.json、字段却是 "600028"），所以按去掉交易所前缀后的数字
    部分匹配，文件名和 symbol 字段命中任一即可。
    """
    def _core(s: str) -> str:
        return s.split("_")[0].upper().removeprefix("SH").removeprefix("SZ")

    want = _core(sym)
    for p in sorted((ROOT / "strategies").glob("best_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(d, dict) or not d.get("forecast_score_version"):
            continue
        if want in p.stem.upper() or _core(str(d.get("symbol") or "")) == want:
            return d
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="预测质量验收")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="预测体检报告路径")
    ap.add_argument("--run", action="store_true", help="先跑一次预测体检")
    ap.add_argument("--strategy-file", default=None, help="配合 --run 指定策略文件")
    args = ap.parse_args()

    if args.run:
        cmd = [sys.executable, str(ROOT / "run_backtest.py"), "--mode", "forecast"]
        if args.strategy_file:
            cmd += ["--strategy-file", args.strategy_file]
        print("[运行] " + " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        if rc != 0:
            print(f"[错误] 预测体检失败，退出码 {rc}")
            return rc

    path = Path(args.report)
    if not path.exists():
        print(f"[错误] 找不到报告 {path}，先跑 --run 或 "
              f"python run_backtest.py --mode forecast")
        return 1

    report = json.loads(path.read_text(encoding="utf-8"))
    symbols = report.get("symbols") or {}
    if not symbols:
        print("[错误] 报告里没有品种数据。")
        return 1

    n_fail = n_warn = 0
    for sym, st in symbols.items():
        hz, cov = st.get("horizon"), st.get("coverage")
        print(f"\n{'=' * 78}")
        print(f"  {sym}   预测跨度 {hz} 根   标称开口率 {cov}   "
              f"验证段 {st.get('n_samples')} 根 / {st.get('n_folds')} 折")
        print("=" * 78)
        for c in check_symbol(sym, st):
            print(f"\n{_MARK[c.verdict]} {c.name}: {c.value}")
            for line in c.note.split("。"):
                if line.strip():
                    print(f"         {line.strip()}。")
            n_fail += c.verdict == FAIL
            n_warn += c.verdict == WARN

    print(f"\n{'=' * 78}")
    if n_fail:
        print(f"  结论：{n_fail} 项不达标、{n_warn} 项待观察 —— 这轮训练不能上线")
    elif n_warn:
        print(f"  结论：全部通过，{n_warn} 项待观察 —— 可以上线，留意上面的观察项")
    else:
        print("  结论：全部达标 —— 可以上线")
    print("=" * 78)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
