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
        v = PASS if gap <= 0.12 else (WARN if gap <= 0.20 else FAIL)
        out.append(Check(
            "两侧均衡", f"说涨准 {a_up:.3f} / 说跌准 {a_dn:.3f}", v,
            "两边差距 >0.20 说明模型只是在押一个方向，"
            "另一边的表态是拿来凑数的，实盘会单边亏。",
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
    mono = (st.get("deciles") or {}).get("monotonicity")
    if mono is None:
        out.append(Check(
            "分档单调性", "n/a", SKIP,
            "档位不足 3 档，测不出来。含 IF_GT 等比较算子的公式输出是阶梯状的，"
            "属正常现象，不是失败。",
        ))
    else:
        v = PASS if mono >= 0.6 else (WARN if mono >= 0.3 else FAIL)
        out.append(Check(
            "分档单调性", _fmt(mono, 3), v,
            "因子分十档后「档位越高未来收益越高」的秩相关。"
            "IC 高但不单调说明相关性只来自少数极端样本，实时端会踩空。",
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

    return out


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
