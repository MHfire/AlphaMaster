"""训练产物命名规则（唯一真源）。

产物键 key = {canonical_symbol}_{TIMEFRAME}，例如 SH600028_M15、EURUSD_H1。

  - A 股代码带交易所前缀：600028 → SH600028、000001 → SZ000001、430047 → BJ430047
  - 非 A 股品种不加前缀，仅追加周期：EURUSD_H1、XAUUSD_M15
  - 文件名安全化："." 换 "_"（US30.cash → US30_cash）
  - 周期未知时退化为不含周期的旧命名，保证分组策略（best_group_forex.json）不受影响

本模块仅依赖标准库，可被数据源 / 训练 / Web 任意一侧导入。
"""
from __future__ import annotations

import re
from pathlib import Path

# 项目统一的周期标签
CANONICAL_TIMEFRAMES: tuple[str, ...] = ("M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1")

# 文件名周期后缀别名 → 规范标签（键为小写、去掉 - 与 _）
TIMEFRAME_ALIASES: dict[str, str] = {
    # M1
    "m1": "M1",
    "1m": "M1",
    "1min": "M1",
    "min1": "M1",
    # M5
    "m5": "M5",
    "5m": "M5",
    "5min": "M5",
    "min5": "M5",
    # M15
    "m15": "M15",
    "15m": "M15",
    "15min": "M15",
    "min15": "M15",
    # M30
    "m30": "M30",
    "30m": "M30",
    "30min": "M30",
    "min30": "M30",
    # H1
    "h1": "H1",
    "1h": "H1",
    "60m": "H1",
    "60min": "H1",
    "min60": "H1",
    "60": "H1",
    # H4
    "h4": "H4",
    "4h": "H4",
    "240m": "H4",
    "240min": "H4",
    "min240": "H4",
    "240": "H4",
    # D1
    "d1": "D1",
    "1d": "D1",
    "day": "D1",
    "daily": "D1",
    "1440m": "D1",
    "1440min": "D1",
    # W1
    "w1": "W1",
    "1w": "W1",
    "week": "W1",
    "weekly": "W1",
    # MN1（月线）— 不能用裸 "1m"，它已映射到 M1
    "mn1": "MN1",
    "1mo": "MN1",
    "1mon": "MN1",
    "month": "MN1",
    "monthly": "MN1",
}

# MT5 TIMEFRAME_* 常量 → 规范周期标签（MT5 在线训练用）
MT5_TIMEFRAME_CODES: dict[int, str] = {
    1: "M1",
    5: "M5",
    15: "M15",
    30: "M30",
    16385: "H1",
    16388: "H4",
    16408: "D1",
    32769: "W1",
    49153: "MN1",
}

# 交易所前缀（用于识别已带前缀的代码）
EXCHANGE_PREFIXES: tuple[str, ...] = ("SH", "SZ", "BJ")

_ASHARE_CODE_RE = re.compile(r"^\d{6}$")


def normalize_timeframe(token: str | None) -> str | None:
    """把周期别名归一为规范标签（M1/M5/.../MN1）；无法识别返回 None。"""
    raw = (token or "").strip()
    if not raw:
        return None
    key = raw.lower().replace("-", "").replace("_", "")
    if key in TIMEFRAME_ALIASES:
        return TIMEFRAME_ALIASES[key]
    upper = raw.upper()
    if upper in CANONICAL_TIMEFRAMES:
        return upper
    return None


def timeframe_from_mt5(constant: int | None) -> str | None:
    """MT5 TIMEFRAME_* 常量 → 规范周期标签；未知常量返回 None。"""
    try:
        return MT5_TIMEFRAME_CODES.get(int(constant))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def resolve_ashare_market(symbol: str | None) -> tuple[str, str] | None:
    """A 股代码 → (交易所前缀, 纯代码)；非 A 股返回 None。

    判定规则与通达信数据源保持一致（本函数即那份规则的唯一实现）：
      - 002/003/300/301 → 深市中小板 / 创业板
      - 60/688/689      → 沪市主板 / 科创板
      - 5x / 9x / 11 / 13 → 沪市基金 / B 股 / 转债
      - 399xxx          → 深证指数
      - 43/83/87/88     → 北交所
      - 000xxx 等歧义代码：以用户写的 sh/sz 前缀为准，无前缀默认深市
    """
    raw = (symbol or "").strip().upper()
    if not raw:
        return None

    prefix = ""
    if len(raw) > 2 and raw[:2] in EXCHANGE_PREFIXES:
        prefix, pure = raw[:2], raw[2:]
    else:
        pure = raw

    if not _ASHARE_CODE_RE.match(pure):
        return None

    # 无歧义代码：按代码本身判定，忽略用户写错的前缀
    if pure.startswith(("002", "003", "300", "301")):
        return "SZ", pure
    if pure.startswith(("60", "688", "689")):
        return "SH", pure
    if pure[:1] in ("5", "9") or pure.startswith(("11", "13")):
        return "SH", pure
    if pure.startswith("399"):
        return "SZ", pure
    if pure.startswith(("43", "83", "87", "88")):
        return "BJ", pure

    # 歧义代码（如 000001 既可能是上证指数也可能是深市股票）：前缀优先，否则深市
    if prefix:
        return prefix, pure
    return "SZ", pure


def is_ashare(symbol: str | None) -> bool:
    return resolve_ashare_market(symbol) is not None


def safe_name(text: str | None) -> str:
    """文件名安全化：把 "." 换成 "_"（US30.cash → US30_cash）。"""
    return str(text or "").replace(".", "_")


def canonical_symbol(symbol: str | None) -> str:
    """归一品种名：A 股加交易所前缀，其余原样（仅做文件名安全化）。"""
    market = resolve_ashare_market(symbol)
    if market:
        return f"{market[0]}{market[1]}"
    return safe_name(symbol).strip()


def artifact_key(symbol: str | None, timeframe: str | None = None) -> str:
    """产物键：{canonical_symbol}_{TF}；周期未知时退化为 canonical_symbol。"""
    base = canonical_symbol(symbol)
    tf = normalize_timeframe(timeframe)
    if not base:
        return ""
    if not tf:
        return base
    return f"{base}_{tf}"


def legacy_keys(symbol: str | None) -> list[str]:
    """旧命名使用的键（无交易所前缀、无周期），用于读取兜底。"""
    raw = str(symbol or "").strip()
    out: list[str] = []
    for key in (raw, safe_name(raw)):
        if key and key not in out:
            out.append(key)
    return out


def parse_artifact_key(stem: str | None) -> tuple[str, str | None]:
    """产物键 → (品种, 周期)；无周期后缀时周期为 None。

    注意：文件名做过安全化，US30_cash_H1 解析出的品种是 "US30_cash"，
    需要原始品种名时应以策略 JSON 里的 symbol 字段为准。
    """
    raw = str(stem or "").strip()
    if not raw:
        return "", None
    if "_" not in raw:
        return raw, None
    head, tail = raw.rsplit("_", 1)
    if head and tail.upper() in CANONICAL_TIMEFRAMES:
        return head, tail.upper()
    return raw, None


def strategy_filename(symbol: str | None, timeframe: str | None = None) -> str:
    """strategies/ 下的最优策略文件名，如 best_SH600028_M15.json。"""
    return f"best_{artifact_key(symbol, timeframe)}.json"


def legacy_strategy_filenames(symbol: str | None) -> list[str]:
    return [f"best_{key}.json" for key in legacy_keys(symbol)]


def strategy_glob(symbol: str | None) -> str:
    """该品种所有周期的策略 glob，如 best_SH600028_*.json。"""
    return f"best_{artifact_key(symbol, None)}_*.json"


def checkpoint_filename(symbol: str | None, timeframe: str | None, step: int) -> str:
    """检查点文件名，如 ckpt_SH600028_M15_step_0060.pt。"""
    key = artifact_key(symbol, timeframe)
    tag = f"_{key}" if key else ""
    return f"ckpt{tag}_step_{max(0, int(step)):04d}.pt"


def checkpoint_pattern(symbol: str | None, timeframe: str | None = None) -> str:
    """检查点 glob 模式，如 ckpt_SH600028_M15_step_*.pt。"""
    key = artifact_key(symbol, timeframe)
    tag = f"_{key}" if key else ""
    return f"ckpt{tag}_step_*.pt"


def legacy_checkpoint_patterns(symbol: str | None) -> list[str]:
    return [f"ckpt_{key}_step_*.pt" for key in legacy_keys(symbol)]


def history_filename(symbol: str | None, timeframe: str | None = None) -> str:
    """训练曲线文件名，如 training_history_SH600028_M15.json。"""
    return f"training_history_{artifact_key(symbol, timeframe)}.json"


def legacy_history_filenames(symbol: str | None) -> list[str]:
    return [f"training_history_{key}.json" for key in legacy_keys(symbol)]


def export_filename(
    symbol: str | None,
    timeframe: str | None,
    step: int,
    score: float | None = None,
) -> str:
    """策略导出文件名，如 strategy_SH600028_M15_step0060_score2.4264.json。"""
    key = artifact_key(symbol, timeframe)
    step_part = f"step{max(0, int(step)):04d}"
    if score is not None:
        return f"strategy_{key}_{step_part}_score{float(score):.4f}.json"
    return f"strategy_{key}_{step_part}.json"


def export_glob(symbol: str | None, timeframe: str | None = None) -> str:
    """策略导出快照 glob，如 strategy_SH600028_M15_*.json。"""
    return f"strategy_{artifact_key(symbol, timeframe)}_*.json"


# ── 读取兜底：新命名优先，找不到才回落到旧命名 ──────────────────────────────

def step_from_checkpoint_name(path: str | Path) -> int:
    m = re.search(r"_step_(\d+)\.pt$", Path(path).name, re.IGNORECASE)
    return int(m.group(1)) if m else 0


def find_checkpoints(
    directory: str | Path,
    symbol: str | None,
    timeframe: str | None = None,
    *,
    include_legacy: bool = True,
) -> list[Path]:
    """按步数升序返回检查点；新命名为空时回落到旧命名。"""
    base = Path(directory)
    if not base.is_dir():
        return []
    groups = [[checkpoint_pattern(symbol, timeframe)]]
    if include_legacy:
        groups.append(legacy_checkpoint_patterns(symbol))
    for patterns in groups:
        found: list[Path] = []
        for pattern in patterns:
            found.extend(p for p in base.glob(pattern) if p.is_file())
        unique = sorted(set(found), key=lambda p: (step_from_checkpoint_name(p), p.name))
        if unique:
            return unique
    return []


def find_strategy_file(
    directory: str | Path,
    symbol: str | None,
    timeframe: str | None = None,
    *,
    include_legacy: bool = True,
) -> Path | None:
    """返回该品种 + 周期的策略文件；新命名不存在时回落到旧命名。"""
    base = Path(directory)
    names = [strategy_filename(symbol, timeframe)]
    if include_legacy:
        names.extend(legacy_strategy_filenames(symbol))
    for name in names:
        path = base / name
        if path.is_file():
            return path
    # 周期未知时（例如 Web 当前选中的数据文件是别的品种）取该品种最新的一份，
    # 否则明明训练过却会报"未找到策略"。指定了周期就绝不跨周期取。
    if timeframe is None and include_legacy and base.is_dir():
        candidates = sorted(
            (p for p in base.glob(strategy_glob(symbol)) if p.is_file()),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        if candidates:
            return candidates[-1]
    return None


def find_history_file(
    directory: str | Path,
    symbol: str | None,
    timeframe: str | None = None,
    *,
    include_legacy: bool = True,
) -> Path | None:
    """返回训练曲线文件；新命名不存在时回落到旧命名。"""
    base = Path(directory)
    names = [history_filename(symbol, timeframe)]
    if include_legacy:
        names.extend(legacy_history_filenames(symbol))
    for name in names:
        path = base / name
        if path.is_file():
            return path
    return None
