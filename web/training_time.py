"""Per-symbol cumulative training session durations for the Web UI."""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.naming import artifact_key, legacy_keys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"

_lock = threading.Lock()
_backfilled: set[str] = set()


def _stats_keys(symbol: str, timeframe: str | None = None) -> list[str]:
    """统计文件的候选键：新命名（含交易所前缀与周期）优先，其次旧命名。"""
    keys = [artifact_key(symbol, timeframe)]
    for key in legacy_keys(symbol):
        if key not in keys:
            keys.append(key)
    return [k for k in keys if k]


def _stats_path(symbol: str, timeframe: str | None = None) -> Path:
    """写入用路径（新命名）；旧命名文件仍会在读取时被合并。"""
    return PROJECT_ROOT / f"training_time_{artifact_key(symbol, timeframe)}.json"


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _duration_seconds(started_at: str, finished_at: str | None) -> int:
    start = _parse_iso(started_at)
    if start is None:
        return 0
    end = _parse_iso(finished_at) if finished_at else datetime.now(timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return max(0, int((end - start).total_seconds()))


def _load(symbol: str, timeframe: str | None = None) -> dict[str, Any]:
    for key in _stats_keys(symbol, timeframe):
        path = PROJECT_ROOT / f"training_time_{key}.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(data.get("sessions"), list):
            data["sessions"] = []
        data["symbol"] = symbol
        return data
    return {"symbol": symbol, "sessions": []}


def _start_key(row: dict[str, Any]) -> str | None:
    """会话去重键：开始时间精确到秒。日志重命名后路径变了但开始时间不变。"""
    started = _parse_iso(str(row.get("started_at") or "") or None)
    if started is None:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return started.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")


def _dedupe_sessions(sessions: Any) -> list[dict[str, Any]]:
    """同一开始时间只保留一条，优先真实作业记录而非日志回填。"""
    if not isinstance(sessions, list):
        return []
    by_start: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    for row in sessions:
        if not isinstance(row, dict):
            continue
        key = _start_key(row)
        if key is None:
            out.append(row)
            continue
        idx = by_start.get(key)
        if idx is None:
            by_start[key] = len(out)
            out.append(row)
            continue
        if out[idx].get("source") != "web_job" and row.get("source") == "web_job":
            out[idx] = row
    return out


def _save(symbol: str, data: dict[str, Any], timeframe: str | None = None) -> None:
    path = _stats_path(symbol, timeframe)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _known_log_paths(data: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for row in data.get("sessions") or []:
        if isinstance(row, dict):
            lp = str(row.get("log_path") or "").strip()
            if lp:
                out.add(lp.replace("\\", "/"))
    return out


def _backfill_from_logs(
    symbol: str,
    data: dict[str, Any],
    timeframe: str | None = None,
) -> dict[str, Any]:
    """One-time import of past train logs (mtime - ctime) for this symbol."""
    keys = _stats_keys(symbol, timeframe)
    cache_key = keys[0] if keys else symbol

    raw = data.get("sessions") or []
    sessions: list[dict[str, Any]] = _dedupe_sessions(raw)
    changed = len(sessions) != len(raw)
    data["sessions"] = sessions

    if cache_key in _backfilled or not LOG_DIR.exists():
        _backfilled.add(cache_key)
        if changed:
            _save(symbol, data, timeframe)
        return data
    _backfilled.add(cache_key)

    known = _known_log_paths(data)
    known_starts = {k for k in (_start_key(row) for row in sessions) if k}

    # 旧命名的日志（train_{品种}_*.log）也纳入统计，避免迁移后历史时长归零
    candidates: list[Path] = []
    patterns: list[re.Pattern[str]] = []
    for key in keys:
        patterns.append(re.compile(rf"^train_{re.escape(key)}_(\d{{8}})_(\d{{6}})\.log$"))
        candidates.extend(LOG_DIR.glob(f"train_{key}_*.log"))

    for path in sorted(set(candidates)):
        rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if rel in known:
            continue
        m = next((match for p in patterns if (match := p.match(path.name))), None)
        if not m:
            continue
        date_part, time_part = m.group(1), m.group(2)
        if f"{date_part}{time_part}" in known_starts:
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        try:
            started = datetime.strptime(
                f"{date_part}{time_part}", "%Y%m%d%H%M%S"
            ).replace(tzinfo=timezone.utc)
        except ValueError:
            started = datetime.fromtimestamp(st.st_ctime, tz=timezone.utc)
        finished = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
        seconds = max(0, int((finished - started).total_seconds()))
        if seconds <= 0:
            seconds = max(1, int(finished.timestamp() - st.st_ctime))
        sessions.append(
            {
                "log_path": rel,
                "started_at": started.isoformat(),
                "finished_at": finished.isoformat(),
                "seconds": seconds,
                "source": "log_backfill",
            }
        )
        known.add(rel)
        known_starts.add(f"{date_part}{time_part}")
        changed = True

    data["sessions"] = sessions
    if changed:
        _save(symbol, data, timeframe)
    return data


def record_training_session(
    *,
    symbol: str,
    started_at: str,
    finished_at: str | None,
    log_path: str,
    timeframe: str | None = None,
) -> None:
    """Persist one completed training subprocess duration."""
    if not symbol or not started_at or not log_path:
        return
    rel_log = log_path.replace("\\", "/")
    seconds = _duration_seconds(started_at, finished_at)
    if seconds <= 0:
        return

    with _lock:
        data = _backfill_from_logs(symbol, _load(symbol, timeframe), timeframe)
        if rel_log in _known_log_paths(data):
            return
        sessions = list(data.get("sessions") or [])
        sessions.append(
            {
                "log_path": rel_log,
                "started_at": started_at,
                "finished_at": finished_at,
                "seconds": seconds,
                "source": "web_job",
            }
        )
        data["sessions"] = sessions
        _save(symbol, data, timeframe)


@dataclass
class TrainingTimeSummary:
    session_seconds: int | None
    history_total_seconds: int


def get_training_time_summary(
    symbol: str,
    *,
    timeframe: str | None = None,
    job: dict[str, Any] | None = None,
    active: bool = False,
) -> TrainingTimeSummary:
    """Return current-session and cumulative seconds for *symbol* + timeframe."""
    if not symbol:
        return TrainingTimeSummary(session_seconds=None, history_total_seconds=0)

    with _lock:
        data = _backfill_from_logs(symbol, _load(symbol, timeframe), timeframe)
        past_seconds = sum(
            int(row.get("seconds") or 0)
            for row in (data.get("sessions") or [])
            if isinstance(row, dict)
        )

    session_seconds: int | None = None
    if job and str(job.get("symbol") or "") == symbol:
        session_seconds = _duration_seconds(
            str(job.get("started_at") or ""),
            None if active else job.get("finished_at"),
        )

    if session_seconds and active:
        history_total = past_seconds + session_seconds
    else:
        history_total = past_seconds

    return TrainingTimeSummary(
        session_seconds=session_seconds,
        history_total_seconds=history_total,
    )
