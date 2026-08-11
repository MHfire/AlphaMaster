"""飞书自定义机器人通知（信号方向转折时推送文本）。

参考 PA_Agent 的 webhook + 可选签名校验写法。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import urllib.error
import urllib.request
from typing import Any

from web.settings import load_settings

_DIR_CN = {
    "LONG": "看涨",
    "SHORT": "看跌",
    "FLAT": "不确定",
}

# 档内样本低于此数时概率不够稳，文案要加一句提醒
try:
    from strategy_manager.live_signal import MIN_PROB_SAMPLES as _MIN_RELIABLE_SAMPLES
except Exception:  # noqa: BLE001
    _MIN_RELIABLE_SAMPLES = 30


def direction_cn(direction: str | None) -> str:
    if not direction:
        return "未知"
    return _DIR_CN.get(str(direction).upper(), str(direction))


def strength_cn(strength: float | None, direction: str | None) -> str:
    """因子强度的白话描述。

    仅在策略没有概率校准表时使用——那时只能说「信号强弱」，说不出概率。
    """
    if direction == "FLAT" or direction is None:
        return "没把握"
    s = max(0.0, min(1.0, float(strength or 0.0)))
    if s < 0.2:
        return "一点把握"
    if s < 0.4:
        return "把握不大"
    if s < 0.6:
        return "一半把握"
    if s < 0.8:
        return "比较有把握"
    return "很有把握"


def confidence_cn(
    prob_up: float | None,
    prob_samples: int | None,
    strength: float | None,
    direction: str | None,
    horizon: int | None = None,
    move_rate: float | None = None,
    conditional: bool = False,
    in_call_zone: bool = True,
    coverage: float | None = None,
) -> str:
    """把握程度的一句话描述，有概率就报概率，没有才退回强度白话。

    概率是「历史上因子值落在同一档的样本里，后来涨了的比例」，附样本数是因为
    30 次里涨 20 次和 400 次里涨 260 次说服力差得远，只报百分比会误导。

    启用有效波动中性带的策略（conditional=True），这个概率是**条件概率**——只在
    未来确实走出足够振幅的样本里统计，所以必须连带报出该档走得动的比例，
    否则「上涨 60%」会被当成可以下手，而实际上可能十次有七次原地不动。

    因子没进极端区间（in_call_zone=False）时不报概率：训练时这段样本一律弃权、
    从不计分，报一个「上涨 47%」只会让人当成看跌信号去做反手。
    """
    if not in_call_zone:
        cov_s = "" if coverage is None else f"（训练只在最极端的 {coverage:.0%} 样本上表态）"
        return f"因子未进入极端区间{cov_s}，历史上这一段涨跌接近随机，建议观望"
    if prob_up is None:
        return strength_cn(strength, direction)
    n = int(prob_samples or 0)
    span = f"未来 {horizon} 根 bar " if horizon else "未来"
    tail = f"，历史同类样本 {n} 次" if n else ""
    if n and n < _MIN_RELIABLE_SAMPLES:
        tail += "（样本偏少，仅供参考）"
    if conditional and move_rate is not None:
        return (f"{span}走出有效波动时上涨概率 {prob_up:.0%}"
                f"，该档走得动的比例 {move_rate:.0%}{tail}")
    return f"{span}上涨概率 {prob_up:.0%}{tail}"


def _gen_sign(secret: str, timestamp: int) -> str:
    string_to_sign = f"{timestamp}\n{secret}"
    digest = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def send_text(
    text: str,
    *,
    webhook_url: str | None = None,
    secret: str | None = None,
    timeout_s: float = 10.0,
) -> tuple[bool, str]:
    """向飞书群发送纯文本。返回 (ok, message)。"""
    settings = load_settings()
    url = (webhook_url if webhook_url is not None else settings.get("feishu_webhook_url") or "").strip()
    if not url:
        return False, "未配置 Webhook URL"
    sec = (secret if secret is not None else settings.get("feishu_secret") or "").strip()

    payload: dict[str, Any] = {
        "msg_type": "text",
        "content": {"text": text},
    }
    if sec:
        ts = int(time.time())
        payload["timestamp"] = str(ts)
        payload["sign"] = _gen_sign(sec, ts)

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = str(exc)
        return False, f"HTTP {exc.code}: {detail}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)

    if data.get("code") == 0 or data.get("StatusCode") == 0:
        return True, "ok"

    code = data.get("code", data.get("StatusCode", "?"))
    msg = data.get("msg", data.get("StatusMessage", ""))
    hint = ""
    if code == 19021:
        hint = "（签名校验失败，请检查密钥或留空禁用签名）"
    elif code == 19024:
        hint = "（关键词校验失败，请检查机器人自定义关键词）"
    elif code == 19022:
        hint = "（IP 不在白名单）"
    return False, f"飞书返回 code={code} msg={msg}{hint}"


def notify_direction_flip(
    *,
    symbol: str,
    timeframe: str,
    strategy_name: str,
    prev_direction: str,
    new_direction: str,
    strength: float | None = None,
    factor_value: float | None = None,
    prob_up: float | None = None,
    prob_samples: int | None = None,
    horizon: int | None = None,
    move_rate: float | None = None,
    conditional: bool = False,
    in_call_zone: bool = True,
    coverage: float | None = None,
) -> tuple[bool, str]:
    """信号方向发生转折时推送提醒。"""
    settings = load_settings()
    if not settings.get("feishu_enabled"):
        return False, "飞书通知未启用"
    if not (settings.get("feishu_webhook_url") or "").strip():
        return False, "未配置 Webhook URL"

    prev_cn = direction_cn(prev_direction)
    new_cn = direction_cn(new_direction)
    grasp = confidence_cn(
        prob_up, prob_samples, strength, new_direction, horizon,
        move_rate, conditional, in_call_zone, coverage,
    )
    factor_s = f"{factor_value:+.4f}" if factor_value is not None else "—"

    text = (
        f"【AlphaMaster 预测转向】\n"
        f"{symbol} · {timeframe}\n"
        f"上次判断：{prev_cn}\n"
        f"本次判断：{new_cn}\n"
        f"{grasp}\n"
        f"策略：{strategy_name}\n"
        f"因子：{factor_s}"
    )
    return send_text(text)
