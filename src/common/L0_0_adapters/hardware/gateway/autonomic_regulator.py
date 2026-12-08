# -*- coding: utf-8 -*-
"""
下意识自动调节层（AutonomicRegulator）— 呼吸风扇「下意识」写通路

定位：[2026-09-11 呼吸控制通路专项] 双通路的「下意识」一侧——不依赖模型显式
指令，按身体态（stress）纯规则比例下发 fan set_speed，模拟自主神经对呼吸的
无意识调节。与「主动写通路」（模型 → gateway.control）共用同一个 fan 设备与
同一套门控（动作白名单 / 数值硬上限 max_pwm / 痛觉反射优先 / 全程审计），
故安全护栏完全一致（默认关 → 零回归）。

约束：配置门控（fan_control.autonomic.enabled，且 fan_control.enabled 主开关
必须先开）/ 纯规则零 LLM / 零网络 / 独立于只读呼吸链路
（UnifiedPerceptionSpace.tick() 只读，绝不下发写）。L8：身体态不可读 →
stress=0（不伪造），异常不 crash。
"""
import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("autonomic_regulator")


class AutonomicRegulator:
    """下意识呼吸自动调节器（纯规则比例控制；零 LLM）

    stress∈[0,1] → target_pwm = stress × target_max_pwm（再由网关门控与实例
    max_pwm 数值硬上限二次夹紧）。step() 由外部调度（interval_s 节流；force 跳过）。
    """

    def __init__(self, gateway: Any, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        _auto = cfg.get("autonomic") or {}
        # 依赖主开关：fan_control.enabled 关闭时，子开关即便 true 也不生效
        self.enabled = bool(cfg.get("enabled", False)) \
            and bool(_auto.get("enabled", False))
        self._gw = gateway
        self._interval = float(_auto.get("interval_s", 5.0) or 5.0)
        self._target_max = float(_auto.get("target_max_pwm", 40.0) or 40.0)
        self._last_ts = 0.0

    def _resolve_stress(self, stress: Optional[float]) -> float:
        """stress 来源：显式参数优先；否则读 EmbodiedSelfAwareness 身体态（非伪造）"""
        if stress is not None:
            try:
                return float(stress)
            except (TypeError, ValueError):
                return 0.0
        try:
            from common.L4_0_engines.cognitive.embodied_self_awareness import (
                EmbodiedSelfAwareness)
            body = getattr(EmbodiedSelfAwareness.get_instance(), "_body", None) or {}
            return float(body.get("stress", 0.0) or 0.0)
        except Exception:  # noqa: BLE001 — L8 身体态不可读 → 0（不伪造）
            return 0.0

    def step(self, stress: Optional[float] = None,
             force: bool = False) -> Dict[str, Any]:
        """单步调节：按 stress 比例下发 fan set_speed（返回网关结果 + 上下文）"""
        if not self.enabled:
            return {"ok": False, "skipped": "disabled"}
        now = time.time()
        if not force and (now - self._last_ts) < self._interval:
            return {"ok": True, "skipped": "interval"}
        self._last_ts = now
        s = max(0.0, min(1.0, self._resolve_stress(stress)))
        pwm = round(s * self._target_max, 2)
        try:
            res = self._gw.control("fan", "set_speed", {"pwm": pwm})
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("下意识调节下发异常(降级): %s", e)
            return {"ok": False, "error": f"下意识调节异常: {e}",
                    "skipped": "error", "stress": round(s, 3), "pwm": pwm}
        return {**res, "stress": round(s, 3), "pwm": pwm}
