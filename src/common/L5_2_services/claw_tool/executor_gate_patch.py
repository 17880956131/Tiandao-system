# -*- coding: utf-8 -*-
"""claw_tool 受控执行扩展补丁 — 复用 HardwareGateway 门控模式（P453 动作②）

模块扩展补丁（规范: 原名_扩展名_patch.py，允许长期存在）：
  演示闭环第④步「自动执行」如何复用门控模式：
    门控0 能量域只读硬拒绝（供电域恒只读）
    门控1 动作白名单
    门控2 参数校验（数值范围 / 字符串枚举）
    执行 + 审计留痕
  软件动作经本补丁门控后，硬件动作可转交 HardwareGateway.control()。
依赖: common.L0_0_adapters.hardware.gateway.hardware_gateway.HardwareGateway
参考: docs/design/P453_聊天分析执行闭环对接全脑主循环专项方案.md
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("GatedActionExecutor")

# 软件动作白名单：{动作: {参数: 校验规则}}
# 校验规则：长度为 2 的 (lo, hi) 数值范围；字符串元组为枚举。
_ALLOWED_SOFT_ACTIONS: Dict[str, Dict[str, Any]] = {
    "media.volume": {"level": (0.0, 1.0)},
    "media.playback": {"cmd": ("play", "pause", "stop")},
    "display.brightness": {"level": (0.0, 1.0)},
}

# 只读/禁止域（复用能量域语义：供电/电源类恒只读，硬边界不可放宽）
_ENERGY_DENY_TOKENS: tuple = ("power", "battery", "charge",
                              "shutdown", "reboot")


class GatedActionExecutor:
    """受控软件执行器 — 门控模式范本（复用 HardwareGateway.control 语义）

    与 HardwareGateway.control() 对齐的门控链（由高到低优先级）：
      门控0 能量域只读 → 门控1 白名单 → 门控2 参数校验 → 执行 → 审计。
    用法（闭环第④步执行装配）：
        from claw_tool.executor_gate_patch import GatedActionExecutor
        ex = GatedActionExecutor(hardware_gateway=hw)
        r = ex.execute("media.volume", {"level": 0.3})
    """

    def __init__(self, hardware_gateway: Any = None,
                 software_callback: Optional[Callable[[str, Dict[str, Any]],
                                                      Dict[str, Any]]] = None) -> None:
        self._hw = hardware_gateway  # 硬件动作后端（HardwareGateway 实例，可选）
        self._callback = software_callback  # 软件动作真实执行回调（装配方注入，可选）
        self._audit: List[Dict[str, Any]] = []

    # ── 门控 ──
    def _is_energy_denied(self, action: str) -> bool:
        hay = (action or "").lower()
        return any(t in hay for t in _ENERGY_DENY_TOKENS)

    def _audit_append(self, action: str, params: Dict[str, Any],
                      ok: bool, reason: str = "") -> None:
        self._audit.append({
            "time": time.strftime("%H:%M:%S"), "action": action,
            "params": dict(params), "ok": ok, "reason": reason,
        })
        if not ok:
            logger.info("门控拒绝 %s %s: %s", action, params, reason)

    def get_audit_log(self) -> List[Dict[str, Any]]:
        """读取全部审计留痕记录（魄侧可审计、可重放）。"""
        return list(self._audit)

    # ── 魄侧受控审计（闭环第④步：魄管安全边界，不越权干预魂动作选择）──
    def audit(self, action: str) -> Dict[str, Any]:
        """魄侧审计：能量域安全硬边界 + 审计留痕。

        与 execute() 不同，audit() 不做软件动作参数校验（执行参数在魂侧，
        魄侧拿不到也不应阻断魂的自主动作选择）；只做能量域只读拒绝与审计，
        用于 AutonomousLoop._tick() 对魂已落地动作的魄侧受控复核。
        """
        if self._is_energy_denied(action):
            self._audit_append(action, {}, ok=False, reason="能量域只读")
            return {"ok": False, "error": "能量域动作只读不可写",
                    "energy_domain_blocked": True}
        self._audit_append(action, {}, ok=True, reason="魄侧审计放行")
        return {"ok": True, "action": action}

    # ── 主入口：门控 + 执行 ──
    def execute(self, action: str,
                params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        # 门控0: 能量域只读（硬拒绝，不可配置关闭，审计留痕）
        if self._is_energy_denied(action):
            self._audit_append(action, params, ok=False, reason="能量域只读")
            return {"ok": False, "error": "能量域动作只读不可写",
                    "energy_domain_blocked": True}
        # 门控1: 动作白名单
        spec = _ALLOWED_SOFT_ACTIONS.get(action)
        if spec is None:
            self._audit_append(action, params, ok=False, reason="不在白名单")
            return {"ok": False, "error": f"action {action!r} 不在白名单"}
        # 门控2: 参数校验（数值范围 / 字符串枚举）
        for key, rule in spec.items():
            if key not in params:
                self._audit_append(action, params, ok=False,
                                   reason=f"缺参数 {key}")
                return {"ok": False, "error": f"缺少参数 {key}"}
            if isinstance(rule, (tuple, list)) and all(
                    isinstance(i, str) for i in rule):
                if params[key] not in rule:
                    self._audit_append(action, params, ok=False,
                                       reason=f"参数 {key} 非枚举")
                    return {"ok": False,
                            "error": f"参数 {key} 不在允许枚举"}
            elif isinstance(rule, (tuple, list)) and len(rule) == 2:
                lo, hi = rule[0], rule[1]
                try:
                    val = float(params[key])
                except (TypeError, ValueError):
                    self._audit_append(action, params, ok=False,
                                       reason=f"参数 {key} 非数值")
                    return {"ok": False, "error": f"参数 {key} 非数值"}
                if not (lo <= val <= hi):
                    self._audit_append(action, params, ok=False,
                                       reason=f"参数 {key} 超出 [{lo},{hi}]")
                    return {"ok": False, "error": f"参数 {key} 超出范围"}
        # 硬件动作转交 HardwareGateway（复用真实门控，L8 无后端则放行软件侧）
        if self._hw is not None and hasattr(self._hw, "control"):
            try:
                result = self._hw.control(action, "set", params)
                self._audit_append(action, params, ok=bool(result.get("ok")),
                                   reason="已转交硬件网关")
                return result
            except Exception as e:  # noqa: BLE001 — L8 硬件后端异常降级
                self._audit_append(action, params, ok=False,
                                   reason=f"硬件网关异常: {str(e)[:80]}")
                return {"ok": False, "error": f"硬件网关异常: {e}"}
        # 软件侧执行：有注入回调 → 真实落地；否则仅记录（示例，回调由装配方注入）
        if self._callback is not None:
            try:
                res = self._callback(action, params)
                self._audit_append(action, params, ok=bool(res.get("ok")),
                                   reason="软件回调落地")
                return res
            except Exception as e:  # noqa: BLE001 — 回调异常降级不阻断闭环
                self._audit_append(action, params, ok=False,
                                   reason=f"软件回调异常: {str(e)[:80]}")
                return {"ok": False, "error": f"软件回调异常: {e}"}
        self._audit_append(action, params, ok=True, reason="软件侧放行")
        return {"ok": True, "action": action, "params": params,
                "gate": "software"}
