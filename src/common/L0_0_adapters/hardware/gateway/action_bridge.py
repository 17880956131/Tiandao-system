# -*- coding: utf-8 -*-
"""M2 行动落地硬件 — 运动命令 → HardwareGateway.control 桥接（配置门控，默认关）

专项来源: docs/validation/P231_呼吸风扇内感受与整机硬件具身基础专项文档.md §十一 M2
对应缺陷: D6（motor_cortex.execute 纯仿真，不下发硬件）/ D7（gateway 默认关）

定位（Rule A：不新增独立模块，仅作既有 gateway 的「行动入口」薄桥接）：
    MotorCortex.plan() → MotorCommand → ActionExecutor.execute()（仿真闭环，不动）
                                          └─ HardwareActionBridge.forward(cmd)
                                               └─ HardwareGateway.control(device, action, params)

安全（不重复实现任何门控，全部复用 gateway.control 现有链路，故天然继承）：
    能量域禁令（门控 0）→ 痛觉反射 → 动作白名单 → 设备存在 → 参数硬上限
    → 世界模型预判 → 审计留痕。
    本桥接**只做「命令 → (device, action, params)」的映射**，绝不绕过 gateway。

Rule E（配置驱动，默认关）：action_bridge.enabled 默认 false → forward() 恒 None，
    生产零回归；且映射表 action_bridge.map 默认为空 → 即便开启，未映射动作亦不下发。
L8（优雅降级，绝不 crash）：缺配置/映射异常/网关异常 → 返回 None，仿真闭环零回归。

配置（configs/common/hardware/hardware_gateway.yaml → hardware_gateway.action_bridge）：
    enabled: 主开关（默认 false）
    map:     action_trigger → {device, action, params}
             params 值可为字面量，或 {"from": "<命令字段>", "scale": <系数>} 由命令字段驱动
             例：rest → {device: fan, action: set_speed,
                          params: {pwm: {from: confidence, scale: 100.0}}}
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("hardware_action_bridge")


def _load_bridge_cfg(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """读取 hardware_gateway.yaml → action_bridge 段（行动桥接开关，默认关）

    结构：action_bridge.enabled（主开关）/ map（trigger → 硬件目标）。
    Rule E：默认全关。L8：配置缺失/异常 → 默认（关）零回归。
    兼容约定：config 可为整份 yaml，也可为内层段落（与 _load_fan_cfg 一致）。
    """
    cfg: Dict[str, Any] = {"enabled": False, "map": {}}
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        if config:
            _d = config
        else:
            _p = path_canon.get_configs_dir("hardware_gateway.yaml")
            _d = _yaml.safe_load(_p.read_text(encoding="utf-8")) if _p and _p.exists() else {}
        _c = (_d.get("hardware_gateway", {}) or {}).get("action_bridge") \
            or _d.get("action_bridge") or {}
        if _c:
            cfg["enabled"] = bool(_c.get("enabled", False))
            _m = _c.get("map") or {}
            if isinstance(_m, dict):
                cfg["map"] = _m
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("action_bridge 配置读取失败，使用默认(关): %s", _e)
    return cfg


def _load_gateway_section() -> Dict[str, Any]:
    """读取 hardware_gateway.yaml 内层段落（供默认构造 HardwareGateway 使用）。L8 空 → {}。"""
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        _p = path_canon.get_configs_dir("hardware_gateway.yaml")
        _d = _yaml.safe_load(_p.read_text(encoding="utf-8")) if _p and _p.exists() else {}
        return _d.get("hardware_gateway", _d) or {}
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("gateway 段落读取失败: %s", _e)
        return {}


def _resolve_param(spec: Any, cmd: Any) -> Any:
    """解析单个参数值：字面量原样返回；{"from": 字段, "scale": k} → 命令字段 × k。"""
    if isinstance(spec, dict) and "from" in spec:
        try:
            base = float(getattr(cmd, str(spec["from"]), 0.0) or 0.0)
            return base * float(spec.get("scale", 1.0))
        except (TypeError, ValueError, AttributeError):  # noqa: BLE001 — L8
            return 0.0
    return spec


class HardwareActionBridge:
    """运动命令 → HardwareGateway.control 薄桥接（配置门控，默认关，零回归）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None, gateway: Any = None):
        self._cfg = _load_bridge_cfg(config)
        self._gateway_config = config
        self._gateway = gateway
        self._stats: Dict[str, int] = {"forwarded": 0, "skipped": 0, "blocked": 0}

    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """主开关（Rule E：默认 false → 生产零回归）。"""
        return bool(self._cfg.get("enabled", False))

    @property
    def mapping(self) -> Dict[str, Any]:
        """行动映射表（trigger → {device, action, params}）。"""
        return dict(self._cfg.get("map") or {})

    def get_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    # ------------------------------------------------------------------
    def _ensure_gateway(self) -> Any:
        """惰性获取同进程 HardwareGateway（默认关时永不构造 → 零副作用）。"""
        if self._gateway is None:
            from .hardware_gateway import HardwareGateway
            cfg = self._gateway_config
            if cfg is None:
                cfg = _load_gateway_section()
            self._gateway = HardwareGateway(cfg)
        return self._gateway

    def resolve(self, cmd: Any) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        """命令 → (device, action, params)；未映射/配置不完整 → None。"""
        trigger = str(getattr(cmd, "action_trigger", "") or "")
        entry = self.mapping.get(trigger)
        if not isinstance(entry, dict):
            return None
        device = entry.get("device")
        action = entry.get("action")
        if not device or not action:
            return None
        params = {str(k): _resolve_param(v, cmd)
                  for k, v in (entry.get("params") or {}).items()}
        return str(device), str(action), params

    def forward(self, cmd: Any) -> Optional[Dict[str, Any]]:
        """配置门控下发：默认关 → None（零回归）；未映射 → None；否则走 gateway.control。

        Returns: gateway.control 的结果 dict（含 ok / error / 安全门控标记），
                 或 None（未启用 / 未映射 / 异常降级）。
        """
        if not self.enabled:
            self._stats["skipped"] += 1
            return None
        try:
            target = self.resolve(cmd)
            if target is None:
                self._stats["skipped"] += 1
                return None
            device, action, params = target
            res = self._ensure_gateway().control(device, action, params)
            if isinstance(res, dict) and res.get("ok"):
                self._stats["forwarded"] += 1
            else:
                self._stats["blocked"] += 1
            return res
        except Exception as e:  # noqa: BLE001 — L8 桥接失败静默降级，不影响仿真闭环
            logger.debug("行动桥接降级(跳过): %s", str(e)[:80])
            self._stats["skipped"] += 1
            return None


__all__ = ["HardwareActionBridge", "_load_bridge_cfg"]
