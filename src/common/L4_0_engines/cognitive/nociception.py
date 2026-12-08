# -*- coding: utf-8 -*-
"""痛觉反馈 — 伤害感受 + 反射式规避 + 负向神经调制（2026-08-21）

补"神经级"负反馈缺口：无人机坠落/碰撞/过热等高代价失败，现有机制只有
认知级失败反馈（反思抑制表 P0-3 / 失败训练附加 P84 / 结果门控 P86），
缺痛觉级强负信号——本模块引入"伤害感受器（Nociception）"。

痛觉信号三通道：
  ① 反射式规避（硬性，优先级最高）：pain ≥ reflex_threshold → 立即安全动作
     （类比脊髓反射——先于任何模型决策；对齐"安全守护 > 模型意图"护栏哲学）
  ② 负向神经调制：pain × penalty_scale → 惩罚信号（供塑性/训练，与正 dopamine
     奖励互补成完整"奖惩"神经信号；当前暴露为可查询信号，消费方按需接入）
  ③ 长期回避学习：失败模式复用反思抑制表（不重造）——本模块只提供痛觉强度
     供其加权/登记

设计：
  - NociceptionEngine 单例（BaseSingleton）
  - 配置：configs/model/cognitive/nociception.yaml（enabled / pain_levels / reflex_threshold /
    reflex_actions / penalty_scale / blocked_during_reflex / reflex_hold_s）
  - L8：enabled=false / 异常 → 无痛觉零回归（is_reflex_blocked 恒 False）
  - L13：激活报告（最近伤害/痛觉/反射/阻断统计）

接线：
  - HardwareGateway.control 门控：动作下发前检查 is_reflex_blocked()——
    反射触发且动作 ∈ blocked_during_reflex → 阻断 + 建议安全动作（L8 降级）
  - 痛觉回馈②（2026-08-21）：register_injury 时伤害事件登记进 ReflectionLoop
    反思循环（goal/action/失败结果）→ RealtimeTrainingData._get_reflection_text
    取最近 3 条 → 语料批次 reflection 字段 → TrainingEngine._attach_reflection_aux
    辅助 CE × 0.05 → backward 梯度压低"该目标+动作→伤害"映射——痛觉真正进全脑权重。
    配置驱动 sink_to_reflection（默认 true，L8 反射不可用跳过不阻塞）。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("NociceptionEngine")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive",
                                    "nociception.yaml")


def _load_config() -> Dict[str, Any]:
    config_path = _DEFAULT_CONFIG_PATH
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("nociception", required=False)
        if routed:
            config_path = routed
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    try:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("nociception", {}) or {}
    except Exception as e:
        logger.warning("痛觉反馈配置加载失败（用缺省）: %s", e)
    return {}


class NociceptionEngine(BaseSingleton):
    """痛觉反馈引擎（单例）— 伤害分级 + 反射式规避 + 惩罚信号"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.enabled = bool(cfg.get("enabled", False))
        self.pain_levels = dict(cfg.get("pain_levels", {}) or {})
        self.reflex_threshold = float(cfg.get("reflex_threshold", 0.7))
        self.reflex_actions = dict(cfg.get("reflex_actions", {}) or {})
        self.penalty_scale = float(cfg.get("penalty_scale", 1.0))
        self.blocked = list(cfg.get("blocked_during_reflex", []) or [])
        self.reflex_hold_s = float(cfg.get("reflex_hold_s", 10.0))
        # [2026-08-21 痛觉回馈②] 痛觉事件 → 失败反思登记（复用 ReflectionLoop，
        # 与 P84 附加监督同源：教训进反思池 → 训练批次 reflection 字段 → 辅助 CE）
        self.sink_to_reflection = bool(cfg.get("sink_to_reflection", True))
        # [P986 6.2] 危机信号→意识态桥接（默认关零回归；开 → register_injury 时
        # 把 pain 写入 ConsciousnessDecisionGateway 意识态危机通道，供存续决策读取）
        _cb = cfg.get("consciousness_bridge", {}) or {}
        self._consciousness_bridge_enabled = bool(_cb.get("enabled", False))
        self._last_event: Optional[Dict[str, Any]] = None
        self._pain_level = 0.0
        self._reflex_until = 0.0
        self._reflex_actions_now: List[str] = []
        self._lock = threading.RLock()
        self._stats = {"injuries": 0, "reflex_triggered": 0, "blocked": 0,
                       "pain_sum": 0.0, "sink_reflection": 0, "sink_skipped": 0}
        logger.info("痛觉反馈初始化: enabled=%s reflex_threshold=%s",
                    self.enabled, self.reflex_threshold)

    # ── 伤害事件 ──

    def register_injury(self, event_type: str,
                        severity_override: Optional[float] = None,
                        goal: Optional[str] = None,
                        action: Optional[str] = None) -> Dict[str, Any]:
        """登记伤害事件 → 痛觉信号（分级 + 反射触发 + 惩罚 + 反思登记）

        Args:
            event_type: 事件类型（crash/overheat/low_battery/task_failure/error）
            severity_override: 显式伤害强度（0-1，覆盖配置分级）
            goal: 失败目标上下文（如 "无人机巡航"；缺省用事件类型）
            action: 失败动作上下文（如 "move"；缺省用 "执行操作"）

        Returns:
            {"pain": float, "reflex": bool, "reflex_actions": [..],
             "penalty": float, "ok": bool}
        """
        if not self.enabled:
            return {"pain": 0.0, "reflex": False, "reflex_actions": [],
                    "penalty": 0.0, "ok": False, "reason": "disabled"}
        if severity_override is not None:
            pain = max(0.0, min(1.0, float(severity_override)))
        else:
            pain = float(self.pain_levels.get(event_type,
                                              self.pain_levels.get("unknown", 0.3)))
        pain = max(0.0, min(1.0, pain))
        reflex = pain >= self.reflex_threshold
        with self._lock:
            self._pain_level = pain
            self._last_event = {
                "event": event_type, "pain": pain, "reflex": reflex,
                "ts": time.time(),
            }
            self._stats["injuries"] += 1
            self._stats["pain_sum"] += pain
            if reflex:
                self._reflex_until = time.time() + self.reflex_hold_s
                self._reflex_actions_now = list(
                    self.reflex_actions.get(event_type,
                                            self.reflex_actions.get("unknown", ["hover"])))
                self._stats["reflex_triggered"] += 1
            else:
                self._reflex_actions_now = []
        # [2026-08-21 痛觉回馈②] 痛觉事件 → 失败反思登记（零重造复用 ReflectionLoop：
        # 教训进反思池 → RealtimeTrainingData._get_reflection_text 最近 3 条 →
        # 语料批次 reflection 字段 → TrainingEngine._attach_reflection_aux 辅助 CE →
        # backward 梯度压低"该目标+动作→伤害"映射。L8：反射不可用/异常跳过不阻塞）
        if self.sink_to_reflection:
            try:
                from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
                refl = ReflectionLoop.get_instance()
                if refl is not None and getattr(refl, "ok", False):
                    _goal = " ".join(str(goal or f"{event_type}事件").split())[:80]
                    _action = " ".join(str(action or "执行操作").split())[:80]
                    _sugg = self.reflex_actions.get(
                        event_type, self.reflex_actions.get("unknown", ["hover"]))
                    _result = {
                        "ok": False,
                        "error": (f"痛觉伤害:{event_type} 强度:{pain:.2f} "
                                  f"建议:{_sugg}"),
                        "env_changed": False,
                    }
                    if refl.reflect(_goal, _action, _result) is not None:
                        self._stats["sink_reflection"] += 1
            except Exception as e:  # noqa: BLE001 — L8 痛觉反思登记失败不影响主流程
                self._stats["sink_skipped"] += 1
                logger.debug("痛觉反思登记失败(跳过): %s", str(e)[:80])
        # [P986 6.2] 危机信号→意识态桥接（配置驱动，默认关；L8 异常跳过不阻塞）
        # 跳1：nociception.pain → ConsciousnessDecisionGateway 意识态危机通道。
        # 不要求网关 self.ok=True（危机通道独立于 coherence/entropy 物理量）。
        if self._consciousness_bridge_enabled:
            try:
                from common.L4_0_engines.cognitive.consciousness_decision import (
                    ConsciousnessDecisionGateway,
                )
                _gw = ConsciousnessDecisionGateway.get_instance()
                if _gw is not None and hasattr(_gw, "inject_nociception_crisis"):
                    _gw.inject_nociception_crisis(pain)
            except Exception as _e:  # noqa: BLE001 — L8 桥接失败不影响主流程
                self._stats["sink_skipped"] += 1
                logger.debug("危机→意识态桥接失败(跳过): %s", str(_e)[:80])
        return {
            "pain": round(pain, 3),
            "reflex": reflex,
            "reflex_actions": list(self._reflex_actions_now),
            "penalty": round(pain * self.penalty_scale, 3),
            "ok": True,
        }

    # ── 查询 ──

    @property
    def pain_level(self) -> float:
        """当前痛觉强度（最近事件）"""
        return self._pain_level

    def penalty_signal(self) -> float:
        """负向神经调制信号（供塑性/训练，与正 dopamine 互补）"""
        return round(self._pain_level * self.penalty_scale, 3)

    def is_reflex_active(self) -> bool:
        """反射式规避窗口是否激活（痛觉 ≥ 阈值后保持 reflex_hold_s）"""
        with self._lock:
            return bool(self.enabled) and time.time() < self._reflex_until

    def is_reflex_blocked(self, action: str) -> bool:
        """动作是否被反射阻断（反射激活且动作 ∈ 危险动作表）"""
        if not self.is_reflex_active():
            return False
        blocked = any(a == action or a in str(action) for a in self.blocked)
        return blocked

    def reflex_actions_now(self) -> List[str]:
        """当前反射建议的安全动作序列"""
        with self._lock:
            return list(self._reflex_actions_now)

    def last_event(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._last_event:
                return None
            return dict(self._last_event)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "module": "NociceptionEngine (痛觉反馈)",
                "ok": self.enabled,
                "enabled": self.enabled,
                "pain_level": round(self._pain_level, 3),
                "reflex_active": self.is_reflex_active(),
                "last_event": (dict(self._last_event) if self._last_event else None),
                "stats": dict(self._stats),
            }


__all__ = ["NociceptionEngine"]
