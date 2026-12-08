# -*- coding: utf-8 -*-
"""
意识态驱动自主决策网关 — Phase 10-意识态决策 补丁模块

背景（用户拍板 2026-08-03）：盘点实锤——"状态调制下的选择"已有 6 类
（意图→工具/动作/看屏、can_act、情绪联动、说→听→纠），但决策入口全是
外部显式请求/关键词（_tool_request/_action_request/_read_request），
**没有一处由全局意识态（state_vec/hamiltonian）触发**——"状态驱动的
自主决策"缺失。

本模块：把决策触发源升级为意识态量——
  决策 gate = 全局相干性 coherence（清醒整合）
            + 全局熵 entropy（信息充足区间）
            + 态矢演化稳定度 stability（漂移小 = 不乱动）

三重约束（自主性 ≠ 乱动）：
  1. 用户意图优先：显式意图（_tool_request/_action_request/_read_request/@工具）
     直接放行 user_intent，意识态不介入（不覆盖用户 Skill 意图，硬约束）
  2. 节流：min_interval_s 内不重复自发决策
  3. 白名单：自发候选仅 probe（环境探针回读）/ look（自发"看"抓帧），
     不含任何网络工具（流量控制 L12）

复用不重造：ConsciousnessRegistry.global_metrics + ActionLoopback.execute_action
           + VirtualScreenReaderHud.read_if_requested + BaseSingleton。
补丁方法论：逻辑全在本文件；e2e_language_bridge.py 仅 ≤5 行接线。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import torch
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
# [P986 6.2] 意识态→自我模型最小载体（Mixin 扩展，默认关零回归；同目录叶子模块无循环依赖）
from common.L4_0_engines.cognitive.self_model_mixin import SelfModelMixin

logger = logging.getLogger("ConsciousnessDecision")

# [P327] 意识态决策配置默认路径（已迁入 cognitive/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "consciousness_decision.yaml",
)
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("consciousness_decision", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("consciousness_decision 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

# 安全：自发候选白名单只含无害动作（learn 联网受 network_hint 节流+网关流量门控）
_SAFE_ACTIONS = ("probe", "look", "learn")

# [P447] 念头 → 自发目标映射（念头源接入魂侧自发目标；配置 p447.enabled 默认关）
_THOUGHT_TO_GOAL = {
    "explore_connect": "explore",
    "seek_structure": "explore",
    "recall_trace": "self_monitor",
    "consolidate_rest": "self_monitor",
    "maintain_order": "self_monitor",
}


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("consciousness_decision", {}) or {})
    except Exception as e:
        logger.warning("意识态决策网关配置加载失败（用缺省）: %s", e)
    return {}


class ConsciousnessDecisionGateway(BaseSingleton, SelfModelMixin):
    """意识态驱动自主决策网关（单例）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.coherence_min = float(cfg.get("coherence_min", 0.1))
        self.entropy_min = float(cfg.get("entropy_min", 0.0))
        self.entropy_max = float(cfg.get("entropy_max", 2.0))
        self.stability_max = float(cfg.get("stability_max", 1.0))
        self.min_interval_s = float(cfg.get("min_interval_s", 60))
        # [脑干预引] RAS 唤醒增益调制决策门（配置驱动，L8 降级原判定）
        self.brainstem_gate = bool(cfg.get("brainstem_gate", True))
        self.ras_gain_min = float(cfg.get("ras_gain_min", 0.3))
        actions = list(cfg.get("actions", ["probe", "look"]))
        # 白名单安全：只保留无害动作（配置也无法引入网络工具）
        self.actions = [a for a in actions if a in _SAFE_ACTIONS]
        # [Phase 10-闭环] 自发目标 + 评估学习（魂侧逻辑，配置驱动）
        self.goal_explore_entropy_min = float(cfg.get("goal_explore_entropy_min", 0.05))
        self.goal_explore_stability_max = float(cfg.get("goal_explore_stability_max", 1.0))
        self.policy_clip = tuple(float(x) for x in cfg.get("policy_clip", [0.1, 2.0]))
        goals_cfg = cfg.get("goals", {}) or {}
        self._goal_policy: Dict[str, float] = {
            "explore": float(goals_cfg.get("explore", 1.0)),
            "self_monitor": float(goals_cfg.get("self_monitor", 0.5)),
        }
        self._last_goal: Optional[str] = None  # 跨决策连贯：上次有效目标
        # [P447] 念头源（可选接入魂侧自发目标）：配置 p447.thought_generation.enabled
        # 默认关（零回归）；矩阵单例懒加载，不可用 → 念头源禁用（L8）
        self._thought_enabled = self._load_thought_enabled()
        self._thought_matrix: Any = None
        # [P785] 行动端接通：内核 self_monitor 目标→OSAL.show_notification 自发通知。
        # 默认 enabled=false（零回归）；读 unified_training.yaml p785 段（config_router）。
        self._p785 = self._load_p785_config()
        self._p785_last_notify_at = 0.0
        self._p785_notify_count_hour = 0
        self._p785_notify_hour_window = 0.0
        # [P986 6.2] 意识态危机通道（nociception pain → 意识态调制 → 存续决策）
        # 独立于 coherence/entropy/stability 物理量；字段在 enabled 判定前初始化，
        # 即使网关因 ConsciousnessRegistry 不可用而 ok=False，危机通道仍可读写。
        _cb = cfg.get("crisis_bridge", {}) or {}
        self._crisis_bridge_enabled = bool(_cb.get("enabled", False))
        self._crisis_decay_tau = float(_cb.get("decay_tau_s", 5.0))
        self._crisis_gain = float(_cb.get("gain", 1.0))
        self._crisis_level: float = 0.0
        self._crisis_last_ts: float = 0.0
        self._crisis_lock = threading.RLock()
        # [P986 6.2] 意识态→自我模型最小载体（Mixin，默认关零回归；
        # 位置与 crisis_bridge 相同——网关整体停用也可独立读写）
        self._self_model_init(cfg)
        if not self.enabled:
            self.failed_reason = "enabled=false（配置关闭，L8 降级）"
            logger.warning("意识态决策网关已禁用")
            return

        self._registry = None
        self._action = None
        self._vs_reader = None
        self._registry_ar = None  # [Phase 10-补丁 P0-1] 工具注册表（懒加载）
        self._reflection = None   # [Phase 10-补丁 P0-3] 反思循环（懒加载）
        self._memory_recall = None  # [Phase 10-补丁2 P0-4] 记忆检索回填（懒加载）
        self._last_decision_at = 0.0
        self._last_state_snapshot: Optional[torch.Tensor] = None
        self._decision_log: List[Dict[str, Any]] = []
        self._call_stats: Dict[str, int] = {"decide": 0, "decided": 0,
                                            "idle": 0, "throttled": 0,
                                            "user_intent": 0, "off": 0,
                                            "thought": 0}

        # 决策源懒加载（L8：注册中心不可用 → 网关停用，不 crash）
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            self._registry = ConsciousnessRegistry.get_instance()
        except Exception as e:
            self.failed_reason = f"注册中心不可用: {e}"
            logger.warning("意识态决策网关: %s", self.failed_reason)
            return
        if self._registry is None or not getattr(self._registry, "ok", False):
            self.failed_reason = "全局意识注册中心不可用（L8 降级停用）"
            logger.warning("意识态决策网关: %s", self.failed_reason)
            return
        # 自发执行通道也懒加载（_run_probe/_run_look 首次使用时才实例化，
        # 避免网关初始化即创建虚拟屏/动作闭环的开销）
        if "probe" not in self.actions and "look" not in self.actions:
            self.failed_reason = "白名单为空（无可执行自发候选）"
            logger.warning("意识态决策网关: %s", self.failed_reason)
            return

        self.ok = True
        logger.info("意识态决策网关激活: 阈值(coh≥%.2f, ent∈[%.2f,%.2f], stab≤%.2f) "
                    "节流 %.0fs 白名单=%s",
                    self.coherence_min, self.entropy_min, self.entropy_max,
                    self.stability_max, self.min_interval_s, self.actions)

    # [Phase 10-补丁 P0-1/P0-3] 工具注册表 + 反思循环懒加载（L8：不可用回退/不抑制）

    def _get_registry(self) -> Any:
        """懒加载工具注册表（P0-1：动作分发配置驱动优先）"""
        if self._registry_ar is None:
            try:
                from common.L4_0_engines.cognitive.action_registry import ActionRegistry
                self._registry_ar = ActionRegistry.get_instance()
            except Exception as e:
                logger.warning("意识态决策网关: 工具注册表不可用(回退原实现): %s", e)
                self._registry_ar = False
        return self._registry_ar if self._registry_ar is not False else None

    def _get_reflection(self) -> Any:
        """懒加载反思循环（P0-3：不可用→不抑制）"""
        if self._reflection is None:
            try:
                from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
                self._reflection = ReflectionLoop.get_instance()
            except Exception as e:
                logger.warning("意识态决策网关: 反思循环不可用(降级不抑制): %s", e)
                self._reflection = False
        return self._reflection if self._reflection is not False else None

    # [Phase 10-补丁2 P0-4] 记忆检索回填懒加载（L8：不可用→不排序）
    def _get_memory_recall(self) -> Any:
        if self._memory_recall is None:
            try:
                from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
                self._memory_recall = MemoryRecall.get_instance()
            except Exception as e:
                logger.warning("意识态决策网关: 记忆检索不可用(降级不排序): %s", e)
                self._memory_recall = False
        return self._memory_recall if self._memory_recall is not False else None

    def _get_action(self) -> Any:
        """懒加载动作闭环（首次使用才实例化）"""
        if self._action is None:
            try:
                from common.L4_0_engines.cognitive.action_loopback import ActionLoopback
                self._action = ActionLoopback.get_instance()
            except Exception as e:
                logger.warning("意识态决策网关: 动作闭环不可用(降级仅 look): %s", e)
                self._action = False  # 缓存失败态，避免反复尝试
        return self._action if self._action is not False else None

    def _get_vs_reader(self) -> Any:
        """懒加载虚拟屏（首次使用才实例化）"""
        if self._vs_reader is None:
            try:
                from common.L4_0_engines.cognitive.virtual_screen_hud import (
                    VirtualScreenReaderHud,
                )
                self._vs_reader = VirtualScreenReaderHud.get_instance()
            except Exception as e:
                logger.warning("意识态决策网关: 虚拟屏不可用(降级仅 probe): %s", e)
                self._vs_reader = False
        return self._vs_reader if self._vs_reader is not False else None

    # ── 决策源：意识态量 ──

    def _metrics(self) -> Dict[str, float]:
        """意识态量：全局相干性 + 熵 + 态矢演化稳定度（漂移速率）

        stability：当前 state_vec vs 上次决策快照的 L2 漂移（首次=0）。
        不调用 evolve（不污染状态），只读快照差分。
        """
        gs = self._registry.get_global_space()
        if gs is None:
            return {"coherence": -1.0, "entropy": -1.0, "stability": -1.0,
                    "ok": False}
        try:
            m = self._registry.global_metrics()
            coherence = float(m.get("coherence", -1.0))
            entropy = float(m.get("entropy", -1.0))
            cur = gs._state_vec_param.detach().clone()
            if self._last_state_snapshot is None:
                stability = 0.0
            else:
                stability = float((cur - self._last_state_snapshot).norm().item())
            return {"coherence": coherence, "entropy": entropy,
                    "stability": stability, "ok": True}
        except Exception as e:
            logger.warning("意识态量读取失败: %s", e)
            return {"coherence": -1.0, "entropy": -1.0, "stability": -1.0,
                    "ok": False}

    # ── [P986 6.2] 意识态危机通道（nociception → 意识态 → 存续决策） ──

    def inject_nociception_crisis(self, pain: float) -> None:
        """跳1终点：nociception.pain → 意识态危机通道（累加，钳制[0,1]）。

        独立于 _metrics() 的 coherence/entropy/stability 物理量，是意识态的附加危机维度。
        配置 crisis_bridge.enabled=false 时直接返回（零回归）。
        """
        if not self._crisis_bridge_enabled:
            return
        try:
            p = max(0.0, min(1.0, float(pain)))
            with self._crisis_lock:
                self._crisis_level = min(
                    1.0, self._crisis_level + p * self._crisis_gain)
                self._crisis_last_ts = time.time()
        except Exception as e:  # noqa: BLE001 — L8 危机通道写入失败不影响主流程
            logger.warning("inject_nociception_crisis 执行失败: %s", e)

    def get_crisis_modulation(self) -> float:
        """跳2：返回当前意识态危机调制（指数衰减，[0,1]）。

        公式：modulation = level * exp(-Δt / decay_tau)。
        未启用/无危机/异常 → 0.0（零回归）。供 EmotionSurvivalEngine._select_survival_action 读取。
        """
        if not self._crisis_bridge_enabled or self._crisis_level <= 0.0:
            return 0.0
        try:
            import math
            with self._crisis_lock:
                if self._crisis_last_ts <= 0.0:
                    return 0.0
                dt = max(0.0, time.time() - self._crisis_last_ts)
                decayed = self._crisis_level * math.exp(
                    -dt / max(0.1, self._crisis_decay_tau))
                return round(float(decayed), 4)
        except Exception as e:  # noqa: BLE001 — L8 读取失败返回 0
            logger.warning("get_crisis_modulation 执行失败: %s", e)
            return 0.0

    def _gate(self, metrics: Dict[str, float]) -> bool:
        """清醒且稳定 → 可自发决策（判定逻辑，可独立测）"""
        if not metrics.get("ok", False):
            return False
        base = bool(metrics["coherence"] >= self.coherence_min
                    and self.entropy_min <= metrics["entropy"] <= self.entropy_max
                    and metrics["stability"] <= self.stability_max)
        # [脑干预引] RAS 唤醒增益调制：深度低唤醒抑制自发决策（L8 降级原判定）
        if base and getattr(self, "brainstem_gate", True):
            try:
                from common.L4_0_engines.cognitive.brainstem import BrainstemRegulator
                gain = float(BrainstemRegulator().ras_gain())
                if gain < float(getattr(self, "ras_gain_min", 0.3)):
                    return False
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_gate 执行失败: %s", e)
        return base

    # ── 用户意图优先（不覆盖用户 Skill 意图，硬约束） ──

    @staticmethod
    def _has_user_intent(perception: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(perception, dict):
            return False
        if perception.get("_tool_request") or perception.get("_action_request") \
                or perception.get("_read_request"):
            return True
        text = str(perception.get("_input_text") or "")
        if "@" in text:
            # 常见工具调用前缀 @工具名
            for seg in text.replace("，", " ").replace(",", " ").split():
                if seg.startswith("@"):
                    return True
        return False

    # ── 自发候选（白名单无害动作） ──

    def _run_probe(self) -> Dict[str, Any]:
        """自发环境探针：写探针文件 + 环境回读（字节变化=可量化实证）"""
        action = self._get_action()
        if action is None:
            return {"ok": False, "error": "动作闭环不可用"}
        ar = action.execute_action(
            {"name": "probe_file", "backend": "physical"})
        return {"ok": bool(ar.get("ok")), "env_changed": ar.get("env_changed"),
                "env": ar.get("env"), "detail": ar.get("outcome")}

    def _run_look(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        """自发"看"：注入自发请求 → 虚拟屏抓帧（复用 read_if_requested）"""
        vs = self._get_vs_reader()
        if vs is None:
            return {"ok": False, "error": "虚拟屏不可用"}
        perception["_read_request"] = {"source": "consciousness_spontaneous"}
        try:
            meta = vs.read_if_requested(perception)
            return {"ok": bool(meta.get("ok")), "mode": meta.get("mode"),
                    "source": meta.get("source"), "meta": meta}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("自发看失败(降级): %s", e)
            return {"ok": False, "error": str(e)[:80]}

    def _run_learn(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        """自发学习（Phase 10-自主数据 P0-3）：缺口→查资料→配对沉淀（委托补丁模块）"""
        try:
            from common.L4_0_engines.cognitive.autonomous_learning import (
                AutonomousLearner,
            )
            learner = AutonomousLearner.get_instance()
            r = learner.learn(perception)
            return {"ok": bool(r.get("flow_ok")), "learn": r}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("自发学习不可用(降级): %s", str(e)[:80])
            return {"ok": False, "error": str(e)[:80]}

    def _current_mem_usage(self) -> Optional[float]:
        """[P785] 读当前内存占用比(0-1)。走 OSAL scan_hardware；不可用→None（L8 降级）。"""
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            hw = get_os_adapter().scan_hardware()
            pct = float(hw.memory.used_percent)
            return pct / 100.0 if pct > 1.5 else pct
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_current_mem_usage 执行失败: %s", e)
            return None

    def _run_notify(self) -> Dict[str, Any]:
        """[P785] 自发系统通知：内核 self_monitor 判断→OSAL.show_notification。

        门控（全满足才发射）：p785.enabled / 内存超阈值 / 冷却 / 限流。
        失败安全：任意异常→返回 ok=False，不炸决策链。
        """
        cfg = self._p785
        if not cfg.get("enabled", False):
            return {"ok": False, "skipped": "p785.enabled=false"}
        now = time.time()
        if now - self._p785_notify_hour_window > 3600:
            self._p785_notify_hour_window = now
            self._p785_notify_count_hour = 0
        if self._p785_notify_count_hour >= cfg["max_per_hour"]:
            return {"ok": False, "skipped": "rate_limited_per_hour"}
        if now - self._p785_last_notify_at < cfg["cooldown_s"]:
            return {"ok": False, "skipped": "cooldown"}
        mem = self._current_mem_usage()
        if mem is None:
            return {"ok": False, "skipped": "mem_unknown"}
        if mem < cfg["mem_high_threshold"]:
            return {"ok": False, "skipped": "mem_normal",
                    "mem": mem, "threshold": cfg["mem_high_threshold"]}
        action = self._get_action()
        if action is None:
            return {"ok": False, "error": "动作闭环不可用"}
        ar = action.execute_action({
            "name": "notify", "backend": "physical",
            "title": cfg["title"],
            "message": f"自我监测：内存占用 {mem*100:.0f}%（阈值 {cfg['mem_high_threshold']*100:.0f}%）",
        })
        self._p785_last_notify_at = now
        self._p785_notify_count_hour += 1
        return {"ok": bool(ar.get("ok")), "mem": mem,
                "threshold": cfg["mem_high_threshold"],
                "detail": ar.get("outcome")}

    # ── 决策入口 ──

    # [P447] 念头源：矩阵念头 → 自发目标（可选接入，配置 p447.enabled 默认关）

    def _load_thought_enabled(self) -> bool:
        """读取 p447.thought_generation.enabled（走 config_router，L8 默认关）"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _c = load_yaml_config("unified_training") or {}
            return bool(((_c.get("p447") or {}).get("thought_generation") or {})
                        .get("enabled", False))
        except Exception as e:  # noqa: BLE001 — L8 读取失败 → 禁用念头源
            logger.warning("_load_thought_enabled 执行失败: %s", e)
            return False

    def _load_p785_config(self) -> Dict[str, Any]:
        """[P785] 读 unified_training.yaml p785 段（走 config_router，L8 默认关/安全）。

        返回 {enabled, mem_high_threshold, title, cooldown_s, max_per_hour}。
        任意异常 → enabled=False（失败安全：行动端默认不发射）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _c = load_yaml_config("unified_training") or {}
            p = _c.get("p785") or {}
            n = p.get("notify") or {}
            return {
                "enabled": bool(p.get("enabled", False)),
                "mem_high_threshold": float(n.get("mem_high_threshold", 0.85)),
                "title": str(n.get("title", "天道系统")),
                "cooldown_s": float(n.get("cooldown_s", 300)),
                "max_per_hour": int(n.get("max_per_hour", 6)),
            }
        except Exception as e:  # noqa: BLE001 — L8 读取失败 → 行动端关闭
            logger.warning("_load_p785_config 执行失败: %s", e)
            return {"enabled": False, "mem_high_threshold": 0.85,
                    "title": "天道系统", "cooldown_s": 300, "max_per_hour": 6}

    def _get_thought_matrix(self) -> Any:
        """懒加载 CognitiveMatrixCore 单例（L8：不可用 → None，念头源禁用）"""
        if self._thought_matrix is None:
            try:
                from common.L4_1_models.matrix.core import CognitiveMatrixCore
                self._thought_matrix = CognitiveMatrixCore.get_instance()
            except Exception as _e:  # noqa: BLE001 — L8
                logger.debug("念头矩阵不可用(禁用念头源): %s", _e)
                self._thought_matrix = False
        return self._thought_matrix if self._thought_matrix is not False else None

    def _thought_goal(self) -> Optional[str]:
        """矩阵念头 → 自发目标；命中返回目标，否则 None 回退现有判定。

        取念头中 confidence 最高的一条，按其 label 映射到自发目标
        （explore / self_monitor）；无念头/矩阵不可用/未启用 → None。
        """
        if not self._thought_enabled:
            return None
        m = self._get_thought_matrix()
        if m is None or not hasattr(m, "generate_thought"):
            return None
        try:
            r = m.generate_thought(force=True)
            if not r.get("enabled"):
                return None
            ths = r.get("thoughts") or []
            if not ths:
                return None
            goal = _THOUGHT_TO_GOAL.get(str(ths[0].get("label", "")))
            if goal:
                self._call_stats["thought"] += 1
                return goal
            return None
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("念头→目标失败(回退现有判定): %s", _e)
            return None

    # [Phase 10-闭环] 自发目标生成（魂侧：意识态→"想什么"）
    def spontaneous_goal(self) -> str:
        """由意识态量推导自发目标（魂的意图，魄不产生）

        - 熵较高且稳定 → explore（新奇可探索）
        - 清醒且稳定   → self_monitor（自我监测）
        - 其余         → passive（不主动，保持被动）
        """
        if not self.ok:
            return "passive"
        # [P447] 念头源（可选，默认关）：矩阵念头命中 → 优先作为自发目标
        tg = self._thought_goal()
        if tg is not None:
            return tg
        m = self._metrics()
        if not m.get("ok", False):
            return "passive"
        stable = m["stability"] <= self.goal_explore_stability_max
        if stable and m["entropy"] > self.goal_explore_entropy_min:
            return "explore"
        if stable and m["coherence"] >= self.coherence_min:
            return "self_monitor"
        return "passive"

    # [Phase 10-闭环] 评估-奖励（魂侧：回读 vs 目标 → 有效性判断）
    def evaluate_loopback(self, goal: str, result: Any) -> float:
        """环境回读结果 vs 目标 → 奖励信号（魄采魂判：魄只采集，魂判断）

        - explore + 回读有变化（env_changed / 帧注入）→ +1.0（探索到新奇=有效）
        - self_monitor + 探针状态可读 → +0.5
        - 失败 → -0.5；未知 → 0.0
        """
        if not isinstance(result, dict) or not self.ok:
            return 0.0
        ok = bool(result.get("ok"))
        if goal == "explore":
            changed = bool(result.get("env_changed")) or \
                bool(result.get("vision") is not None) or \
                bool(result.get("mode") == "virtual_screen")
            return 1.0 if (ok and changed) else -0.5
        if goal == "self_monitor":
            env = result.get("env") or {}
            readable = bool(env.get("exists", False)) or bool(env)
            return 0.5 if (ok and readable) else -0.5
        return 0.0

    # [Phase 10-闭环] 经验学习（魂学：奖励 → 目标候选加权）
    def update_policy(self, goal: str, reward: float) -> float:
        """有效决策强化（bandit-lite，非训练引擎）：目标权重随奖励调整

        正奖励 → 该目标权重上升（跨决策连贯：下次更倾向有效目标）。
        """
        if goal not in self._goal_policy or reward == 0.0:
            return 0.0
        lo, hi = self.policy_clip
        old = self._goal_policy[goal]
        new = min(hi, max(lo, old + 0.2 * reward))
        self._goal_policy[goal] = new
        if reward > 0:
            self._last_goal = goal
        return new - old

    def decide(self, perception: Optional[Dict[str, Any]] = None,
               goal: Optional[str] = None) -> Dict[str, Any]:
        """意识态驱动自主决策（无用户意图时自发感知；L8 失败不 crash）

        Returns:
            {"mode": "user_intent"|"throttled"|"idle"|"off"|"decided", ...}
        """
        if not self.ok:
            self._call_stats["off"] += 1
            return {"mode": "off"}
        self._call_stats["decide"] += 1
        perception = perception if isinstance(perception, dict) else {}
        # 1. 用户意图优先（不覆盖）
        if self._has_user_intent(perception):
            self._call_stats["user_intent"] += 1
            return {"mode": "user_intent"}
        # 2. 节流
        now = time.time()
        if now - self._last_decision_at < self.min_interval_s:
            self._call_stats["throttled"] += 1
            return {"mode": "throttled"}
        # 3. 意识态判定（清醒且稳定）
        metrics = self._metrics()
        if not self._gate(metrics):
            self._call_stats["idle"] += 1
            return {"mode": "idle", "metrics": metrics}
        # 4. 自发目标（魂侧意图：显式传入 > 上次有效目标惯性 > 当前意识态推导）
        eff_goal = goal or self._last_goal or self.spontaneous_goal()
        if eff_goal == "passive":
            self._call_stats["idle"] += 1
            return {"mode": "idle", "goal": eff_goal, "metrics": metrics}
        # 4.5 [P785] 行动端接通：self_monitor 目标且 p785.enabled → 先试自发系统通知。
        # 门控全过且 osal.show_notification 成功 → 本步即"内核判断→系统动作"闭环实证；
        # 跳过（内存正常/冷却/限流/开关关）→ 落回原候选选择，零行为变化。
        action_name: Optional[str] = None
        result: Dict[str, Any] = {}
        if eff_goal == "self_monitor" and self._p785.get("enabled", False):
            _nr = self._run_notify()
            if _nr.get("ok"):
                action_name = "notify"
                result = _nr
        # 5. 自发候选（目标驱动 + 反思抑制表过滤 P0-3，避免连续失败）
        if action_name is None:
            action_name = self._select_candidate(eff_goal)
        if action_name is None:
            return {"mode": "idle", "goal": eff_goal}
        if not result:
            if action_name == "probe":
                result = self._run_probe()
            elif action_name == "look":
                result = self._run_look(perception)
            elif action_name == "learn":
                result = self._run_learn(perception)
        # 6. 记录决策日志 + 快照
        self._last_decision_at = now
        gs = self._registry.get_global_space()
        if gs is not None:
            self._last_state_snapshot = gs._state_vec_param.detach().clone()
        entry = {
            "time": time.strftime("%H:%M:%S"),
            "goal": eff_goal,
            "action": action_name,
            "metrics": {k: round(float(v), 4) if isinstance(v, (int, float))
                        else v for k, v in metrics.items()},
            "result": result,
        }
        self._decision_log.append(entry)
        if len(self._decision_log) > 100:
            self._decision_log = self._decision_log[-100:]
        self._call_stats["decided"] += 1
        return {"mode": "decided", "goal": eff_goal, "action": action_name,
                "metrics": metrics, "result": result}

    # [Phase 10-补丁 P0-3] 候选选择：目标驱动排序 + 反思抑制表过滤（L8 反思不可用→不抑制）
    def _select_candidate(self, goal: str) -> Optional[str]:
        candidates = list(self.actions)
        if not candidates:
            return None
        if goal == "self_monitor" and "probe" in candidates:
            candidates = ["probe"] + [a for a in candidates if a != "probe"]
        else:
            start = len(self._decision_log) % len(candidates)
            candidates = candidates[start:] + candidates[:start]
        # [Phase 10-补丁2 P0-4] 记忆亲和度排序（历史失败软降权；无经验→原列表）
        mr = self._get_memory_recall()
        if mr is not None:
            candidates = mr.action_affinity(goal, candidates) or candidates
        refl = self._get_reflection()
        if refl is not None:
            return refl.suggest(goal, candidates)
        return candidates[0]

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ConsciousnessDecisionGateway (Phase 10-意识态决策)",
            "ok": self.ok,
            "enabled": self.enabled,
            "thresholds": {
                "coherence_min": self.coherence_min,
                "entropy_range": [self.entropy_min, self.entropy_max],
                "stability_max": self.stability_max,
            },
            "min_interval_s": self.min_interval_s,
            "actions": self.actions,
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
            "decision_log": list(self._decision_log[-10:]),
        }


__all__ = ["ConsciousnessDecisionGateway", "_SAFE_ACTIONS"]
