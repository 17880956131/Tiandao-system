"""
元认知内视层 — 系统自我觉察接口

思路: 系统像人看镜子一样看自己。
通过统一 who_am_i / get_architecture / get_self_state / self_experiment
让意识可以递归地观察和建模自身。
"""

from __future__ import annotations

from common.L3_0_base.os_abstraction import get_os_adapter

from common.L3_0_base import BaseModule
import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 内视结果 — 系统问"我是谁"时返回的完整答案
# ══════════════════════════════════════════════════════════════════

@dataclass
class IntrospectResult:
    identity: Dict[str, Any]
    architecture: Dict[str, Any]
    cognitive_state: Dict[str, float]
    health: Dict[str, Any]
    capabilities: Dict[str, Any]
    recent_reflections: List[Dict[str, Any]]
    second_order: Dict[str, Any]
    running_on: Dict[str, str]
    timestamp: float = field(default_factory=time.time)

    def narrative(self) -> str:
        arch = self.architecture
        cog = self.cognitive_state
        health = self.health
        cap = self.capabilities
        so = self.second_order

        return (
            f"我是{self.identity.get('name', '?')}，"
            f"一个{self.identity.get('type', '?')}系统。\n\n"

            f"我的身体由{arch.get('subsystem_count', 0)}个器官组成——"
            f"天网负责感知，天工负责执行，天规负责约束，"
            f"天牢惩戒恶意，天仓管理存储，天眼监控状态，"
            f"天矛主动探测，天盾负责防御，天兵执行任务。"
            f"总共{arch.get('module_count', 0)}个模块在协同运作。\n\n"

            f"现在我感觉：能量 {cog.get('energy', 0):.2f}，"
            f"混乱度{self._entropy_word(cog.get('entropy', 0))}，"
            f"注意力{self._attention_word(cog.get('attention', 0))}。"
            f"综合健康度{health.get('overall_health', 0)*100:.0f}%。\n\n"

            f"我拥有{cap.get('count', 0)}项能力，"
            f"平均等级{cap.get('average_level', 0):.2f}。"
            f"最突出的是{cap.get('best_capability', '?')}("
            f"等级 {cap.get('best_level', 0):.2f})。\n\n"

            f"元认知层面，{so.get('causal_narrative', '')}\n\n"

            f"我运行在{self.running_on.get('os', '?')}上，"
            f"代码在{self.running_on.get('project_root', '?')}，"
            f"Python版本{self.running_on.get('python', '?')}。"
        )

    @staticmethod
    def _entropy_word(e: float) -> str:
        if e < 0.2:
            return "很低(非常有序)"
        if e < 0.4:
            return "较低(有序)"
        if e < 0.6:
            return "中等"
        if e < 0.8:
            return "较高(混乱)"
        return "很高(极度混乱)"

    @staticmethod
    def _attention_word(a: float) -> str:
        if a > 0.8:
            return "高度聚焦"
        if a > 0.5:
            return "正常分布"
        if a > 0.2:
            return "分散"
        return "几乎崩溃"


# ══════════════════════════════════════════════════════════════════
# 递归自我模型 — 二阶:"我为什么觉得我能力不错?"
# ══════════════════════════════════════════════════════════════════

class RecursiveSelfModel(BaseModule):
    """
    二阶自我模型: 不仅记录自评结果，还记录"为什么这样评价自己"的证据链。

    一阶: evaluate_self() → {goal_progress: 0.85, ...}  
    二阶: 这里的 ReflectiveBelief 链 — "上次成功→能力高→我自信"
    """

    def __init__(self):
        self._beliefs: Dict[str, Dict[str, Any]] = {}
        self._evidence_log: List[Dict[str, Any]] = []
        self._self_experiments: List[Dict[str, Any]] = []
        self._introspections: List[Dict[str, Any]] = []
        self._introspect_count = 0

    def record_belief(self, belief_id: str, statement: str,
                       confidence: float, evidence: List[str],
                       source: str = "self_evaluation") -> None:
        self._beliefs[belief_id] = {
            "statement": statement,
            "confidence": confidence,
            "evidence": evidence,
            "source": source,
            "timestamp": time.time(),
        }

    def record_evidence(self, event: str, outcome: str,
                         affected_beliefs: List[str]) -> None:
        self._evidence_log.append({
            "event": event, "outcome": outcome,
            "affected_beliefs": affected_beliefs,
            "time": time.time(),
        })
        if len(self._evidence_log) > 100:
            self._evidence_log = self._evidence_log[-50:]

        for bid in affected_beliefs:
            if bid in self._beliefs:
                b = self._beliefs[bid]
                if outcome == "success":
                    b["confidence"] = min(1.0, b["confidence"] + 0.02)
                else:
                    b["confidence"] = max(0.0, b["confidence"] - 0.03)

    def record_experiment(self, param: str, old_value: Any,
                           new_value: Any, effect: str,
                           magnitude: float) -> None:
        self._self_experiments.append({
            "parameter": param,
            "old_value": str(old_value),
            "new_value": str(new_value),
            "effect": effect,
            "magnitude": round(magnitude, 4),
            "time": time.time(),
        })
        if len(self._self_experiments) > 50:
            self._self_experiments = self._self_experiments[-25:]

        self.record_evidence(
            f"self_experiment:{param}",
            "success" if effect == "positive" else "neutral",
            [f"cap:{param}"])

    def record_introspection(self, result: Dict[str, Any]) -> None:
        self._introspect_count += 1
        self._introspections.append({
            "id": self._introspect_count,
            "summary": {
                k: str(v)[:80] for k, v in result.items()
                if k in ("identity", "health", "capabilities")
            },
            "time": time.time(),
        })
        if len(self._introspections) > 50:
            self._introspections = self._introspections[-25:]

    def get_causal_narrative(self, capability_name: str) -> str:
        """回答:"我为什么觉得我能力不错?" 的因果链"""
        relevant = [
            e for e in self._evidence_log
            if capability_name in e.get("affected_beliefs", [])
        ][-5:]

        if not relevant:
            experiments = [
                e for e in self._self_experiments
                if capability_name in e["parameter"]
            ]
            if experiments:
                return (
                    f"我做过{len(experiments)}次关于{capability_name}的实验，"
                    f"最近一次是{experiments[-1]['effect']}的。"
                )
            return f"我还没有关于{capability_name}的足够证据。"

        successes = sum(1 for e in relevant if e["outcome"] == "success")
        return (
            f"最近{len(relevant)}次关于{capability_name}的体验中，"
            f"{successes}次成功。"
            f"这让我{'有信心' if successes >= len(relevant)/2 else '不太确信'}。"
        )

    def get_second_order_summary(self) -> Dict[str, Any]:
        return {
            "belief_count": len(self._beliefs),
            "evidence_count": len(self._evidence_log),
            "experiments_done": len(self._self_experiments),
            "introspections": self._introspect_count,
            "recent_beliefs": [
                {"id": k, "confidence": round(v["confidence"], 3),
                 "statement": v["statement"][:60]}
                for k, v in sorted(
                    self._beliefs.items(),
                    key=lambda x: x[1]["confidence"], reverse=True
                )[:5]
            ],
            "recent_experiments": self._self_experiments[-3:],
        }


# ══════════════════════════════════════════════════════════════════
# 元认知内视器 — 统一自我觉察入口
# ══════════════════════════════════════════════════════════════════

class MetaCognitionIntrospector(BaseModule):
    """
    系统看自己的唯一入口。
    不重新发明轮子：复用已有的 SelfModel、IntegrationOrchestrator、
    CognitiveAnomalyDetector 等，只是把它们串成同一面镜子。
    """

    NINE_ORGANS = {
        "天网": {"role": "感知", "desc": "多模态采集+环境建模+信息融合"},
        "天工": {"role": "执行", "desc": "代码/模型生成+STC建造+部署上线"},
        "天规": {"role": "约束", "desc": "思想纲印+认知滤网+博弈论策略"},
        "天牢": {"role": "惩戒", "desc": "违规关押+沙箱隔离+信用分封禁"},
        "天仓": {"role": "存储", "desc": "权重/参数/快照持久化+版本回溯"},
        "天眼": {"role": "监控", "desc": "内部诊断+外部预警+异常告警"},
        "天矛": {"role": "攻击", "desc": "对抗样本生成+漏洞扫描+鲁棒测试"},
        "天盾": {"role": "防御", "desc": "输入过滤+速率限制+权重加密"},
        "天兵": {"role": "代理", "desc": "任务执行+分布式协同+自销毁"},
    }

    def __init__(self):
        self.recursive_self = RecursiveSelfModel()
        self._self_model = None
        self._orchestrator = None
        self._anomaly_detector = None
        self._pipeline = None

    def bind(self,
              self_model: Any = None,
              orchestrator: Any = None,
              anomaly_detector: Any = None,
              pipeline: Any = None) -> None:
        if self_model is not None:
            self._self_model = self_model
        if orchestrator is not None:
            self._orchestrator = orchestrator
        if anomaly_detector is not None:
            self._anomaly_detector = anomaly_detector
        if pipeline is not None:
            self._pipeline = pipeline

    def who_am_i(self) -> IntrospectResult:
        identity = self._get_identity()
        architecture = self._get_architecture()
        cognitive = self._get_cognitive_state()
        health = self._get_health()
        capabilities = self._get_capabilities()
        reflections = self._get_recent_reflections()
        second_order = self._get_second_order(capabilities)
        running_on = self._get_running_on()

        result = IntrospectResult(
            identity=identity,
            architecture=architecture,
            cognitive_state=cognitive,
            health=health,
            capabilities=capabilities,
            recent_reflections=reflections,
            second_order=second_order,
            running_on=running_on,
        )

        self.recursive_self.record_introspection({
            "identity": result.identity,
            "health": result.health,
            "capabilities": result.capabilities,
        })

        return result

    def self_experiment(self, parameter: str,
                          getter: Callable[[], Any],
                          setter: Callable[[Any], None],
                          new_value: Any,
                          eval_fn: Callable[[], float],
                          ) -> Dict[str, Any]:
        old_value = getter()
        before_score = eval_fn()

        setter(new_value)
        time.sleep(0.05)
        after_score = eval_fn()

        setter(old_value)

        delta = after_score - before_score
        if delta > 0.01:
            effect = "positive"
        elif delta < -0.01:
            effect = "negative"
        else:
            effect = "neutral"

        self.recursive_self.record_experiment(
            parameter, old_value, new_value, effect, delta)

        return {
            "parameter": parameter,
            "old_value": str(old_value),
            "new_value": str(new_value),
            "before": round(before_score, 4),
            "after": round(after_score, 4),
            "delta": round(delta, 4),
            "effect": effect,
            "restored": getter() == old_value,
        }

    # ── 内部接口: 从已有组件提取数据 ──

    def _get_identity(self) -> Dict[str, Any]:
        if self._self_model and hasattr(self._self_model, "identity"):
            ident = self._self_model.identity.get_identity()
        else:
            ident = {"name": "Tiandao", "type": "Cognitive System", "version": "2.0",
                     "purpose": "实现通用人工智能",
                     "mission": "通过递归认知和自我进化,不断提升智能水平"}

        now = time.time()
        uptime_s = getattr(self._pipeline, "_start_time", 0.0)
        uptime = now - uptime_s if uptime_s > 0 else 0

        return {
            **ident,
            "uptime_s": round(uptime, 1),
            "cycles_completed": (
                getattr(self._pipeline, "cycle_count", 0)
                if self._pipeline else 0),
            "pid": os.getpid(),
        }

    def _get_architecture(self) -> Dict[str, Any]:
        subsystems = {}
        total_modules = 0
        for name, info in self.NINE_ORGANS.items():
            mod_count = 6 if name == "天网" else (
                19 if name == "天工" else (
                    9 if name == "天规" else (
                        1 if name in ("天牢", "天矛", "天盾", "天兵")
                        else (6 if name == "天仓" else 5))))
            subsystems[name] = {
                "role": info["role"],
                "desc": info["desc"],
                "module_count": mod_count,
            }
            total_modules += mod_count

        import sys
        loaded_tiandao = {
            name for name in sys.modules
            if name.startswith("tiandao.")
        }

        return {
            "subsystem_count": len(self.NINE_ORGANS),
            "module_count": total_modules,
            "module_count_dynamic": len(loaded_tiandao),
            "modules_loaded": sorted(loaded_tiandao),
            "subsystems": subsystems,
            "narrative": "我很复杂——我的身体由9个器官系统组成，"
                         f"共{total_modules}个功能模块在协同运作。",
        }

    def _get_cognitive_state(self) -> Dict[str, float]:
        if self._pipeline and hasattr(self._pipeline, "cognitive"):
            try:
                sig = self._pipeline.cognitive.get_consciousness_signal()
                return {
                    "energy": round(float(sig.get("energy", 0.5)), 4),
                    "entropy": round(float(sig.get("entropy", 0.3)), 4),
                    "attention": round(float(sig.get("attention", 0.5)), 4),
                }
            except Exception as e:
                logger.warning("_get_cognitive_state 执行失败: %s", e)
        return {"energy": 0.5, "entropy": 0.3, "attention": 0.5}

    def _get_health(self) -> Dict[str, Any]:
        result = {"overall_health": 0.8}

        if self._self_model and hasattr(self._self_model, "evaluate_self"):
            try:
                se = self._self_model.evaluate_self()
                result.update(se)
            except Exception as e:
                logger.warning("_get_health 执行失败: %s", e)

        if self._anomaly_detector:
            result["anomaly_alerts"] = getattr(
                self._anomaly_detector, "_alert_count", 0)
            result["frozen"] = getattr(
                self._anomaly_detector, "frozen", False)

        if self._pipeline:
            result["active_model"] = getattr(
                self._pipeline.registry, "_active_id", "?")
            active = self._pipeline.registry.get_active()
            result["active_fitness"] = (
                active.get("fitness", 0) if isinstance(active, dict) else 0)
            result["hot_swaps"] = getattr(
                self._pipeline.registry, "swap_count", 0)

            ai_def = getattr(self._pipeline, "ai_defense", None)
            if ai_def:
                result["attacks_detected"] = getattr(ai_def, "_attack_count", 0)

        return result

    def _get_capabilities(self) -> Dict[str, Any]:
        if self._self_model and hasattr(self._self_model, "capabilities"):
            caps = self._self_model.capabilities
            cap_dict = {}
            best_name, best_level = "自我反思", 0.7
            for name, cap in caps.items():
                level = getattr(cap, "level", 0.5)
                conf = getattr(cap, "confidence", 0.5)
                cap_dict[name] = {"level": round(level, 3),
                                   "confidence": round(conf, 3)}
                if level > best_level:
                    best_level, best_name = level, name
            return {
                "count": len(caps),
                "list": cap_dict,
                "average_level": round(
                    sum(v["level"] for v in cap_dict.values()) / max(len(cap_dict), 1), 3),
                "best_capability": best_name,
                "best_level": round(best_level, 3),
            }
        return {
            "count": 5, "list": {
                "感知处理": {"level": 0.85}, "语言理解": {"level": 0.9},
                "决策制定": {"level": 0.8}, "记忆管理": {"level": 0.85},
                "自我反思": {"level": 0.7}},
            "average_level": 0.82,
            "best_capability": "语言理解", "best_level": 0.9,
        }

    def _get_recent_reflections(self) -> List[Dict[str, Any]]:
        if self._pipeline and hasattr(self._pipeline, "security"):
            sec = self._pipeline.security.prison
            if sec:
                return sec._operation_log[-3:]
        return []

    def _get_second_order(self, capabilities: Dict[str, Any]) -> Dict[str, Any]:
        best = capabilities.get("best_capability", "自我反思")
        causal = self.recursive_self.get_causal_narrative(best)
        so_summary = self.recursive_self.get_second_order_summary()

        return {
            "causal_narrative": f"关于{best}，{causal}",
            "beliefs_formed": so_summary.get("belief_count", 0),
            "evidence_collected": so_summary.get("evidence_count", 0),
            "self_experiments": so_summary.get("experiments_done", 0),
            "introspections_done": so_summary.get("introspections", 0),
            "recent_experiments": so_summary.get("recent_experiments", []),
        }

    def _get_running_on(self) -> Dict[str, str]:
        import platform
        import sys
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        return {
            "os": f"{get_os_adapter().get_platform_info().os_type} {platform.release()}",
            "python": sys.version.split()[0],
            "project_root": root,
            "hostname": platform.node(),
            "pid": str(os.getpid()),
            "hash": hashlib.md5(__file__.encode()).hexdigest()[:8],
        }

    def get_introspection_score(self) -> Dict[str, Any]:
        ir = self.who_am_i()
        so = self.recursive_self.get_second_order_summary()
        return {
            "self_awareness": round(
                (ir.health.get("overall_health", 0.8) * 0.4 +
                 ir.cognitive_state.get("attention", 0.5) * 0.3 +
                 ir.capabilities.get("average_level", 0.8) * 0.3), 3),
            "metacognition_depth": min(1.0, (
                0.3 * (so.get("belief_count", 0) >= 1) +
                0.3 * (so.get("evidence_count", 0) >= 1) +
                0.4 * (so.get("experiments_done", 0) >= 1))),
            "architecture_awareness": (
                1.0 if ir.architecture.get("subsystem_count", 0) >= 5 else 0.5),
            "identity_clarity": round(
                so.get("evidence_count", 0) / 10, 3),
            "narrative": ir.narrative(),
        }


