# -*- coding: utf-8 -*-
"""
CompositeSkill - 组合 Skill 基类

将多个子 Skill 编排为一个复合 Skill。每个 CompositeSkill 持有一个
编排计划（orchestration plan），定义子 Skill 的执行顺序和协作模式。

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第八章 Phase 4

三种协作模式:
  - pipeline_with_feedback: 链式流水线，上一 Skill 输出→下一 Skill 输入；
    置信度不足时回溯重试
  - parallel_voting: 所有子 Skill 并行执行同一输入，投票聚合结果
  - hierarchical: 按 role 字段分层级执行（底层→高层）

硬约束合规:
  - 不重造：复用 WorkflowRegistry.execute 调用子 Skill
  - 动态激活+优雅降级：子 Skill 未激活时跳过并记日志
  - 所有接线规则包含 priority：子 Skill 按 slot.priority 排序
  - 遗忘机制集成：低成功率子 Skill 自动降级
"""


from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill

logger = logging.getLogger(__name__)


# ── 编排计划数据结构 ──────────────────────────────────

@dataclass
class SkillSlot:
    """子 Skill 槽位 — 定义组合 Skill 中的一个子 Skill 角色"""
    skill_id: str              # 子 Skill 的 SKILL_ID
    role: str = "default"      # 角色（用于 hierarchical 排序）
    priority: int = 50         # 接线优先级（数字小先执行，硬约束）
    pass_input: bool = True    # 是否将上一 Skill 输出作为输入（pipeline 模式）
    fallback_passthrough: bool = True  # 子 Skill 失败时是否透传输入


@dataclass
class OrchestrationPlan:
    """编排计划 — 定义组合 Skill 的执行策略"""
    collaboration_type: str = "pipeline_with_feedback"  # 三种模式之一
    skill_slots: List[SkillSlot] = field(default_factory=list)
    confidence_threshold: float = 0.7   # pipeline_with_feedback 的回溯阈值
    max_iterations: int = 3             # pipeline_with_feedback 的最大回溯次数
    role_priorities: Dict[str, int] = field(default_factory=dict)
    # 默认角色优先级（数字小越底层）
    _DEFAULT_ROLE_PRIORITIES = {
        "input_processing": 0,
        "perception": 1,
        "feature_extraction": 1,
        "core_cognition": 2,
        "memory": 3,
        "reasoning": 4,
        "verification": 5,
        "output_generation": 6,
    }

    def __post_init__(self):
        if not self.role_priorities:
            self.role_priorities = dict(self._DEFAULT_ROLE_PRIORITIES)

    def get_role_priority(self, role: str) -> int:
        return self.role_priorities.get(role, 99)


# ── CompositeSkill 基类 ──────────────────────────────────

class CompositeSkill(WorkflowSkill):
    """组合 Skill — 编排多个子 Skill 形成高级功能

    与内置/学习型 Skill 的区别:
      - 内置 Skill: 处理器逻辑硬编码（如 BuilderReviewerSkill）
      - 学习型 Skill: 处理器用软标签匹配（训练产出）
      - 组合 Skill: 无自己的处理器，编排子 Skill 执行

    生命周期:
      1. 通过 YAML 配置或代码定义编排计划
      2. 注册到 WorkflowRegistry
      3. 激活时检查所有子 Skill 是否已注册（不要求已激活，执行时再检查）
      4. 执行时按 collaboration_type 调度子 Skill

    用法（代码定义）:
        plan = OrchestrationPlan(
            collaboration_type="pipeline_with_feedback",
            skill_slots=[
                SkillSlot(skill_id="seed_injection", role="input_processing", priority=10),
                SkillSlot(skill_id="cognitive_gradient", role="core_cognition", priority=20),
                SkillSlot(skill_id="information_flow", role="output_generation", priority=30),
            ],
        )
        composite = CompositeSkill(plan=plan, skill_id="seed_to_flow")
        registry.register(composite.__class__)

    用法（YAML 定义）:
        参见 configs/services/pipelines/composite_skills.yaml 和 composite/loader.py
    """

    SKILL_ID = "composite_base"
    SKILL_NAME = "组合工作流基类"
    SKILL_VERSION = "1.0.0"
    SKILL_LAYER = "L4"
    SKILL_TYPE = WorkflowSkill.SKILL_TYPE_COMPOSITE

    # 组合 Skill 默认需要左右脑（因为子 Skill 可能涉及双脑）
    REQUIRED_HEMISPHERES = ["left", "right"]
    REQUIRED_TRACTS = []
    PRIORITY = 60  # 组合 Skill 优先级低于内置和学习型

    def __init__(
        self,
        plan: Optional[OrchestrationPlan] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config=config)
        self._plan: Optional[OrchestrationPlan] = plan
        # 通过 config 注入 registry 引用（避免循环依赖）
        self._registry = (config or {}).get("registry")

        # 如果 config 中有 plan 定义（从 YAML 加载），构造 plan
        if self._plan is None and config and "plan" in config:
            self._plan = self._build_plan_from_dict(config["plan"])

        # 执行统计（按子 Skill 维度）
        self._sub_skill_stats: Dict[str, Dict[str, int]] = {}

    def _build_plan_from_dict(self, plan_dict: Dict[str, Any]) -> OrchestrationPlan:
        """从字典构造编排计划（YAML 加载用）"""
        slots = []
        for slot_dict in plan_dict.get("skill_slots", []):
            slots.append(SkillSlot(
                skill_id=slot_dict.get("skill_id", ""),
                role=slot_dict.get("role", "default"),
                priority=int(slot_dict.get("priority", 50)),
                pass_input=slot_dict.get("pass_input", True),
                fallback_passthrough=slot_dict.get("fallback_passthrough", True),
            ))
        return OrchestrationPlan(
            collaboration_type=plan_dict.get("collaboration_type", "pipeline_with_feedback"),
            skill_slots=slots,
            confidence_threshold=float(plan_dict.get("confidence_threshold", 0.7)),
            max_iterations=int(plan_dict.get("max_iterations", 3)),
            role_priorities=plan_dict.get("role_priorities", {}),
        )

    def _on_activate(
        self,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活：检查编排计划和 registry 是否可用"""
        if self._plan is None:
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — 缺少编排计划"
            )
            return False

        if self._registry is None:
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — 缺少 registry 引用"
            )
            return False

        # 检查所有子 Skill 是否已注册（不要求已激活，执行时再检查）
        missing_skills = []
        for slot in self._plan.skill_slots:
            if not self._registry.get_skill_info(slot.skill_id):
                missing_skills.append(slot.skill_id)

        if missing_skills:
            # 优雅降级：记录缺失的子 Skill，但不直接失败
            # 执行时会跳过缺失的子 Skill
            logger.warning(
                f"[{self.SKILL_ID}] 部分子 Skill 未注册: {missing_skills}，"
                f"执行时将跳过"
            )

        # 初始化子 Skill 统计
        for slot in self._plan.skill_slots:
            self._sub_skill_stats[slot.skill_id] = {
                "executed": 0, "succeeded": 0, "failed": 0, "skipped": 0,
            }

        return True

    def _on_deactivate(self) -> None:
        """停用：清理子 Skill 统计"""
        self._sub_skill_stats.clear()

    def _execute(self, input_data: Any) -> Any:
        """执行组合 Skill — 按 collaboration_type 调度子 Skill"""
        if self._plan is None or self._registry is None:
            return {"error": "no_plan_or_registry", "result": None}

        collab = self._plan.collaboration_type
        try:
            if collab == "pipeline_with_feedback":
                return self._run_pipeline_with_feedback(input_data)
            elif collab == "parallel_voting":
                return self._run_parallel_voting(input_data)
            elif collab == "hierarchical":
                return self._run_hierarchical(input_data)
            else:
                logger.warning(
                    f"[{self.SKILL_ID}] 未知协作模式 {collab}，"
                    f"回退到 pipeline_with_feedback"
                )
                return self._run_pipeline_with_feedback(input_data)
        except Exception as e:
            logger.error(
                f"[{self.SKILL_ID}] 执行失败: {e}",
                exc_info=True,
            )
            return {"error": str(e), "result": None}

    # ── 三种协作模式实现 ──────────────────────────────────

    def _run_pipeline_with_feedback(self, input_data: Any) -> Any:
        """链式流水线 + 置信度反馈回溯

        按 priority 排序子 Skill，链式执行；置信度不足时回溯重试。
        """
        slots = sorted(self._plan.skill_slots, key=lambda s: s.priority)
        threshold = self._plan.confidence_threshold
        max_iter = self._plan.max_iterations

        current_input = input_data
        last_result = input_data

        for iteration in range(max_iter):
            result = current_input
            confidence = 1.0

            for slot in slots:
                result, slot_conf = self._execute_sub_skill(slot, result)
                confidence = min(confidence, slot_conf)

            last_result = result
            if confidence >= threshold:
                return {
                    "result": result,
                    "confidence": confidence,
                    "iterations": iteration + 1,
                    "mode": "pipeline_with_feedback",
                }
            # 置信度不足，用当前结果作为下一轮输入回溯
            current_input = result

        return {
            "result": last_result,
            "confidence": confidence,
            "iterations": max_iter,
            "mode": "pipeline_with_feedback",
            "note": "max_iterations_reached",
        }

    def _run_parallel_voting(self, input_data: Any) -> Any:
        """并行执行 + 投票聚合

        所有子 Skill 并行执行同一输入，对结果投票/聚合。
        """
        results = []
        for slot in self._plan.skill_slots:
            result, _ = self._execute_sub_skill(slot, input_data)
            if result is not None:
                results.append(result)

        if not results:
            return {"result": input_data, "mode": "parallel_voting", "note": "all_skipped"}

        aggregated = self._aggregate_votes(results)
        return {
            "result": aggregated,
            "vote_count": len(results),
            "mode": "parallel_voting",
        }

    def _run_hierarchical(self, input_data: Any) -> Any:
        """按角色优先级分层执行

        按 role 字段排序（底层→高层），链式执行。
        """
        slots = sorted(
            self._plan.skill_slots,
            key=lambda s: self._plan.get_role_priority(s.role),
        )

        result = input_data
        for slot in slots:
            result, _ = self._execute_sub_skill(slot, result)

        return {
            "result": result,
            "mode": "hierarchical",
            "layers": len(slots),
        }

    # ── 子 Skill 执行 ──────────────────────────────────

    def _execute_sub_skill(
        self,
        slot: SkillSlot,
        input_data: Any,
    ) -> tuple:
        """执行单个子 Skill

        Args:
            slot: 子 Skill 槽位
            input_data: 输入数据

        Returns:
            (result, confidence) 元组
        """
        stats = self._sub_skill_stats.setdefault(slot.skill_id, {
            "executed": 0, "succeeded": 0, "failed": 0, "skipped": 0,
        })

        # 检查子 Skill 是否已激活
        if not self._registry.is_active(slot.skill_id):
            stats["skipped"] += 1
            logger.debug(
                f"[{self.SKILL_ID}] 子 Skill {slot.skill_id} 未激活，跳过"
            )
            # 优雅降级：透传输入
            if slot.fallback_passthrough:
                return input_data, 0.5
            return None, 0.0

        # 准备输入
        skill_input = input_data if slot.pass_input else None

        # 执行
        stats["executed"] += 1
        try:
            result = self._registry.execute(slot.skill_id, skill_input)
            if result is None:
                stats["failed"] += 1
                if slot.fallback_passthrough:
                    return input_data, 0.3
                return None, 0.0

            stats["succeeded"] += 1
            # 从结果提取置信度
            confidence = self._extract_confidence(result)
            return result, confidence
        except Exception as e:
            stats["failed"] += 1
            logger.warning(
                f"[{self.SKILL_ID}] 子 Skill {slot.skill_id} 执行异常: {e}",
                exc_info=True,
            )
            if slot.fallback_passthrough:
                return input_data, 0.2
            return None, 0.0

    @staticmethod
    def _extract_confidence(result: Any) -> float:
        """从子 Skill 输出中提取置信度"""
        if isinstance(result, dict):
            for key in ("confidence", "score", "review_score", "success_rate"):
                val = result.get(key)
                if isinstance(val, (int, float)):
                    return float(val)
        return 0.8  # 默认置信度

    @staticmethod
    def _aggregate_votes(results: List[Any]) -> Any:
        """聚合投票结果（dict 取平均，非 dict 取第一个）"""
        if not results:
            return None
        if len(results) == 1:
            return results[0]
        if all(isinstance(r, dict) for r in results):
            keys = set().union(*[r.keys() for r in results])
            merged: Dict[str, Any] = {}
            for key in keys:
                vals = [r.get(key) for r in results if key in r]
                if vals and all(isinstance(v, (int, float)) for v in vals):
                    merged[key] = sum(vals) / len(vals)
                elif vals:
                    merged[key] = vals[0]
            return merged
        return results[0]

    # ── 状态查询 ──────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        """扩展状态报告（含组合 Skill 特有信息）"""
        status = super().get_status()
        status["collaboration_type"] = (
            self._plan.collaboration_type if self._plan else "none"
        )
        status["sub_skill_count"] = (
            len(self._plan.skill_slots) if self._plan else 0
        )
        status["sub_skill_ids"] = (
            [s.skill_id for s in self._plan.skill_slots] if self._plan else []
        )
        status["sub_skill_stats"] = dict(self._sub_skill_stats)
        return status

    def get_low_performing_sub_skills(self, threshold: float = 0.3) -> List[str]:
        """获取成功率低的子 Skill（供遗忘机制降级）

        Args:
            threshold: 成功率阈值

        Returns:
            成功率低于阈值的子 skill_id 列表
        """
        low_performers = []
        for sid, stats in self._sub_skill_stats.items():
            total = stats["executed"]
            if total < 5:  # 样本不足
                continue
            success_rate = stats["succeeded"] / total
            if success_rate < threshold:
                low_performers.append(sid)
        return low_performers
