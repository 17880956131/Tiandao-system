# -*- coding: utf-8 -*-
"""
SkillOrchestrator - 技能编排器实现

在 FeatureAssembler 之上，用配置编排"哪些 Skill 注入哪些 Feature、
按什么顺序协作、何时切换"。支持三种统筹模式：
  - 1_to_n: 一个 Skill → 多个 Feature（如把"反幻觉"技能应用到问答/对话/摘要三个功能）
  - n_to_1: 多个 Skill → 一个 Feature（如把"感知+认知+记忆"三技能注入一个综合功能）
  - n_to_n: 多个 Skill ↔ 多个 Feature（认知协作编排，最复杂）

配置驱动：所有编排关系写在 configs/services/skill_orchestration.yaml，不改 Python 代码。
"""


from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base import BaseModule
from common.L3_0_base.base.feature.base_orchestrator import (
    BaseSkillOrchestrator,
    CollaborationType,
    OrchestrationMode,
)

logger = logging.getLogger(__name__)


@dataclass
class OrchestrationInstance:
    """一次编排实例 - 已构建好的可执行编排"""
    name: str
    description: str = ""
    mode: str = "n_to_n"
    collaboration_type: str = "pipeline_with_feedback"
    feature_slots: List[Dict[str, Any]] = field(default_factory=list)
    flow: List[Dict[str, Any]] = field(default_factory=list)
    scheduling: Dict[str, Any] = field(default_factory=dict)
    raw_config: Dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        """生成人类可读的编排说明"""
        lines = [
            f"Orchestration: {self.name}",
            f"  Mode: {self.mode}",
            f"  Collaboration: {self.collaboration_type}",
            f"  Features ({len(self.feature_slots)}):",
        ]
        for slot in self.feature_slots:
            role = slot.get("role", "")
            feat = slot.get("feature", "")
            skill = slot.get("skill_required", "")
            lines.append(f"    - {feat} (role={role}, skill={skill})")
        if self.flow:
            lines.append(f"  Flow ({len(self.flow)} steps):")
            for i, step in enumerate(self.flow):
                lines.append(f"    {i+1}. {step}")
        return "\n".join(lines)


class SkillOrchestrator(BaseSkillOrchestrator):
    """(P37 审计：项目共61个Orchestrator类。SkillOrchestrator是技能编排器(L5)，配置驱动的Skill/Feature协同调度，继承BaseSkillOrchestrator，模型是主动操控者+Skill是被动能力载体。)

    技能编排器 - 配置驱动的 Skill/Feature 协同调度

    **核心原则**：模型是主动操控者，Skill 是被动能力载体。
    禁止 Skill 反向调用模型的核心操作（step/train/forward/save_weights/load_weights）。

    所有编排由模型主动发起，Skill 仅提供软标签数据，不参与控制流。
    """

    _PROTECTED_METHODS = {"step", "train", "forward", "save_weights", "load_weights",
                          "_step", "_train", "_forward", "train_step", "train_sensory_step"}

    def __init__(
        self,
        config_path: Optional[str] = None,
        feature_assembler: Any = None,
        distiller: Any = None,
    ):
        super().__init__(name="SkillOrchestrator")
        self.config_path = config_path or self._default_config_path()
        self._config: Dict[str, Any] = {}
        self._caller_stack: List[str] = []
        if feature_assembler is not None:
            self.set_feature_assembler(feature_assembler)
        if distiller is not None:
            self.set_distiller(distiller)
        self._load_config()

    @staticmethod
    def _default_config_path() -> str:
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            p = _get_cfg("skill_orchestration", required=False)
            if p:
                return str(p)
        except Exception as e:
            logger.debug("_default_config_path 操作失败: %s", e)
        return str(
            Path(__file__).resolve().parents[4]
            / "configs"
            / "skill_orchestration.yaml"
        )

    # ── 配置加载 ─────────────────────────────────
    def _load_config(self) -> None:
        cfg_path = Path(self.config_path)
        if not cfg_path.exists():
            logger.warning(f"Skill orchestration config not found: {cfg_path}")
            self._config = {"orchestrations": {}}
            return
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"Failed to load orchestration config: {e}")
            self._config = {"orchestrations": {}}
        count = len(self._config.get("orchestrations", {}))
        logger.info(f"Loaded {count} orchestrations from {cfg_path.name}")

    def reload_config(self) -> None:
        """重新加载配置并清空缓存"""
        self._load_config()
        self.clear_cache()

    # ── 查询接口 ─────────────────────────────────
    def list_orchestrations(self) -> List[str]:
        return list(self._config.get("orchestrations", {}).keys())

    def get_orchestration_info(self, name: str) -> Optional[Dict[str, Any]]:
        return self._config.get("orchestrations", {}).get(name)

    def has_orchestration(self, name: str) -> bool:
        return name in self._config.get("orchestrations", {})

    # ── 构建编排 ─────────────────────────────────
    def _build_orchestration(self, name: str) -> Optional[OrchestrationInstance]:
        orch_cfg = self._config.get("orchestrations", {}).get(name)
        if not orch_cfg:
            logger.warning(f"Orchestration not found: {name}")
            return None

        collab = orch_cfg.get("collaboration", {})
        return OrchestrationInstance(
            name=name,
            description=orch_cfg.get("description", ""),
            mode=orch_cfg.get("mode", "n_to_n"),
            collaboration_type=collab.get("type", "pipeline_with_feedback"),
            feature_slots=list(orch_cfg.get("features", [])),
            flow=list(collab.get("flow", [])),
            scheduling=orch_cfg.get("scheduling", {}),
            raw_config=orch_cfg,
        )

    # ── 执行编排 ─────────────────────────────────
    def orchestrate(self, name: str, input_data: Any) -> Any:
        """执行一次编排

        根据 collaboration_type 调用不同的执行策略。
        若 FeatureAssembler 未注入或 Feature 构建失败，回退为透传。

        **安全检查**：禁止从 Skill 反向调用编排器。
        只有模型作为主动调用者时才能执行编排。
        """
        self._check_caller_permission()

        instance = self.build_orchestration(name)
        if instance is None:
            self._stats["failed"] += 1
            raise ValueError(f"Cannot build orchestration: {name}")

        self._stats["orchestrations_run"] += 1
        try:
            collab = CollaborationType(instance.collaboration_type)
        except ValueError:
            collab = CollaborationType.PIPELINE_WITH_FEEDBACK

        try:
            if collab == CollaborationType.PIPELINE_WITH_FEEDBACK:
                result = self._run_pipeline_with_feedback(instance, input_data)
            elif collab == CollaborationType.PARALLEL_VOTING:
                result = self._run_parallel_voting(instance, input_data)
            elif collab == CollaborationType.HIERARCHICAL:
                result = self._run_hierarchical(instance, input_data)
            else:
                result = self._run_pipeline_with_feedback(instance, input_data)
            self._stats["successful"] += 1
            return result
        except Exception as e:
            self._stats["failed"] += 1
            logger.warning(f"Orchestration '{name}' failed: {e}")
            raise

    # ── 三种协作流程实现 ─────────────────────────
    def _run_pipeline_with_feedback(
        self, instance: OrchestrationInstance, input_data: Any
    ) -> Any:
        """管道+反馈：按 feature_slots 顺序执行，置信度不足时回溯"""
        sched = instance.scheduling
        threshold = sched.get("confidence_threshold", 0.7)
        max_iter = sched.get("max_iterations", 3)

        current_input = input_data
        for iteration in range(max_iter):
            result = current_input
            confidence = 1.0
            for slot in instance.feature_slots:
                feat_name = slot.get("feature")
                if not feat_name or self._feature_assembler is None:
                    continue
                try:
                    feat = self._feature_assembler.build_feature(feat_name)
                    result = feat(result)
                    confidence = self._extract_confidence(result, slot)
                    self._maybe_apply_skill(slot, feat)
                except Exception as e:
                    logger.debug(f"Skip feature '{feat_name}': {e}")
            if confidence >= threshold:
                return result
            current_input = result
        return result

    def _run_parallel_voting(
        self, instance: OrchestrationInstance, input_data: Any
    ) -> Any:
        """并行投票：所有 feature 并行执行，对结果投票/聚合"""
        results: List[Any] = []
        for slot in instance.feature_slots:
            feat_name = slot.get("feature")
            if not feat_name or self._feature_assembler is None:
                continue
            try:
                feat = self._feature_assembler.build_feature(feat_name)
                out = feat(input_data)
                results.append(out)
                self._maybe_apply_skill(slot, feat)
            except Exception as e:
                logger.debug(f"Skip feature '{feat_name}': {e}")
        if not results:
            return input_data
        # 简单多数投票：返回出现最多的结果，否则返回最后一个
        if len(results) == 1:
            return results[0]
        return self._aggregate_votes(results)

    def _run_hierarchical(
        self, instance: OrchestrationInstance, input_data: Any
    ) -> Any:
        """层级协作：按 role 字段分层级，从底层到高层"""
        slots = sorted(
            instance.feature_slots,
            key=lambda s: self._role_priority(s.get("role", "")),
        )
        result = input_data
        for slot in slots:
            feat_name = slot.get("feature")
            if not feat_name or self._feature_assembler is None:
                continue
            try:
                feat = self._feature_assembler.build_feature(feat_name)
                result = feat(result)
                self._maybe_apply_skill(slot, feat)
            except Exception as e:
                logger.debug(f"Skip feature '{feat_name}': {e}")
        return result

    # ── 辅助方法 ─────────────────────────────────
    @staticmethod
    def _role_priority(role: str) -> int:
        """角色优先级（数字越小越底层）"""
        role_map = {
            "input_processing": 0,
            "perception": 1,
            "feature_extraction": 1,
            "core_cognition": 2,
            "memory": 3,
            "reasoning": 4,
            "verification": 5,
            "output_generation": 6,
        }
        return role_map.get(role, 99)

    @staticmethod
    def _extract_confidence(result: Any, slot: Dict[str, Any]) -> float:
        """从 Feature 输出中提取置信度"""
        if isinstance(result, dict):
            for key in ("confidence", "score", "prob"):
                val = result.get(key)
                if isinstance(val, (int, float)):
                    return float(val)
        return 0.8

    def _maybe_apply_skill(self, slot: Dict[str, Any], feature: Any) -> None:
        """如果 slot 配置了 skill_required 且 distiller 已注入，则迁移技能"""
        skill_name = slot.get("skill_required")
        if not skill_name or self._distiller is None:
            return
        try:
            target = slot.get("name", slot.get("feature", "default"))
            self._distiller.transfer_to(target_agent=target, concept=skill_name)
            self._stats["skills_applied"] += 1
        except Exception as e:
            logger.debug(f"Skill transfer '{skill_name}' skipped: {e}")

    @staticmethod
    def _aggregate_votes(results: List[Any]) -> Any:
        """简单聚合：dict 取平均，非 dict 取第一个"""
        if not results:
            return None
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

    # ── 反向操控防护 ─────────────────────────────
    def _check_caller_permission(self) -> None:
        """检查调用者权限，禁止从 Skill 反向调用编排器。

        模型是主动操控者，Skill 是被动能力载体。
        编排器只能由模型（或上层系统）主动调用，不能被 Skill 反向触发。
        """
        import inspect
        try:
            frame = inspect.currentframe()
            caller = frame.f_back.f_back if frame else None
            caller_name = ""
            caller_module = ""
            if caller is not None:
                caller_name = caller.f_code.co_name or ""
                caller_module = caller.f_globals.get("__name__", "") or ""

            if caller_name in self._PROTECTED_METHODS:
                self._stats["failed"] += 1
                raise RuntimeError(
                    f"禁止从 Skill 反向调用编排器: 调用方 '{caller_name}' "
                    f"是模型保护方法。模型是主动操控者，Skill 是被动数据载体。"
                )

            if self._is_skill_module(caller_module):
                self._stats["failed"] += 1
                raise RuntimeError(
                    f"禁止从 Skill 模块反向调用编排器: 调用方模块 '{caller_module}'。"
                    f"Skill 不能主动触发编排，只能由模型主动调用。"
                )
        finally:
            if frame is not None:
                del frame

    @staticmethod
    def _is_skill_module(module_name: str) -> bool:
        """判断是否为 Skill 相关模块（不允许反向调用编排器）"""
        if not module_name:
            return False
        skill_indicators = (
            "distiller", "skill", "DistilledSkill",
            "training.optimization",
        )
        return any(ind in module_name for ind in skill_indicators)

    def _block_protected_call(self, method_name: str) -> None:
        """阻止对模型保护方法的反向调用"""
        if method_name in self._PROTECTED_METHODS:
            self._stats["failed"] += 1
            raise RuntimeError(
                f"禁止通过编排器反向调用模型方法 '{method_name}': "
                f"模型是主动操控者，Skill/编排器不能反向控制模型"
            )


__all__ = ["SkillOrchestrator", "OrchestrationInstance"]
