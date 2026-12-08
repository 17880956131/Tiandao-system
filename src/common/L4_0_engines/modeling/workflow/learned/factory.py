# -*- coding: utf-8 -*-
"""
SkillFactory - 学习型 Skill 产出工厂

桥接现有组件（不重造）：
  - KnowledgeDistiller: 技能蒸馏（产出 DistilledSkill 软标签数据）
  - ConceptMaturationTracker: 概念成熟度阈值检测（可选）
  - WorkflowRegistry: Skill 注册表（产出后注册）
  - TrainingPipelineController.on_epoch_end: 训练钩子（触发阈值检测）

工作流：
  训练 epoch 结束
    → SkillFactory.on_epoch_end(epoch, train_loss, val_loss, val_acc)
    → 检测能力阈值（val_acc > threshold 或 概念成熟度 > threshold）
    → 调用 KnowledgeDistiller 蒸馏出 DistilledSkill
    → 实例化 LearnedWorkflowSkill 包装 DistilledSkill
    → 注册到 WorkflowRegistry
    → 持久化到磁盘

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第七章 Phase 3

硬约束合规:
  - 不重造：复用 KnowledgeDistiller/ConceptMaturationTracker/WorkflowRegistry
  - DistilledSkill 是纯数据载体，LearnedWorkflowSkill 包装它为可执行
  - 训练产出的是数据型 Skill（软标签），不是可执行代码
  - 优雅降级：任一组件不可用时记日志+跳过，不阻塞训练
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from common.L3_0_base import BaseModule
from common.L4_0_engines.modeling.workflow.learned.base import LearnedWorkflowSkill
from common.L4_0_engines.modeling.workflow.registry import WorkflowRegistry
from common.L4_0_engines.modeling.workflow.learned.persistence import (
    LearnedSkillStore,
)

logger = logging.getLogger(__name__)


class SkillFactory(BaseModule):
    """学习型 Skill 产出工厂

    监听训练指标，达阈值时自动蒸馏并注册学习型 Skill。

    用法:
        factory = SkillFactory(
            registry=workflow_registry,
            distiller=knowledge_distiller,
            maturation_tracker=concept_maturation_tracker,  # 可选
        )

        # 注册到训练钩子
        training_pipeline_controller.on_epoch_end_callbacks.append(
            factory.on_epoch_end
        )

        # 或手动触发
        factory.try_produce("concept_name", feature_vector, val_acc=0.85)
    """

    # ── 默认阈值 ──────────────────────────────────
    DEFAULT_VAL_ACC_THRESHOLD = 0.75       # val_acc > 0.75 触发 Skill 产出
    DEFAULT_MATURATION_THRESHOLD = 0.8     # 概念成熟度 > 0.8 触发
    DEFAULT_MIN_EPOCHS = 3                 # 至少训练 3 个 epoch 才考虑产出
    DEFAULT_COOLDOWN_EPOCHS = 5            # 同一概念产出后冷却 5 个 epoch

    def __init__(
        self,
        registry: WorkflowRegistry,
        distiller: Any = None,
        maturation_tracker: Any = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name="SkillFactory", config=config or {})

        self._registry = registry
        self._distiller = distiller
        self._maturation_tracker = maturation_tracker

        cfg = config or {}
        self._val_acc_threshold = cfg.get(
            "val_acc_threshold", self.DEFAULT_VAL_ACC_THRESHOLD
        )
        self._maturation_threshold = cfg.get(
            "maturation_threshold", self.DEFAULT_MATURATION_THRESHOLD
        )
        self._min_epochs = cfg.get("min_epochs", self.DEFAULT_MIN_EPOCHS)
        self._cooldown_epochs = cfg.get(
            "cooldown_epochs", self.DEFAULT_COOLDOWN_EPOCHS
        )

        # 持久化存储
        self._store = LearnedSkillStore(
            cfg.get("store_dir", "data/learned_skills")
        )

        # 产出历史（concept → 最近产出的 epoch）
        self._production_history: Dict[str, int] = {}
        # 已产出但未注册的 Skill（等待 registry 可用时注册）
        self._pending_skills: List[Dict[str, Any]] = []

        # 启动时尝试加载历史学习型 Skill
        self._load_historical_skills()

    # ── 训练钩子入口 ──────────────────────────────────

    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float = 0.0,
        val_loss: float = 0.0,
        val_acc: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """训练 epoch 结束回调 — 检测阈值并产出 Skill

        符合 TrainingPipelineController.on_epoch_end 的调用约定。
        优雅降级：任何异常都不阻塞训练循环。
        """
        try:
            # 1. 基础检查：epoch 不足时跳过
            if epoch < self._min_epochs:
                return

            # 2. val_acc 阈值检测
            if val_acc >= self._val_acc_threshold:
                self._try_produce_from_val_acc(epoch, val_acc, val_loss)

            # 3. 概念成熟度检测（如果有 tracker）
            if self._maturation_tracker is not None:
                self._try_produce_from_maturation(epoch)

        except Exception as e:
            logger.warning(
                f"[SkillFactory] on_epoch_end 异常（不阻塞训练）: {e}",
                exc_info=True,
            )

    # ── 阈值检测+产出 ──────────────────────────────────

    def _try_produce_from_val_acc(
        self,
        epoch: int,
        val_acc: float,
        val_loss: float,
    ) -> None:
        """基于 val_acc 阈值产出 Skill

        当 val_acc 超过阈值时，尝试从蒸馏器获取已蒸馏的技能，
        包装为 LearnedWorkflowSkill 注册到 Registry。
        """
        if self._distiller is None:
            logger.debug(
                f"[SkillFactory] val_acc={val_acc:.3f} 达阈值，"
                f"但 distiller 不可用，跳过"
            )
            return

        # 从蒸馏器获取所有技能
        try:
            # KnowledgeDistiller.get_top_skills(target_agent, limit)
            get_top = getattr(self._distiller, "get_top_skills", None)
            if not callable(get_top):
                logger.debug(
                    f"[SkillFactory] distiller 无 get_top_skills 方法，跳过"
                )
                return

            # target_agent 用 "brain" 或从 config 取
            target_agent = (self._config or {}).get("target_agent", "brain")
            top_skills = get_top(target_agent, limit=5) or []
        except Exception as e:
            logger.debug(f"[SkillFactory] 获取蒸馏技能失败: {e}")
            return

        for distilled in top_skills:
            concept = getattr(distilled, "concept", "")
            if not concept:
                continue

            # 冷却期检查
            last_epoch = self._production_history.get(concept, -999)
            if (epoch - last_epoch) < self._cooldown_epochs:
                continue

            # 产出并注册
            self._produce_skill(distilled, concept, epoch, source="val_acc")

    def _try_produce_from_maturation(self, epoch: int) -> None:
        """基于概念成熟度产出 Skill"""
        try:
            # ConceptMaturationTracker.get_mature_concepts()
            get_mature = getattr(self._maturation_tracker, "get_mature_concepts", None)
            if not callable(get_mature):
                return

            mature_concepts = get_mature() or []
        except Exception as e:
            logger.debug(f"[SkillFactory] 获取成熟概念失败: {e}")
            return

        for concept_state in mature_concepts:
            concept_name = getattr(concept_state, "concept_name", "")
            if not concept_name:
                continue

            # 冷却期检查
            last_epoch = self._production_history.get(concept_name, -999)
            if (epoch - last_epoch) < self._cooldown_epochs:
                continue

            # 需要蒸馏器产出软标签
            if self._distiller is None:
                continue

            # 尝试从蒸馏器迁移技能
            try:
                target_agent = (self._config or {}).get("target_agent", "brain")
                transfer_to = getattr(self._distiller, "transfer_to", None)
                if not callable(transfer_to):
                    continue
                distilled = transfer_to(
                    target_agent=target_agent, concept=concept_name
                )
                if distilled is None:
                    continue
                self._produce_skill(
                    distilled, concept_name, epoch, source="maturation"
                )
            except Exception as e:
                logger.debug(
                    f"[SkillFactory] 概念 {concept_name} 产出 Skill 失败: {e}"
                )

    def _produce_skill(
        self,
        distilled_skill: Any,
        concept: str,
        epoch: int,
        source: str,
    ) -> Optional[str]:
        """产出并注册一个学习型 Skill

        Args:
            distilled_skill: DistilledSkill 数据对象
            concept: 概念名
            epoch: 当前训练 epoch
            source: 产出来源（val_acc / maturation / manual）

        Returns:
            skill_id；失败返回 None
        """
        # 生成唯一 skill_id
        skill_id = getattr(distilled_skill, "skill_id", "") or f"learned_{concept}_{epoch}"

        # 检查是否已注册
        if self._registry.is_active(skill_id):
            logger.debug(
                f"[SkillFactory] Skill {skill_id} 已激活，跳过重复产出"
            )
            return skill_id

        # 持久化 DistilledSkill 数据
        try:
            self._store.save(distilled_skill)
        except Exception as e:
            logger.warning(
                f"[SkillFactory] 持久化 Skill {skill_id} 失败: {e}"
            )

        # 注册到 Registry（用 default_config 注入 distilled_skill）
        try:
            # 动态子类化，让每个学习型 Skill 有独立的类属性
            learned_class = type(
                f"LearnedSkill_{concept}",
                (LearnedWorkflowSkill,),
                {
                    "SKILL_ID": skill_id,
                    "SKILL_NAME": f"学习型工作流: {concept}",
                    "SKILL_TYPE": LearnedWorkflowSkill.SKILL_TYPE_LEARNED,
                },
            )

            self._registry.register(
                learned_class,
                default_config={"distilled_skill": distilled_skill},
            )
            logger.info(
                f"[SkillFactory] 产出学习型 Skill: {skill_id} "
                f"(concept={concept}, source={source}, epoch={epoch})"
            )
        except Exception as e:
            logger.warning(
                f"[SkillFactory] 注册学习型 Skill {skill_id} 失败: {e}",
                exc_info=True,
            )
            return None

        # 更新产出历史
        self._production_history[concept] = epoch
        return skill_id

    # ── 手动产出 ──────────────────────────────────

    def try_produce(
        self,
        concept: str,
        feature_vector: Any = None,
        val_acc: float = 0.0,
        target_agent: str = "brain",
    ) -> Optional[str]:
        """手动触发 Skill 产出

        Args:
            concept: 概念名
            feature_vector: 可选，特征向量（用于自蒸馏）
            val_acc: 可选，验证准确率
            target_agent: 目标 Agent

        Returns:
            skill_id；失败返回 None
        """
        if self._distiller is None:
            logger.warning("[SkillFactory] distiller 不可用，无法手动产出")
            return None

        try:
            # 尝试从蒸馏器迁移
            transfer_to = getattr(self._distiller, "transfer_to", None)
            if callable(transfer_to):
                distilled = transfer_to(
                    target_agent=target_agent, concept=concept
                )
                if distilled is not None:
                    return self._produce_skill(
                        distilled, concept, epoch=0, source="manual"
                    )

            # 如果有 feature_vector，尝试自蒸馏
            if feature_vector is not None:
                self_distill = getattr(self._distiller, "self_distill", None)
                if callable(self_distill):
                    import numpy as np
                    parent_output = np.asarray(feature_vector, dtype=np.float32)
                    child_output = parent_output * 0.9  # 简单衰减模拟
                    distilled = self_distill(
                        agent_name=target_agent,
                        concept=concept,
                        parent_output=parent_output,
                        child_output=child_output,
                    )
                    if distilled is not None:
                        return self._produce_skill(
                            distilled, concept, epoch=0, source="manual"
                        )
        except Exception as e:
            logger.warning(
                f"[SkillFactory] 手动产出 {concept} 失败: {e}",
                exc_info=True,
            )
        return None

    # ── 历史加载 ──────────────────────────────────

    def _load_historical_skills(self) -> None:
        """启动时加载历史学习型 Skill"""
        try:
            historical = self._store.load_all()
            if not historical:
                return

            loaded_count = 0
            for distilled in historical:
                concept = getattr(distilled, "concept", "")
                skill_id = getattr(distilled, "skill_id", "")
                if not concept or not skill_id:
                    continue

                try:
                    learned_class = type(
                        f"LearnedSkill_{concept}",
                        (LearnedWorkflowSkill,),
                        {
                            "SKILL_ID": skill_id,
                            "SKILL_NAME": f"学习型工作流: {concept}",
                            "SKILL_TYPE": LearnedWorkflowSkill.SKILL_TYPE_LEARNED,
                        },
                    )
                    self._registry.register(
                        learned_class,
                        default_config={"distilled_skill": distilled},
                    )
                    loaded_count += 1
                except Exception as e:
                    logger.debug(
                        f"[SkillFactory] 加载历史 Skill {skill_id} 失败: {e}"
                    )

            if loaded_count > 0:
                logger.info(
                    f"[SkillFactory] 加载 {loaded_count} 个历史学习型 Skill"
                )
        except Exception as e:
            logger.warning(
                f"[SkillFactory] 加载历史 Skill 异常: {e}",
                exc_info=True,
            )

    # ── 状态查询 ──────────────────────────────────

    def get_production_report(self) -> Dict[str, Any]:
        """获取产出报告"""
        return {
            "distiller_available": self._distiller is not None,
            "maturation_tracker_available": self._maturation_tracker is not None,
            "val_acc_threshold": self._val_acc_threshold,
            "maturation_threshold": self._maturation_threshold,
            "min_epochs": self._min_epochs,
            "cooldown_epochs": self._cooldown_epochs,
            "production_history": dict(self._production_history),
            "total_produced": len(self._production_history),
            "store_dir": self._store.store_dir,
        }
