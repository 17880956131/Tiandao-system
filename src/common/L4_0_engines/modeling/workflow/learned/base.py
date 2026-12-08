# -*- coding: utf-8 -*-
"""
LearnedWorkflowSkill - 学习型 Skill 基类

包装 DistilledSkill（纯数据载体）为可执行的 WorkflowSkill。
训练产出的是软标签/参数数据，本类负责将其转化为处理器逻辑。

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第七章 Phase 3

硬约束合规:
  - DistilledSkill._validate_no_executable 禁止承载可执行代码
  - 本类作为"数据→执行"的适配层，不违反上述约束
  - 软标签作为处理器参数，处理器逻辑由本类提供（不可被训练产出覆盖）
"""

from __future__ import annotations

import logging
import numpy as np
from typing import Any, Dict, Optional

from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill

logger = logging.getLogger(__name__)


class LearnedWorkflowSkill(WorkflowSkill):
    """学习型 Skill — 包装 DistilledSkill 软标签为可执行工作流

    与内置 Skill 的区别:
      - 内置 Skill: 处理器逻辑硬编码在子类中（如 BuilderReviewerSkill）
      - 学习型 Skill: 处理器逻辑固定（软标签匹配），参数由训练产出

    生命周期:
      1. SkillFactory 检测训练达阈值
      2. 调用 KnowledgeDistiller 产出 DistilledSkill（软标签数据）
      3. 实例化 LearnedWorkflowSkill，包装 DistilledSkill
      4. 注册到 WorkflowRegistry
      5. 激活后，处理器用软标签对输入做相似度匹配，返回匹配结果

    输入格式:
        {
            "feature_vector": np.ndarray,  # 输入特征向量
            "context": Dict,               # 可选上下文
        }

    输出格式:
        {
            "matched_concept": str,        # 匹配的概念
            "confidence": float,           # 匹配置信度
            "soft_label": np.ndarray,      # 软标签
            "action": str,                 # 建议动作
        }
    """

    SKILL_ID = "learned_base"  # 子类实例化时由工厂覆盖
    SKILL_NAME = "学习型工作流基类"
    SKILL_VERSION = "1.0.0"
    SKILL_LAYER = "L4"
    SKILL_TYPE = WorkflowSkill.SKILL_TYPE_LEARNED

    # 学习型 Skill 默认只需左脑（认知侧）
    REQUIRED_HEMISPHERES = ["left"]
    REQUIRED_TRACTS = []
    PRIORITY = 50  # 学习型 Skill 优先级低于内置 Skill

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config=config)
        # 通过 config 注入 DistilledSkill 数据
        self._distilled_skill = (config or {}).get("distilled_skill")
        # 软标签（从 DistilledSkill 提取）
        self._soft_labels: Optional[np.ndarray] = None
        self._concept: str = ""
        self._confidence: float = 0.0

        if self._distilled_skill is not None:
            self._init_from_distilled(self._distilled_skill)

    def _init_from_distilled(self, distilled_skill: Any) -> None:
        """从 DistilledSkill 初始化软标签和元信息"""
        # DistilledSkill 字段: skill_id, source_agent, target_agent, concept,
        #                       soft_labels, confidence, temperature, ...
        self._soft_labels = getattr(distilled_skill, "soft_labels", None)
        self._concept = getattr(distilled_skill, "concept", "")
        self._confidence = float(getattr(distilled_skill, "confidence", 0.0))

        # 覆盖类属性（让每个学习型 Skill 有唯一标识）
        skill_id = getattr(distilled_skill, "skill_id", "")
        if skill_id:
            self.SKILL_ID = skill_id
        if self._concept:
            self.SKILL_NAME = f"学习型工作流: {self._concept}"

    def _on_activate(
        self,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活：检查软标签是否可用，注册处理器"""
        if self._soft_labels is None:
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — 软标签未加载"
            )
            return False

        left = hemispheres.get("left")
        if left is not None:
            left.register_processor(self.SKILL_ID, self._matching_handler)
            self._resources["left"] = left
        return True

    def _on_deactivate(self) -> None:
        self._resources.pop("left", None)

    def _execute(self, input_data: Any) -> Any:
        """执行软标签匹配"""
        if self._soft_labels is None:
            return {
                "matched_concept": self._concept,
                "confidence": 0.0,
                "soft_label": None,
                "action": "no_soft_labels",
            }

        # 提取输入特征向量
        feature_vector = None
        if isinstance(input_data, dict):
            feature_vector = input_data.get("feature_vector")
        elif isinstance(input_data, np.ndarray):
            feature_vector = input_data

        if feature_vector is None:
            return {
                "matched_concept": self._concept,
                "confidence": self._confidence,
                "soft_label": self._soft_labels.tolist()
                    if hasattr(self._soft_labels, "tolist") else self._soft_labels,
                "action": "passthrough",
            }

        # 软标签相似度匹配
        try:
            confidence = self._compute_similarity(feature_vector)
            action = self._select_action(confidence)
            return {
                "matched_concept": self._concept,
                "confidence": float(confidence),
                "soft_label": self._soft_labels.tolist()
                    if hasattr(self._soft_labels, "tolist") else self._soft_labels,
                "action": action,
            }
        except Exception as e:
            logger.warning(
                f"[{self.SKILL_ID}] 软标签匹配失败: {e}",
                exc_info=True,
            )
            return {
                "matched_concept": self._concept,
                "confidence": 0.0,
                "soft_label": None,
                "action": "match_error",
            }

    def _compute_similarity(self, feature_vector: Any) -> float:
        """计算输入特征与软标签的相似度

        默认用余弦相似度；子类可重写为其他度量。
        """
        if not isinstance(feature_vector, np.ndarray):
            feature_vector = np.asarray(feature_vector, dtype=np.float32)
        labels = np.asarray(self._soft_labels, dtype=np.float32)

        # 维度对齐：如果维度不匹配，取较短的长度的点积
        min_len = min(len(feature_vector.flatten()), len(labels.flatten()))
        fv = feature_vector.flatten()[:min_len]
        lb = labels.flatten()[:min_len]

        norm_fv = np.linalg.norm(fv) + 1e-8
        norm_lb = np.linalg.norm(lb) + 1e-8
        cosine = float(np.dot(fv, lb) / (norm_fv * norm_lb))

        # 与训练时的置信度加权
        return cosine * self._confidence

    def _select_action(self, confidence: float) -> str:
        """根据匹配置信度选择动作"""
        if confidence > 0.7:
            return "execute"
        elif confidence > 0.4:
            return "propose"
        else:
            return "skip"

    def _matching_handler(self, data: Any) -> Any:
        """左脑处理器回调 — 软标签匹配"""
        return self.execute(data)

    def get_status(self) -> Dict[str, Any]:
        """扩展状态报告（含学习型 Skill 特有信息）"""
        status = super().get_status()
        status["concept"] = self._concept
        status["training_confidence"] = self._confidence
        status["has_soft_labels"] = self._soft_labels is not None
        return status
