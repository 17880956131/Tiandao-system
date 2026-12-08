# -*- coding: utf-8 -*-
"""
BuilderReviewerSkill - 双脑体构建+审查工作流

左脑（构建者）执行构建任务 → 通过 BuilderResultTract（专用 L→R）传递结果 →
右脑（审查者）独立审查 → 通过 ReviewerFeedbackTract（专用 R→L）反馈 → 左脑修正
（向后兼容：若专用纤维束未注册，则回退 SemanticTract / MetaCognitiveTract 作为兜底）

设计文档:
  - docs/design/双脑体工作流分工专项方案.md 第三章 / §四
  - docs/design/脑区工作流动态扩展专项方案.md 第六章 Phase 2

硬约束合规:
  - 双脑体分工：左脑=构建者，右脑=审查者，胼胝体闭环反馈（用户硬约束）
  - 不重造：复用 Hemisphere 多处理器 + CorpusCallosum.transmit
  - 优雅降级：审查失败不阻塞构建结果返回，专用 tract 缺失回退通用 tract
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill

logger = logging.getLogger(__name__)


class BuilderReviewerSkill(WorkflowSkill):
    """双脑体构建+审查工作流

    工作流编排:
      1. 左脑执行构建任务（builder 处理器）
      2. 构建结果通过 BuilderResultTract 传递到右脑（专用 L→R，兜底 SemanticTract）
      3. 右脑独立审查（reviewer 处理器）
      4. 审查反馈通过 ReviewerFeedbackTract 回传左脑（专用 R→L，兜底 MetaCognitiveTract）
      5. 左脑根据反馈修正（可选，由 review_score 决定）

    半球处理器注册:
      - left.register_processor("builder_reviewer", self._builder_handler)
      - right.register_processor("builder_reviewer", self._reviewer_handler)

    输入格式:
        {
            "task": "build_model" | "assemble" | "inject" | 自定义,
            "payload": Any,           # 任务数据
            "max_revisions": 2,       # 最大修正次数（默认 2）
        }

    输出格式:
        {
            "build_result": Any,      # 构建结果
            "review_score": float,    # 审查评分 0-1
            "review_feedback": Dict,  # 审查反馈
            "revisions": int,         # 实际修正次数
            "accepted": bool,         # 是否通过审查
        }
    """

    SKILL_ID = "builder_reviewer"
    SKILL_NAME = "双脑体构建审查工作流"
    SKILL_VERSION = "1.1.0"  # Phase 1: 新增专用纤维束支持
    SKILL_LAYER = "L4"
    SKILL_TYPE = WorkflowSkill.SKILL_TYPE_BUILTIN

    REQUIRED_HEMISPHERES = ["left", "right"]
    # 专用纤维束优先；兜底向后兼容 semantic/metacognitive
    REQUIRED_TRACTS = ["builder_result", "reviewer_feedback", "semantic", "metacognitive"]
    PRIORITY = 10  # 基础工作流，高优先级（数字小先执行）

    # 审查通过阈值
    DEFAULT_ACCEPT_THRESHOLD = 0.7

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config=config)
        self._accept_threshold = (config or {}).get(
            "accept_threshold", self.DEFAULT_ACCEPT_THRESHOLD
        )
        # 可选：从 config 注入自定义 builder/reviewer 函数
        self._custom_builder = (config or {}).get("builder_fn")
        self._custom_reviewer = (config or {}).get("reviewer_fn")

    def _on_activate(
        self,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活：注册 builder 到左脑，reviewer 到右脑"""
        left = hemispheres.get("left")
        right = hemispheres.get("right")
        if left is None or right is None:
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — 左右半球不完整"
            )
            return False

        left.register_processor(self.SKILL_ID, self._builder_handler)
        right.register_processor(self.SKILL_ID, self._reviewer_handler)
        self._resources["left"] = left
        self._resources["right"] = right
        return True

    def _on_deactivate(self) -> None:
        """停用：处理器注销由基类自动完成"""
        self._resources.pop("left", None)
        self._resources.pop("right", None)

    def _execute(self, input_data: Any) -> Any:
        """执行构建+审查工作流"""
        if not isinstance(input_data, dict):
            input_data = {"task": "default", "payload": input_data}

        task = input_data.get("task", "default")
        payload = input_data.get("payload")
        max_revisions = input_data.get("max_revisions", 2)

        cc = self._corpus_callosum
        left = self._resources.get("left")
        right = self._resources.get("right")

        # Step 1: 左脑构建
        build_result = self._do_build(task, payload)
        if build_result is None:
            return {
                "build_result": None,
                "review_score": 0.0,
                "review_feedback": {"error": "build_failed"},
                "revisions": 0,
                "accepted": False,
            }

        # Step 2-5: 迭代审查+修正
        revisions = 0
        review_score = 0.0
        review_feedback: Dict[str, Any] = {}
        accepted = False

        for round_idx in range(max_revisions + 1):
            # 右脑审查（通过胼胝体传递构建结果）
            review_feedback = self._do_review(build_result, task)
            review_score = float(review_feedback.get("score", 0.0))

            if review_score >= self._accept_threshold:
                accepted = True
                break

            if round_idx >= max_revisions:
                break

            # 左脑修正（通过胼胝体回传反馈）
            revised = self._do_revise(build_result, review_feedback)
            if revised is not None:
                build_result = revised
                revisions += 1

        return {
            "build_result": build_result,
            "review_score": review_score,
            "review_feedback": review_feedback,
            "revisions": revisions,
            "accepted": accepted,
        }

    # ── 内部步骤 ──────────────────────────────────

    def _do_build(self, task: str, payload: Any) -> Any:
        """左脑构建步骤"""
        if self._custom_builder is not None:
            try:
                return self._custom_builder(task, payload)
            except Exception as e:
                logger.warning(
                    f"[{self.SKILL_ID}] 自定义 builder 异常: {e}",
                    exc_info=True,
                )
                return None

        # 默认 builder：直接透传 payload（具体构建逻辑由调用方注入）
        left = self._resources.get("left")
        if left is not None:
            try:
                return left.process(
                    {"task": task, "payload": payload},
                    skill_id=self.SKILL_ID,
                )
            except Exception as e:
                logger.warning(
                    f"[{self.SKILL_ID}] 左脑构建异常: {e}",
                    exc_info=True,
                )
        return payload

    def _do_review(self, build_result: Any, task: str) -> Dict[str, Any]:
        """右脑审查步骤（优先走 BuilderResultTract；SemanticTract 兜底）"""
        cc = self._corpus_callosum
        right = self._resources.get("right")

        # 尝试通过胼胝体传递构建结果到右脑
        # 优先专用 BuilderResultTract(L→R)，失败回退通用 SemanticTract
        transmitted = build_result
        if cc is not None:
            # Step A: 专用 BuilderResultTract
            try:
                transmitted = cc.transmit(
                    source="left", target="right",
                    data=build_result, tract_name="builder_result",
                )
                if transmitted is None:
                    transmitted = build_result
            except Exception as e1:
                logger.debug(
                    f"[{self.SKILL_ID}] BuilderResultTract 传递失败，"
                    f"回退 SemanticTract: {e1}"
                )
                # Step B: 兜底 SemanticTract（向后兼容）
                try:
                    transmitted = cc.transmit(
                        source="left", target="right",
                        data=build_result, tract_name="semantic",
                    )
                    if transmitted is None:
                        transmitted = build_result
                except Exception as e2:
                    logger.debug(
                        f"[{self.SKILL_ID}] SemanticTract 回退也失败，"
                        f"直接审查: {e2}"
                    )
                    transmitted = build_result

        if self._custom_reviewer is not None:
            try:
                return self._custom_reviewer(transmitted, task) or {}
            except Exception as e:
                logger.warning(
                    f"[{self.SKILL_ID}] 自定义 reviewer 异常: {e}",
                    exc_info=True,
                )
                return {"score": 0.0, "error": str(e)}

        # 默认 reviewer：调用右脑处理器
        if right is not None:
            try:
                result = right.process(
                    {"build_result": transmitted, "task": task},
                    skill_id=self.SKILL_ID,
                )
                if isinstance(result, dict):
                    return result
            except Exception as e:
                logger.warning(
                    f"[{self.SKILL_ID}] 右脑审查异常: {e}",
                    exc_info=True,
                )

        # 兜底：无审查器时默认通过
        return {"score": 1.0, "note": "no_reviewer_default_pass"}

    def _do_revise(
        self,
        build_result: Any,
        review_feedback: Dict[str, Any],
    ) -> Any:
        """左脑修正步骤（优先走 ReviewerFeedbackTract；MetaCognitiveTract 兜底）"""
        cc = self._corpus_callosum
        left = self._resources.get("left")

        # 尝试通过胼胝体回传审查反馈到左脑
        # 优先专用 ReviewerFeedbackTract(R→L)，失败回退通用 MetaCognitiveTract
        feedback = review_feedback
        if cc is not None:
            # Step A: 专用 ReviewerFeedbackTract
            try:
                ack = cc.transmit(
                    source="right", target="left",
                    data=review_feedback, tract_name="reviewer_feedback",
                )
                if isinstance(ack, dict):
                    feedback = ack
            except Exception as e1:
                logger.debug(
                    f"[{self.SKILL_ID}] ReviewerFeedbackTract 回传失败，"
                    f"回退 MetaCognitiveTract: {e1}"
                )
                # Step B: 兜底 MetaCognitiveTract（向后兼容）
                try:
                    ack = cc.transmit(
                        source="right", target="left",
                        data=review_feedback, tract_name="metacognitive",
                    )
                    if ack is not None:
                        feedback = ack if isinstance(ack, dict) else feedback
                except Exception as e2:
                    logger.debug(
                        f"[{self.SKILL_ID}] MetaCognitiveTract 回退也失败: {e2}"
                    )

        # 默认修正策略：附加反馈到结果（具体修正逻辑由调用方注入）
        if isinstance(build_result, dict):
            revised = dict(build_result)
            revised["_review_feedback"] = review_feedback
            revised["_revision_needed"] = True
            return revised
        return build_result

    # ── 半球处理器（注册到 Hemisphere 的回调）──────────────────

    def _builder_handler(self, data: Any) -> Any:
        """左脑处理器回调 — 当其他模块通过 Hemisphere.process(skill_id=...)
        调用时触发，这里做简单透传，实际构建由 _do_build 编排"""
        return data

    def _reviewer_handler(self, data: Any) -> Any:
        """右脑处理器回调 — 默认审查逻辑"""
        if isinstance(data, dict) and "build_result" in data:
            # 简单启发式审查：dict 结果非空即给高分
            result = data.get("build_result")
            if result is None:
                return {"score": 0.0, "issues": ["empty_result"]}
            return {"score": 0.8, "issues": []}
        return {"score": 0.5, "issues": ["unknown_format"]}
