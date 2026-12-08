# -*- coding: utf-8 -*-
"""
InformationFlowSkill - 信息流推理工作流

封装 DynamicBrainAssembler.run_information_flow 的调用为 Skill，
使信息流推理（8阶段认知流水线）成为可动态加载/卸载的工作流。

底层复用（不重造）:
  - DynamicBrainAssembler.run_information_flow: 信息流推理入口
  - UnifiedPipelineEngine.run: 实际阶段调度引擎

设计文档:
  - docs/design/脑区工作流动态扩展专项方案.md 第六章 Phase 2
  - docs/design/SYSTEM_TREE_ARCHITECTURE.md 信息流相关章节

硬约束合规:
  - 不重造：委托 assembler.run_information_flow
  - 优雅降级：assembler 不可用时返回失败状态
  - 双脑协同：信息流涉及左右脑（感知输入→认知处理），需双半球
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill

logger = logging.getLogger(__name__)


class InformationFlowSkill(WorkflowSkill):
    """信息流推理工作流

    通过 config["assembler"] 注入 DynamicBrainAssembler 引用，
    调用其 run_information_flow 完成信息流推理。

    输入格式:
        {
            "text": str,              # 可选，文本输入
            "vision": Any,            # 可选，视觉输入
            "audio": Any,             # 可选，听觉输入
            "context": Dict,          # 可选，上下文
            ...                       # 其他模态输入
        }
        若直接传入 dict，将作为 input_data 透传给 run_information_flow。

    输出格式:
        {
            "success": bool,
            "result": Dict,      # run_information_flow 的完整返回
            "text_output": str,  # 文本输出（便捷访问）
            "error": Optional[str],
        }
    """

    SKILL_ID = "information_flow"
    SKILL_NAME = "信息流推理工作流"
    SKILL_VERSION = "1.0.0"
    SKILL_LAYER = "L4"
    SKILL_TYPE = WorkflowSkill.SKILL_TYPE_BUILTIN

    # 信息流涉及感知→认知的全脑协作
    REQUIRED_HEMISPHERES = ["left", "right"]
    REQUIRED_TRACTS = ["visual", "auditory", "semantic"]
    PRIORITY = 40  # 在认知梯度之后执行

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config=config)
        self._assembler = (config or {}).get("assembler")

    def _on_activate(
        self,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活：检查 assembler 是否可用，注册处理器"""
        if self._assembler is None:
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — "
                f"config 缺少 assembler 引用"
            )
            return False

        if not hasattr(self._assembler, "run_information_flow"):
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — "
                f"assembler 缺少 run_information_flow 方法"
            )
            return False

        # 注册处理器到左右脑（透传，实际逻辑在 _execute 中）
        left = hemispheres.get("left")
        right = hemispheres.get("right")
        if left is not None:
            left.register_processor(self.SKILL_ID, self._identity_handler)
            self._resources["left"] = left
        if right is not None:
            right.register_processor(self.SKILL_ID, self._identity_handler)
            self._resources["right"] = right
        return True

    def _on_deactivate(self) -> None:
        self._resources.pop("left", None)
        self._resources.pop("right", None)

    def _execute(self, input_data: Any) -> Any:
        """执行信息流推理 — 委托给 assembler.run_information_flow"""
        if self._assembler is None:
            return {
                "success": False,
                "result": {},
                "text_output": "",
                "error": "assembler_unavailable",
            }

        # 规范化输入
        if input_data is None:
            input_data = {}
        elif not isinstance(input_data, dict):
            input_data = {"text": str(input_data)}

        try:
            result = self._assembler.run_information_flow(input_data)
            if not isinstance(result, dict):
                result = {"raw": result}

            return {
                "success": True,
                "result": result,
                "text_output": result.get("text_output", ""),
                "error": None,
            }
        except Exception as e:
            logger.error(
                f"[{self.SKILL_ID}] 信息流推理失败: {e}",
                exc_info=True,
            )
            return {
                "success": False,
                "result": {},
                "text_output": "",
                "error": str(e),
            }

    def _identity_handler(self, data: Any) -> Any:
        """半球处理器回调 — 透传，实际推理逻辑在 _execute 中"""
        return data
