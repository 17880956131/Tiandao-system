# -*- coding: utf-8 -*-
"""
CognitiveGradientSkill - 认知梯度计算工作流

封装 DynamicBrainAssembler._compute_cognitive_gradient 的调用为 Skill，
使认知梯度计算成为可动态加载/卸载的工作流。

底层复用（不重造）:
  - DynamicBrainAssembler._compute_cognitive_gradient: 业务封装
  - CognitiveWeightStack.cognitive_gradient/gradient_norm/gradient_direction_cosine

设计文档:
  - docs/archive/tasks_completed/COGNITIVE_GRADIENT_FORMATION_CASE.md
  - docs/design/脑区工作流动态扩展专项方案.md 第六章 Phase 2

硬约束合规:
  - 认知梯度=相邻世代差（L25）：由底层 _compute_cognitive_gradient 保证
  - 方向余弦和范数（L27）：由底层保证
  - 按发布时间排序（L30）：由底层保证
  - 保留世代快照（L31）：由底层保证
  - 优雅降级：assembler 或 stack 不可用时返回失败状态
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill

logger = logging.getLogger(__name__)


class CognitiveGradientSkill(WorkflowSkill):
    """认知梯度计算工作流

    通过 config["assembler"] 注入 DynamicBrainAssembler 引用，
    调用其 _compute_cognitive_gradient 完成认知梯度计算。

    输入格式:
        {
            "stack": CognitiveWeightStack,       # 可选，权重堆栈
            "generation_snapshots": List[Dict],  # 可选，世代快照
        }
        若未提供 stack 和 snapshots，将尝试从 assembler 获取。

    输出格式:
        {
            "success": bool,
            "gradient_info": Dict,    # 认知梯度信息
            "direction_cosine": Optional[float],
            "direction_interpretation": str,
            "error": Optional[str],
        }
    """

    SKILL_ID = "cognitive_gradient"
    SKILL_NAME = "认知梯度计算工作流"
    SKILL_VERSION = "1.0.0"
    SKILL_LAYER = "L4"
    SKILL_TYPE = WorkflowSkill.SKILL_TYPE_BUILTIN

    # 认知梯度计算只需要左脑（认知侧）参与
    REQUIRED_HEMISPHERES = ["left"]
    REQUIRED_TRACTS = []
    PRIORITY = 30  # 在 seed_injection 之后执行（先注入再算梯度）

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config=config)
        self._assembler = (config or {}).get("assembler")

    def _on_activate(
        self,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活：检查 assembler 是否可用"""
        if self._assembler is None:
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — "
                f"config 缺少 assembler 引用"
            )
            return False

        if not hasattr(self._assembler, "_compute_cognitive_gradient"):
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — "
                f"assembler 缺少 _compute_cognitive_gradient 方法"
            )
            return False

        left = hemispheres.get("left")
        if left is not None:
            # [P445-G2] 注册真实执行处理器（原为 _identity_handler 透传死工作流：
            # Skill 激活成功但从不实际计算梯度——"激活≠执行"断点）。
            # handler 被 left.process(data, skill_id="cognitive_gradient") 显式触发时，
            # 经 self.execute → _execute 真实计算并把结果写入 assembler 状态供外部消费。
            left.register_processor(self.SKILL_ID, self._process_handler)
            self._resources["left"] = left
        return True

    def _on_deactivate(self) -> None:
        self._resources.pop("left", None)

    def _execute(self, input_data: Any) -> Any:
        """执行认知梯度计算 — 委托给 assembler._compute_cognitive_gradient"""
        if self._assembler is None:
            return {
                "success": False,
                "gradient_info": {},
                "direction_cosine": None,
                "direction_interpretation": "assembler_unavailable",
                "error": "assembler_unavailable",
            }

        # 从输入提取 stack 和 snapshots
        stack = None
        snapshots: List[Dict] = []
        if isinstance(input_data, dict):
            stack = input_data.get("stack")
            snapshots = input_data.get("generation_snapshots", []) or []

        # 若未提供，尝试从 assembler 获取
        if stack is None:
            stack = getattr(self._assembler, "_cognitive_stack", None)
        if not snapshots:
            snapshots = getattr(self._assembler, "_generation_snapshots", []) or []

        if stack is None:
            return {
                "success": False,
                "gradient_info": {},
                "direction_cosine": None,
                "direction_interpretation": "no_stack",
                "error": "cognitive_stack_unavailable",
            }

        try:
            grad_info = self._assembler._compute_cognitive_gradient(
                stack, snapshots
            )
            if not isinstance(grad_info, dict):
                grad_info = {"raw": grad_info}

            result = {
                "success": True,
                "gradient_info": grad_info,
                "direction_cosine": grad_info.get("direction_cosine"),
                "direction_interpretation": grad_info.get(
                    "direction_interpretation", "unknown"
                ),
                "error": None,
            }

            # [P445-G2] 梯度产物写入 assembler 状态 dict，供 HUD/外部读取消费。
            # 此前结果仅作为返回值向上传递，而调用链（seed_to_flow）从不运行，
            # 形成"计算了也没人要"的断点；这里以 assembler 状态为真实消费方。
            try:
                self._assembler._last_cognitive_gradient_info = result
            except Exception as state_err:  # noqa: BLE001 — 状态写入失败不阻断计算返回
                logger.warning(
                    f"[{self.SKILL_ID}] 写入 assembler._last_cognitive_gradient_info 失败: "
                    f"{state_err}"
                )

            logger.info(
                "[%s] 认知梯度已产出并写入 assembler 状态: generations=%s cosine=%s (%s)",
                self.SKILL_ID,
                grad_info.get("generations"),
                grad_info.get("direction_cosine"),
                grad_info.get("direction_interpretation", "unknown"),
            )
            return result
        except Exception as e:
            logger.error(
                f"[{self.SKILL_ID}] 认知梯度计算失败: {e}",
                exc_info=True,
            )
            return {
                "success": False,
                "gradient_info": {},
                "direction_cosine": None,
                "direction_interpretation": "error",
                "error": str(e),
            }

    def _process_handler(self, data: Any) -> Any:
        """左脑处理器回调 — 真实执行认知梯度计算（非透传）

        被 left.process(data, skill_id="cognitive_gradient") 显式触发。
        计算为副作用：经 self.execute → _execute 委托 assembler._compute_cognitive_gradient，
        结果写入 assembler._last_cognitive_gradient_info 供外部/HUD 消费。
        为不破坏左脑数据流（process 会用返回值替换 data），这里返回原始 data。
        """
        try:
            self.execute(data)
        except Exception as e:  # noqa: BLE001 — hemisphere.process 已兜底处理器异常
            logger.warning(
                f"[{self.SKILL_ID}] 处理器触发执行失败: {e}", exc_info=True
            )
        return data
