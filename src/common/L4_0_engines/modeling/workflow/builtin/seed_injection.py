# -*- coding: utf-8 -*-
"""
SeedInjectionSkill - 种子权重注入工作流

封装 DynamicBrainAssembler._load_seed_layers 的调用为 Skill，使种子注入
成为可动态加载/卸载的工作流，而非硬编码在启动流程中。

底层复用（不重造）:
  - DynamicBrainAssembler._load_seed_layers: 三版本种子世代化叠加注入
  - common.L2_0_tools.seeds.pretrained_inject: gguf_to_state_dict + 语言模型树融合
  - common.L2_0_tools.modeling.weights.cognitive_stack: CognitiveWeightStack

设计文档:
  - docs/design/预训练种子三版本迭代叠加专项方案.md
  - docs/design/脑区工作流动态扩展专项方案.md 第六章 Phase 2

硬约束合规:
  - 不重造：委托 assembler._load_seed_layers，不重新实现注入逻辑
  - 世代快照非静态平均（L24/L31/L34）：由底层 _load_seed_layers 保证
  - 权重≤500MB（L4）：由底层配置保证
  - 优雅降级：assembler 不可用时返回失败状态，不抛异常
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill

logger = logging.getLogger(__name__)


class SeedInjectionSkill(WorkflowSkill):
    """种子权重注入工作流

    通过 config["assembler"] 注入 DynamicBrainAssembler 引用，
    调用其 _load_seed_layers 完成三版本种子世代化叠加注入。

    输入格式:
        {
            "force_reload": bool,  # 可选，是否强制重新加载（默认 False）
        }

    输出格式:
        {
            "loaded_count": int,        # 已加载参数数
            "success": bool,
            "error": Optional[str],
        }
    """

    SKILL_ID = "seed_injection"
    SKILL_NAME = "种子权重注入工作流"
    SKILL_VERSION = "1.0.0"
    SKILL_LAYER = "L4"
    SKILL_TYPE = WorkflowSkill.SKILL_TYPE_BUILTIN

    # 种子注入只需要左脑（认知侧）参与
    REQUIRED_HEMISPHERES = ["left"]
    REQUIRED_TRACTS = []  # 种子注入不涉及跨脑区传递
    PRIORITY = 20  # 在 builder_reviewer 之后执行

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config=config)
        # 通过 config 注入 assembler 引用（避免循环依赖）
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

        # 检查 assembler 是否有 _load_seed_layers 方法
        if not hasattr(self._assembler, "_load_seed_layers"):
            logger.warning(
                f"[{self.SKILL_ID}] 激活失败 — "
                f"assembler 缺少 _load_seed_layers 方法"
            )
            return False

        # 注册处理器到左脑（透传处理器，实际逻辑在 _execute 中）
        left = hemispheres.get("left")
        if left is not None:
            left.register_processor(self.SKILL_ID, self._identity_handler)
            self._resources["left"] = left
        return True

    def _on_deactivate(self) -> None:
        """停用：释放资源"""
        self._resources.pop("left", None)

    def _execute(self, input_data: Any) -> Any:
        """执行种子注入 — 委托给 assembler._load_seed_layers"""
        if self._assembler is None:
            return {
                "loaded_count": 0,
                "success": False,
                "error": "assembler_unavailable",
            }

        try:
            loaded = self._assembler._load_seed_layers()
            return {
                "loaded_count": int(loaded) if loaded else 0,
                "success": True,
                "error": None,
            }
        except Exception as e:
            logger.error(
                f"[{self.SKILL_ID}] 种子注入失败: {e}",
                exc_info=True,
            )
            return {
                "loaded_count": 0,
                "success": False,
                "error": str(e),
            }

    def _identity_handler(self, data: Any) -> Any:
        """左脑处理器回调 — 透传，实际注入逻辑在 _execute 中"""
        return data
