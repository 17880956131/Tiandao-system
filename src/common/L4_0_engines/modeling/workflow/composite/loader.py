# -*- coding: utf-8 -*-
"""
CompositeSkillLoader - 组合 Skill YAML 配置加载器

从 YAML 配置文件加载组合 Skill 定义，动态生成 CompositeSkill 子类
并注册到 WorkflowRegistry。

配置格式（configs/services/pipelines/composite_skills.yaml）:
    version: "1.0.0"
    composites:
      seed_to_flow:
        name: "种子到信息流编排"
        collaboration_type: "pipeline_with_feedback"
        confidence_threshold: 0.7
        max_iterations: 3
        skill_slots:
          - skill_id: "seed_injection"
            role: "input_processing"
            priority: 10
          - skill_id: "cognitive_gradient"
            role: "core_cognition"
            priority: 20
          - skill_id: "information_flow"
            role: "output_generation"
            priority: 30

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第八章 Phase 4

硬约束合规:
  - 配置驱动（与 skill_orchestration.yaml 风格一致）
  - 动态子类化（每个组合 Skill 有独立类属性）
  - 优雅降级：YAML 解析失败记日志，不阻塞启动
"""


from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import yaml

from common.L4_0_engines.modeling.workflow.composite.base import (
    CompositeSkill,
    OrchestrationPlan,
    SkillSlot,
)
from common.L4_0_engines.modeling.workflow.registry import WorkflowRegistry

from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger(__name__)


class CompositeSkillLoader:
    """组合 Skill YAML 配置加载器

    用法:
        loader = CompositeSkillLoader("configs/services/pipelines/composite_skills.yaml")
        loader.register_all(registry, auto_activate=True)
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or self._default_config_path()
        self._config: Dict[str, Any] = {}

    @staticmethod
    def _default_config_path() -> str:
        """默认配置文件路径（P327：优先走配置路由，降级旧根目录路径）"""
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("composite_skills", required=False)
            if _routed:
                return _routed
        except Exception as e:  # noqa: BLE001 — 路由不可用时保留旧路径降级（L8）
            logger.debug("_default_config_path 执行失败: %s", e)
        # 项目根目录 / configs / composite_skills.yaml
        root = Path(__file__).resolve().parents[7]  # workflow/composite → src → 项目根
        return str(root / "configs" / "composite_skills.yaml")

    def load(self) -> Dict[str, Any]:
        """加载 YAML 配置"""
        cfg_path = Path(self.config_path)
        if not cfg_path.exists():
            logger.debug(
                f"[CompositeSkillLoader] 配置文件不存在: {cfg_path}，"
                f"跳过组合 Skill 加载"
            )
            self._config = {"composites": {}}
            return self._config

        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001
            handle_init_error("composite_skills_yaml", e, logger=logger)
            logger.warning(
                f"[CompositeSkillLoader] 加载配置失败: {e}",
                exc_info=True,
            )
            self._config = {"composites": {}}

        count = len(self._config.get("composites", {}))
        logger.info(
            f"[CompositeSkillLoader] 从 {cfg_path.name} 加载 {count} 个组合 Skill"
        )
        return self._config

    def list_composites(self) -> List[str]:
        """列出所有组合 Skill ID"""
        return list(self._config.get("composites", {}).keys())

    def get_composite_config(self, composite_id: str) -> Optional[Dict[str, Any]]:
        """获取单个组合 Skill 的配置"""
        return self._config.get("composites", {}).get(composite_id)

    def build_plan(self, composite_id: str) -> Optional[OrchestrationPlan]:
        """根据配置构建编排计划"""
        cfg = self.get_composite_config(composite_id)
        if cfg is None:
            return None

        slots = []
        for slot_dict in cfg.get("skill_slots", []):
            slots.append(SkillSlot(
                skill_id=slot_dict.get("skill_id", ""),
                role=slot_dict.get("role", "default"),
                priority=int(slot_dict.get("priority", 50)),
                pass_input=slot_dict.get("pass_input", True),
                fallback_passthrough=slot_dict.get("fallback_passthrough", True),
            ))

        return OrchestrationPlan(
            collaboration_type=cfg.get("collaboration_type", "pipeline_with_feedback"),
            skill_slots=slots,
            confidence_threshold=float(cfg.get("confidence_threshold", 0.7)),
            max_iterations=int(cfg.get("max_iterations", 3)),
            role_priorities=cfg.get("role_priorities", {}),
        )

    def build_class(self, composite_id: str) -> Optional[Type[CompositeSkill]]:
        """根据配置动态生成 CompositeSkill 子类

        Args:
            composite_id: 组合 Skill ID

        Returns:
            CompositeSkill 子类；失败返回 None
        """
        cfg = self.get_composite_config(composite_id)
        if cfg is None:
            logger.warning(
                f"[CompositeSkillLoader] 组合 Skill {composite_id} 未在配置中定义"
            )
            return None

        name = cfg.get("name", composite_id)
        version = cfg.get("version", "1.0.0")
        plan = self.build_plan(composite_id)
        if plan is None:
            return None

        # 动态子类化
        cls = type(
            f"CompositeSkill_{composite_id}",
            (CompositeSkill,),
            {
                "SKILL_ID": composite_id,
                "SKILL_NAME": name,
                "SKILL_VERSION": version,
                "SKILL_TYPE": CompositeSkill.SKILL_TYPE_COMPOSITE,
            },
        )

        # 将 plan 存储为类属性（实例化时会被 __init__ 读取）
        # 但 CompositeSkill.__init__ 接收 plan 参数，所以用闭包注入
        original_init = cls.__init__

        def __init_with_plan(self, config=None, _plan=plan, _orig=original_init):
            _orig(self, plan=_plan, config=config)

        cls.__init__ = __init_with_plan
        return cls

    def register_all(
        self,
        registry: WorkflowRegistry,
        auto_activate: bool = False,
        corpus_callosum: Any = None,
        hemispheres: Optional[Dict[str, Any]] = None,
    ) -> int:
        """注册所有组合 Skill 到 Registry

        Args:
            registry: WorkflowRegistry 实例
            auto_activate: 是否自动激活
            corpus_callosum: 自动激活时传入
            hemispheres: 自动激活时传入

        Returns:
            成功注册的数量
        """
        if not self._config:
            self.load()

        composites = self._config.get("composites", {})
        if not composites:
            return 0

        registered = 0
        for composite_id in composites:
            try:
                cls = self.build_class(composite_id)
                if cls is None:
                    continue

                sid = registry.register(
                    cls,
                    default_config={"registry": registry},
                )
                if sid:
                    registered += 1

                    if auto_activate and corpus_callosum and hemispheres:
                        registry.activate(sid, corpus_callosum, hemispheres)

            except Exception as e:  # noqa: BLE001
                handle_init_error("composite_skill_register", e, logger=logger)
                logger.warning(
                    f"[CompositeSkillLoader] 注册组合 Skill {composite_id} 失败: {e}",
                    exc_info=True,
                )

        logger.info(
            f"[CompositeSkillLoader] 注册 {registered}/{len(composites)} 个组合 Skill"
        )
        return registered


# ── 便捷函数 ──────────────────────────────────

def load_composite_from_yaml(
    config_path: str,
    registry: WorkflowRegistry,
    auto_activate: bool = False,
    corpus_callosum: Any = None,
    hemispheres: Optional[Dict[str, Any]] = None,
) -> int:
    """从 YAML 文件加载并注册所有组合 Skill

    Args:
        config_path: YAML 配置文件路径
        registry: WorkflowRegistry 实例
        auto_activate: 是否自动激活
        corpus_callosum: 自动激活时传入
        hemispheres: 自动激活时传入

    Returns:
        成功注册的数量
    """
    loader = CompositeSkillLoader(config_path)
    loader.load()
    return loader.register_all(
        registry,
        auto_activate=auto_activate,
        corpus_callosum=corpus_callosum,
        hemispheres=hemispheres,
    )
