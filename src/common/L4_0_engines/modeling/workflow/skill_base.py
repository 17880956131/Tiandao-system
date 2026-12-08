# -*- coding: utf-8 -*-
"""
WorkflowSkill - 工作流技能基类

所有脑区工作流的统一接口。每个工作流封装为一个 Skill，通过
WorkflowRegistry 动态注册/激活/停用/卸载，实现"工作流即插拔"。

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第三章

硬约束合规:
  - 所有接线规则包含 priority 字段（project_memory L18）
  - 不创建 *_bridge.py/*_adapter.py（直接扩展 Hemisphere/Tract）
  - 激活失败记日志+失败原因，不静默 try/except（用户硬约束）
  - 动态激活+优雅降级（project_memory L13）
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)


class WorkflowSkill(BaseModule):
    """工作流技能基类 — 所有脑区工作流的统一接口

    子类应:
      1. 设置类属性 SKILL_ID / SKILL_NAME / SKILL_VERSION / SKILL_LAYER
      2. 设置 REQUIRED_HEMISPHERES / REQUIRED_TRACTS / PRIORITY
      3. 重写 _on_activate / _on_deactivate / _execute 三个方法

    生命周期:
      register (factory) → activate (实例化+注册到脑区) → execute → deactivate (释放)

    用法:
        class MySkill(WorkflowSkill):
            SKILL_ID = "my_skill"
            SKILL_NAME = "我的工作流"
            REQUIRED_HEMISPHERES = ["left"]
            PRIORITY = 100

            def _on_activate(self, cc, hemispheres):
                hemispheres["left"].register_processor(self.SKILL_ID, self._handler)
                return True

            def _execute(self, input_data):
                return {"result": input_data}

            def _handler(self, data):
                return self.execute(data)
    """

    # ── 子类必须覆盖的类属性 ──────────────────────────────────
    SKILL_ID: str = ""
    SKILL_NAME: str = ""
    SKILL_VERSION: str = "1.0.0"
    SKILL_LAYER: str = "L4"  # 所在脑层级（L1-L5）

    # ── 依赖声明 ──────────────────────────────────
    REQUIRED_HEMISPHERES: List[str] = []  # 如 ["left", "right"]
    REQUIRED_TRACTS: List[str] = []       # 如 ["semantic", "memory"]
    PRIORITY: int = 50                    # 接线优先级（数字越小越先执行，硬约束）

    # ── Skill 类型（用于注册表分类）──────────────────────────
    SKILL_TYPE_BUILTIN = "builtin"        # 内置 Skill（基础工作流）
    SKILL_TYPE_LEARNED = "learned"        # 学习型 Skill（训练产出）
    SKILL_TYPE_COMPOSITE = "composite"    # 组合 Skill（多 Skill 编排）
    SKILL_TYPE: str = SKILL_TYPE_BUILTIN

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if not self.SKILL_ID:
            raise ValueError(
                f"{self.__class__.__name__} 必须设置非空 SKILL_ID 类属性"
            )
        super().__init__(name=self.SKILL_ID, config=config or {})

        # 激活状态
        self._activated: bool = False
        self._corpus_callosum: Any = None
        self._hemispheres: Dict[str, Any] = {}

        # 执行统计（用于遗忘机制与自优化）
        self._execution_count: int = 0
        self._success_count: int = 0
        self._failure_count: int = 0
        self._last_executed_at: float = 0.0
        self._last_failure_reason: Optional[str] = None

        # 资源句柄（子类在 _on_activate 中填写，_on_deactivate 中释放）
        self._resources: Dict[str, Any] = {}

    # ── 生命周期（模板方法，子类重写 hook）──────────────────

    def activate(
        self,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活技能：检查依赖 → 注册到脑区 → 标记已激活

        Args:
            corpus_callosum: 胼胝体实例（用于跨半球通讯）
            hemispheres: 半球字典 {"left": Hemisphere, "right": Hemisphere, ...}

        Returns:
            True 表示激活成功；False 表示失败（已记日志）
        """
        if self._activated:
            logger.warning(
                f"[WorkflowSkill] {self.SKILL_ID} 已激活，跳过重复激活"
            )
            return True

        # 1. 依赖检查：所需的半球是否齐全
        missing_hemispheres = [
            h for h in self.REQUIRED_HEMISPHERES if h not in hemispheres
        ]
        if missing_hemispheres:
            reason = (
                f"缺少所需半球: {missing_hemispheres} "
                f"(已有: {list(hemispheres.keys())})"
            )
            logger.warning(
                f"[WorkflowSkill] {self.SKILL_ID} 激活失败 — {reason}"
            )
            self._last_failure_reason = reason
            return False  # 优雅降级：记日志+跳过，不抛异常

        # 2. 依赖检查：所需的纤维束是否齐全（如果有胼胝体）
        if corpus_callosum is not None and self.REQUIRED_TRACTS:
            # 优先用公开 API list_tracts，回退到 _tracts 属性
            list_tracts_fn = getattr(corpus_callosum, "list_tracts", None)
            if callable(list_tracts_fn):
                available_tract_names = set(list_tracts_fn())
            else:
                _tracts_dict = getattr(corpus_callosum, "_tracts", None) or {}
                available_tract_names = set(_tracts_dict.keys()) if isinstance(_tracts_dict, dict) else set()
            missing_tracts = [
                t for t in self.REQUIRED_TRACTS if t not in available_tract_names
            ]
            if missing_tracts:
                reason = f"缺少所需纤维束: {missing_tracts}"
                logger.warning(
                    f"[WorkflowSkill] {self.SKILL_ID} 激活失败 — {reason}"
                )
                self._last_failure_reason = reason
                return False

        # 3. 调用子类的激活 hook
        try:
            ok = self._on_activate(corpus_callosum, hemispheres)
            if not ok:
                reason = f"_on_activate 返回 False"
                logger.warning(
                    f"[WorkflowSkill] {self.SKILL_ID} 激活失败 — {reason}"
                )
                self._last_failure_reason = reason
                return False
        except Exception as e:
            reason = f"_on_activate 异常: {e}"
            logger.error(
                f"[WorkflowSkill] {self.SKILL_ID} 激活异常 — {reason}",
                exc_info=True,
            )
            self._last_failure_reason = reason
            return False

        # 4. 标记已激活
        self._activated = True
        self._corpus_callosum = corpus_callosum
        self._hemispheres = dict(hemispheres)
        logger.info(
            f"[WorkflowSkill] {self.SKILL_ID} v{self.SKILL_VERSION} 已激活 "
            f"(layer={self.SKILL_LAYER}, priority={self.PRIORITY}, "
            f"hemispheres={self.REQUIRED_HEMISPHERES}, tracts={self.REQUIRED_TRACTS})"
        )
        return True

    def deactivate(self) -> bool:
        """停用技能：从脑区注销 → 释放资源 → 标记未激活

        Returns:
            True 表示停用成功
        """
        if not self._activated:
            logger.debug(
                f"[WorkflowSkill] {self.SKILL_ID} 未激活，deactivate 空操作"
            )
            return True

        # 1. 调用子类的停用 hook（释放资源）
        try:
            self._on_deactivate()
        except Exception as e:
            logger.error(
                f"[WorkflowSkill] {self.SKILL_ID} _on_deactivate 异常: {e}",
                exc_info=True,
            )
            # 继续走完注销流程，不因 hook 异常而阻塞

        # 2. 从所有注册的半球注销处理器
        for h_name in self.REQUIRED_HEMISPHERES:
            hemi = self._hemispheres.get(h_name)
            if hemi is None:
                continue
            unregister = getattr(hemi, "unregister_processor", None)
            if callable(unregister):
                try:
                    unregister(self.SKILL_ID)
                except Exception as e:
                    logger.debug(
                        f"[WorkflowSkill] {self.SKILL_ID} 从半球 {h_name} "
                        f"注销处理器失败: {e}"
                    )

        # 3. 清理状态
        self._resources.clear()
        self._activated = False
        self._corpus_callosum = None
        self._hemispheres.clear()
        logger.info(f"[WorkflowSkill] {self.SKILL_ID} 已停用")
        return True

    def execute(self, input_data: Any) -> Any:
        """执行工作流

        Args:
            input_data: 输入数据

        Returns:
            工作流输出；若未激活或执行失败返回 None
        """
        if not self._activated:
            logger.warning(
                f"[WorkflowSkill] {self.SKILL_ID} 未激活，拒绝执行"
            )
            return None

        self._execution_count += 1
        self._last_executed_at = time.time()
        try:
            result = self._execute(input_data)
            self._success_count += 1
            return result
        except Exception as e:
            self._failure_count += 1
            self._last_failure_reason = str(e)
            logger.error(
                f"[WorkflowSkill] {self.SKILL_ID} 执行失败: {e}",
                exc_info=True,
            )
            return None

    # ── 子类重写的 hook ──────────────────────────────────

    def _on_activate(
        self,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活 hook — 子类重写以注册处理器到半球、注册数据流到纤维束

        Returns:
            True 表示激活成功
        """
        return True

    def _on_deactivate(self) -> None:
        """停用 hook — 子类重写以释放持有的资源"""
        pass

    def _execute(self, input_data: Any) -> Any:
        """执行 hook — 子类必须重写以实现具体工作流逻辑"""
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须重写 _execute 方法"
        )

    # ── 状态查询 ──────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        """获取技能状态（符合用户硬约束：激活状态报告）"""
        success_rate = (
            self._success_count / self._execution_count
            if self._execution_count > 0
            else 0.0
        )
        return {
            "skill_id": self.SKILL_ID,
            "skill_name": self.SKILL_NAME,
            "version": self.SKILL_VERSION,
            "type": self.SKILL_TYPE,
            "layer": self.SKILL_LAYER,
            "priority": self.PRIORITY,
            "activated": self._activated,
            "required_hemispheres": list(self.REQUIRED_HEMISPHERES),
            "required_tracts": list(self.REQUIRED_TRACTS),
            "execution_count": self._execution_count,
            "success_count": self._success_count,
            "failure_count": self._failure_count,
            "success_rate": round(success_rate, 4),
            "last_executed_at": self._last_executed_at,
            "last_failure_reason": self._last_failure_reason,
        }

    @property
    def is_activated(self) -> bool:
        return self._activated

    def __repr__(self) -> str:
        state = "ACTIVE" if self._activated else "INACTIVE"
        return (
            f"WorkflowSkill({self.SKILL_ID} v{self.SKILL_VERSION}, "
            f"{state}, prio={self.PRIORITY})"
        )
