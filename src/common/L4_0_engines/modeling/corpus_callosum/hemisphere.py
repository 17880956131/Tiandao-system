# -*- coding: utf-8 -*-
"""
胼胝体半球 — 模型间通讯的主体单元

每个 Hemisphere 代表一个参与胼胝体通讯的"模型半球"，具有:
- 独立的偏侧化领域（专长分工）
- 独立的本地状态
- 本地处理能力

设计文档: docs/SYSTEM_TREE_ARCHITECTURE.md 第三章 3.3 节

用法:
    from common.L4_0_engines.modeling.corpus_callosum import Hemisphere

    left = Hemisphere(
        name="left_cognitive",
        lateralization=["language", "reasoning", "abstract_thinking"],
    )
    left.activate()
    result = left.process({"text": "你好"})
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.corpus_callosum_types import HemisphereStatus

logger = logging.getLogger(__name__)


class Hemisphere(BaseModule):
    """胼胝体半球 — 代表一个参与通讯的模型

    每个半球维护:
    - 偏侧化领域：此模型擅长的处理方向
    - 当前状态：本地状态字典
    - 处理器：本地处理逻辑

    设计理念（参考 SYSTEM_TREE_ARCHITECTURE.md 3.3.3 偏侧化分工）:
    - 左半球（认知模型）: 语言理解、逻辑推理、抽象思维、符号运算
    - 右半球（感知模型）: 视觉编码、听觉编码、空间感知、运动规划

    用法:
        hemi = Hemisphere(
            name="left_cognitive",
            lateralization=["language", "reasoning"],
        )
        hemi.set_processor(lambda data: {"out": data})
        hemi.activate()
        result = hemi.process({"text": "hello"})
    """

    def __init__(
        self,
        name: str,
        lateralization: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config or {})

        # 偏侧化领域：此模型擅长的方向列表
        self.lateralization: List[str] = list(lateralization or [])

        # 半球状态
        self.status: HemisphereStatus = HemisphereStatus.INACTIVE

        # 本地状态字典（模型自身维护的状态）
        self.state: Dict[str, Any] = {}

        # 本地处理器（由 set_processor 设置，向后兼容）
        self._processor: Optional[Callable[[Any], Any]] = None

        # 多处理器字典（按 skill_id 索引，支持工作流动态扩展）
        # 设计文档: docs/design/脑区工作流动态扩展专项方案.md 5.2 节
        self._processors: Dict[str, Callable[[Any], Any]] = {}

        # 统计信息
        self._stats: Dict[str, int] = {
            "processed": 0,
            "errors": 0,
            "transmitted": 0,
            "received": 0,
        }

        # 工作流角色（双脑体分工专用）："builder"（左脑构建者）/ "reviewer"（右脑审查者）/ ""（未设置）
        # 设计文档: docs/design/双脑体工作流分工专项方案.md §四 Phase 1
        self._workflow_role: str = ""

    # ── 生命周期 ──────────────────────────────────────────

    def activate(self) -> None:
        """激活半球"""
        self.status = HemisphereStatus.ACTIVE
        logger.info(
            f"[胼胝体] 半球 {self.name} 已激活, "
            f"偏侧化={self.lateralization}"
        )

    def suspend(self) -> None:
        """挂起半球"""
        self.status = HemisphereStatus.SUSPENDED
        logger.info(f"[胼胝体] 半球 {self.name} 已挂起")

    @property
    def is_active(self) -> bool:
        """是否处于活跃状态"""
        return self.status == HemisphereStatus.ACTIVE

    # ── 偏侧化查询 ──────────────────────────────────────────

    def has_domain(self, domain: str) -> bool:
        """是否覆盖某偏侧化领域"""
        return domain in self.lateralization

    def add_domain(self, domain: str) -> None:
        """新增偏侧化领域"""
        if domain not in self.lateralization:
            self.lateralization.append(domain)
            logger.debug(
                f"[胼胝体] 半球 {self.name} 新增偏侧化领域: {domain}"
            )

    # ── 工作流角色（双脑体分工）───────────────────────────────

    def set_workflow_role(self, role: str) -> None:
        """设置工作流角色（双脑体分工程式）

        合法角色:
          - "builder":  左脑构建者（扫描架构、自组装、注入权重）
          - "reviewer": 右脑审查者（验证匹配性、完整性、推理可行性）
          - "":         未设置（通用半球，向后兼容）

        设计文档: docs/design/双脑体工作流分工专项方案.md §四 Phase 1
        """
        VALID = {"builder", "reviewer", ""}
        if role not in VALID:
            logger.warning(
                f"[胼胝体] 半球 {self.name} 拒绝未知 workflow_role={role!r}, "
                f"合法值: {sorted(VALID)}"
            )
            return
        self._workflow_role = role
        logger.info(
            f"[胼胝体] 半球 {self.name} 工作流角色 → {role or '(unset)'}"
        )

    def get_workflow_role(self) -> str:
        """获取当前工作流角色"""
        return self._workflow_role

    # ── 处理器设置 ──────────────────────────────────────────

    def set_processor(self, processor: Callable[[Any], Any]) -> None:
        """设置本地默认处理器（向后兼容）

        Args:
            processor: 接受任意数据，返回处理结果的函数
        """
        self._processor = processor

    def register_processor(
        self,
        skill_id: str,
        processor: Callable[[Any], Any],
    ) -> None:
        """注册技能处理器（多处理器支持，按 skill_id 索引）

        用于工作流动态扩展：每个 WorkflowSkill 激活时调用此方法
        注册自己的处理器到对应半球，停用时调用 unregister_processor 注销。

        设计文档: docs/design/脑区工作流动态扩展专项方案.md 5.2 节

        Args:
            skill_id: 技能唯一标识
            processor: 接受任意数据，返回处理结果的函数
        """
        if not skill_id:
            logger.warning(
                f"[胼胝体] 半球 {self.name} 拒绝注册空 skill_id 处理器"
            )
            return
        self._processors[skill_id] = processor
        logger.debug(
            f"[胼胝体] 半球 {self.name} 注册处理器: {skill_id} "
            f"(当前共 {len(self._processors)} 个)"
        )

    def unregister_processor(self, skill_id: str) -> bool:
        """注销技能处理器

        Args:
            skill_id: 技能唯一标识

        Returns:
            True 表示注销成功；False 表示未找到
        """
        if skill_id in self._processors:
            self._processors.pop(skill_id, None)
            logger.debug(
                f"[胼胝体] 半球 {self.name} 注销处理器: {skill_id} "
                f"(剩余 {len(self._processors)} 个)"
            )
            return True
        return False

    def list_processors(self) -> List[str]:
        """列出所有已注册的 skill_id 处理器"""
        return list(self._processors.keys())

    # ── 本地处理 ──────────────────────────────────────────

    def process(self, data: Any, skill_id: Optional[str] = None) -> Any:
        """本地处理

        调用设置的处理器对数据进行处理。如果未设置处理器，则原样返回。

        Args:
            data: 输入数据
            skill_id: 可选，指定由哪个 Skill 的处理器处理；
                      若未指定或未找到，则用默认处理器

        Returns:
            处理结果；若半球非活跃状态，返回 None
        """
        if not self.is_active:
            logger.warning(f"[胼胝体] 半球 {self.name} 非活跃，跳过处理")
            return None

        # 优先使用指定 skill_id 的处理器
        if skill_id and skill_id in self._processors:
            try:
                result = self._processors[skill_id](data)
                self._stats["processed"] += 1
                return result
            except Exception as e:
                self._stats["errors"] += 1
                logger.error(
                    f"[胼胝体] 半球 {self.name} 处理器 {skill_id} 失败: {e}",
                    exc_info=True,
                )
                return None

        # 回退到默认处理器
        if self._processor is None and not self._processors:
            logger.debug(f"[胼胝体] 半球 {self.name} 未设置处理器，原样返回")
            self._stats["processed"] += 1
            return data

        if self._processor is None:
            # 有 skill_id 处理器但未匹配
            logger.debug(
                f"[胼胝体] 半球 {self.name} 无默认处理器且 skill_id={skill_id} "
                f"未匹配，原样返回"
            )
            self._stats["processed"] += 1
            return data

        try:
            result = self._processor(data)
            self._stats["processed"] += 1
            return result
        except Exception as e:
            self._stats["errors"] += 1
            logger.error(
                f"[胼胝体] 半球 {self.name} 处理失败: {e}",
                exc_info=True,
            )
            return None

    # ── 状态管理 ──────────────────────────────────────────

    def update_state(self, key: str, value: Any) -> None:
        """更新本地状态"""
        self.state[key] = value

    def get_state(self, key: str, default: Any = None) -> Any:
        """获取本地状态"""
        return self.state.get(key, default)

    def clear_state(self) -> None:
        """清空本地状态"""
        self.state.clear()

    # ── 统计 ──────────────────────────────────────────

    def record_transmit(self) -> None:
        """记录一次对外传递"""
        self._stats["transmitted"] += 1

    def record_receive(self) -> None:
        """记录一次接收"""
        self._stats["received"] += 1

    @property
    def stats(self) -> Dict[str, int]:
        """获取统计信息"""
        return dict(self._stats)

    def __repr__(self) -> str:
        role = (
            f", role={self._workflow_role}"
            if self._workflow_role else ""
        )
        return (
            f"Hemisphere({self.name}, {self.status.value}, "
            f"domains={len(self.lateralization)}{role})"
        )
