# -*- coding: utf-8 -*-
"""
TrajectoryManager — 轨迹管理统一器
=====================================

[P357] T1/T3 缺陷修复
统一管理：
  - 轨迹固化（EWC 权重按阶段调节 + 组件冻结标记）
  - 轨迹突出（loss 权重按阶段调节 + 组件突出标记）

设计原则：
  - 不新建 EWC 类、不新建 loss 加权逻辑——只做"按阶段调参"的编排
  - 配置驱动：每个 phase 定义 solidify/highlight 列表
  - 接入 WholeBrainTrainingEngine：phase 切换时自动调参

配置（unified_training.yaml: trajectory）：
  enabled: true
  phases:
    - name: perception
      solidify: []                    # 前期不固化（都在学）
      highlight: [vision, auditory]   # 突出感知路径
      ewc_weight: 0.01                 # 弱固化（不压制学习）
    - name: cognition
      solidify: [vision, auditory]     # 固化感知路径
      highlight: [language, reasoning]  # 突出认知路径
      ewc_weight: 0.1                  # 强固化感知
    - name: integration
      solidify: [vision, auditory, language]
      highlight: [decision, emotion]
      ewc_weight: 0.2                  # 最强固化

创建时间：2026-09-20
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger("TrajectoryManager")


class TrajectoryManager:
    """轨迹管理统一器

    用法：
        tm = TrajectoryManager(config)
        tm.on_phase_switch("cognition")
        ewc_w = tm.get_ewc_weight()           # → 0.1
        lw = tm.get_component_loss_weight("vision")  # → 0.2 (固化=降低学习率权重)
        lw = tm.get_component_loss_weight("language") # → 2.0 (突出=放大权重)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        traj_cfg = cfg.get("trajectory", {})

        self.enabled: bool = bool(traj_cfg.get("enabled", True))
        self._phases: List[Dict[str, Any]] = traj_cfg.get("phases", [])
        self._current_phase: str = ""

        # 运行时状态
        self._solidified: set = set()       # 当前固化的组件
        self._highlighted: set = set()      # 当前突出的组件
        self._current_ewc_weight: float = 0.05
        self._base_loss_weight: float = 1.0  # 基础 loss 权重

        if self.enabled:
            logger.info(
                "[P357] TrajectoryManager: %d 个阶段配置, enabled=%s",
                len(self._phases), self.enabled,
            )

    def on_phase_switch(self, phase_name: str) -> Dict[str, Any]:
        """阶段切换时调用：更新固化/突出列表 + EWC 权重

        Returns: 本次切换的摘要（日志/监控用）
        """
        if not self.enabled:
            return {"phase": phase_name, "action": "skipped"}

        # 找到该阶段配置
        phase_cfg = None
        for p in self._phases:
            if p.get("name") == phase_name:
                phase_cfg = p
                break

        if phase_cfg is None:
            # 无配置 → 默认行为：不固化，全部突出权重 1.0
            self._solidified = set()
            self._highlighted = set()
            self._current_ewc_weight = 0.05
            self._current_phase = phase_name
            return {"phase": phase_name, "action": "default", "ewc_weight": 0.05}

        old_solidify = self._solidified.copy()
        old_highlight = self._highlighted.copy()

        self._current_phase = phase_name
        self._solidified = set(phase_cfg.get("solidify", []))
        self._highlighted = set(phase_cfg.get("highlight", []))
        self._current_ewc_weight = float(phase_cfg.get("ewc_weight", 0.05))

        result = {
            "phase": phase_name,
            "action": "switched",
            "solidify": sorted(self._solidified),
            "highlight": sorted(self._highlighted),
            "ewc_weight": self._current_ewc_weight,
            "added_solidify": sorted(self._solidified - old_solidify),
            "added_highlight": sorted(self._highlighted - old_highlight),
            "removed_solidify": sorted(old_solidify - self._solidified),
            "removed_highlight": sorted(old_highlight - self._highlighted),
        }

        logger.info(
            "[P357] 阶段切换: %s → solidify=%s, highlight=%s, ewc=%.3f",
            phase_name, sorted(self._solidified), sorted(self._highlighted),
            self._current_ewc_weight,
        )
        return result

    def get_ewc_weight(self) -> float:
        """当前阶段的 EWC 权重（供 CognitiveConsistencyLoss 使用）"""
        return self._current_ewc_weight if self.enabled else 0.05

    def get_component_loss_weight(self, component_name: str) -> float:
        """获取组件的 loss 权重

        规则：
          - 被突出（highlight）的组件 → 权重放大 2.0x
          - 被固化（solidify）的组件 → 权重降低 0.2x（减少学习力度，保护旧知识）
          - 普通组件 → 1.0
        """
        if not self.enabled:
            return 1.0

        # 检查组件名是否匹配（支持模糊匹配："vision_generative_model" 匹配 "vision"）
        def _matches(name: str) -> bool:
            return name in component_name or component_name.startswith(name)

        # 突出优先于固化
        for h in self._highlighted:
            if _matches(h):
                return 2.0

        for s in self._solidified:
            if _matches(s):
                return 0.2

        return 1.0

    def is_solidified(self, component_name: str) -> bool:
        """组件是否被固化（是否需要冻结/低学习率）"""
        if not self.enabled:
            return False
        return any(s in component_name or component_name.startswith(s) for s in self._solidified)

    def is_highlighted(self, component_name: str) -> bool:
        """组件是否被突出"""
        if not self.enabled:
            return False
        return any(h in component_name or component_name.startswith(h) for h in self._highlighted)

    def get_state(self) -> Dict[str, Any]:
        """当前状态快照（监控/持久化用）"""
        return {
            "enabled": self.enabled,
            "current_phase": self._current_phase,
            "solidified": sorted(self._solidified),
            "highlighted": sorted(self._highlighted),
            "ewc_weight": self._current_ewc_weight,
        }
