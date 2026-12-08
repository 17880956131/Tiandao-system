"""
DemandEngine — 需求引擎（从 thin_modules 合并而来）

功能：感知输入 → 需求涌现 → 自然语言目标

接口：
  - update(sensory): 更新感知状态
  - generate_demands(): 返回涌现的需求列表（每需求有 natural_language 属性）
  - get_state(): 返回引擎状态 {energy, entropy, latest_goals}
"""
from __future__ import annotations

import time
import numpy as np
from typing import List, Dict, Any, Optional

from common.L1_0_definitions.types.system.demand_engine_types import DemandGoal


import logging
_logger = logging.getLogger(__name__)
class DemandEngine:
    """(P37 审计：项目共约100个Engine类。DemandEngine是需求引擎(L5核心)，语义缓冲+需求生成，驱动系统主动行为的内驱力引擎。)"""
    def __init__(self):
        self._energy = 0.0
        self._entropy = 0.0
        self._latest_goals: List[DemandGoal] = []
        self._semantic_buffer = np.zeros(256, dtype=np.float32)
        self._seen_labels: Dict[str, float] = {}  # label → last_seen ts
        self._label_templates = {}
        self._label_decay_enabled = False
        self._label_ttl_s = 300.0  # 默认5分钟
        self._default_demands = [
            "探索周围环境", "识别当前场景", "学习新事物", "保持警觉", "理解对话意图",
        ]
        self._load_label_templates()

    def _load_label_templates(self):
        """从 config_router 读 label→目标模板与衰减配置。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("demand_engine") or {}
            self._label_templates = cfg.get("label_templates", {})
            defaults = cfg.get("default_demands")
            if isinstance(defaults, list) and defaults:
                self._default_demands = defaults
            self._label_decay_enabled = bool(cfg.get("label_decay_enabled", False))
            self._label_ttl_s = float(cfg.get("label_ttl_s", 300.0))
        except Exception as e:
            _logger.debug("_load_label_templates 操作失败: %s", e)

    def observe_labels(self, labels: List[str]):
        """接收真实检测 label，记录时间戳。"""
        now = time.time()
        for lb in labels:
            self._seen_labels[lb] = now

    def _active_labels(self) -> List[str]:
        """返回未过期的 label 列表。"""
        if not self._label_decay_enabled:
            return list(self._seen_labels.keys())
        now = time.time()
        active = [lb for lb, ts in self._seen_labels.items() if now - ts < self._label_ttl_s]
        # 清理过期
        expired = [lb for lb, ts in self._seen_labels.items() if now - ts >= self._label_ttl_s]
        for lb in expired:
            del self._seen_labels[lb]
        return active

    def update(self, sensory: Any):
        if isinstance(sensory, np.ndarray):
            self._semantic_buffer = sensory[:256] if sensory.size > 256 else sensory
            self._energy = float(np.sum(sensory[:256] ** 2))
            self._entropy = float(-np.sum(sensory[:256] * np.log(sensory[:256] + 1e-8)))

    def generate_demands(self) -> List[DemandGoal]:
        if self._energy < 0.01:
            return []

        # 有真实检测 label 时，按 label 生成具体目标
        goals = []
        active = self._active_labels()
        if active:
            for label in active[:3]:
                template = self._label_templates.get(label, f"观察并理解{label}")
                goals.append(DemandGoal(
                    natural_language=template,
                    confidence=min(1.0, self._energy / 5.0),
                    priority=1,
                ))
            # 补一条通用探索
            goals.append(DemandGoal(
                natural_language=self._default_demands[0],
                confidence=min(1.0, self._energy / 5.0),
                priority=2,
            ))
        else:
            # 无检测时回退默认兜底
            for i, text in enumerate(self._default_demands):
                if self._energy > i * 0.1:
                    goals.append(DemandGoal(
                        natural_language=text,
                        confidence=min(1.0, self._energy / 5.0),
                        priority=len(self._default_demands) - i,
                    ))
        self._latest_goals = goals[:3]
        return goals

    def get_state(self) -> Dict[str, Any]:
        return {
            "energy": float(self._energy),
            "entropy": float(self._entropy),
            "latest_goals": [g.natural_language for g in self._latest_goals],
        }


DEMAND_ENGINE = DemandEngine()


__all__ = ["DEMAND_ENGINE", "DemandEngine", "DemandGoal"]
