# -*- coding: utf-8 -*-
"""
具身执行系统 - 类型定义

定义执行系统中使用的核心数据类型：
- ActionType: 动作类型枚举
- Action: 执行动作
- Observation: 观察结果
- Evaluation: 评估结果
"""

import numpy as np
import time
from typing import Dict, List, Any
from dataclasses import dataclass, field
from enum import Enum


class ActionType(Enum):
    """动作类型"""
    MOVE = "move"           # 移动
    DRAW = "draw"           # 绘制
    COLOR = "color"         # 选择颜色
    ERASE = "erase"         # 擦除
    WAIT = "wait"           # 等待
    FINISH = "finish"       # 完成
    ADJUST = "adjust"       # 调整


@dataclass
class Action:
    """执行动作（L3 权威定义）

    2026-08-14（代码库独立审计登记与规则更新专项方案 §4.8）：
    - 原从 L4 two/ends/_types 反向 import（L3→L4 违反单向依赖 + 循环），
      改为本地定义（超集，同时满足 execution.py 位置参数用法与
      action_executor 注册字段 name/handler/description 用法）。
    - L4 two/ends/_types 保留 re-export 兼容（旧导入路径可用）。
    """

    type: ActionType
    parameters: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = None
    description: Any = None
    handler: Any = None
    name: Any = None
    requires_confirmation: Any = None
    timeout: Any = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()

    def __str__(self):
        return f"{self.type.value}({self.parameters})"


@dataclass
class Observation:
    """观察结果（L3 权威定义，同 Action 下沉原因）"""

    state: np.ndarray
    features: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


@dataclass
class Evaluation:
    """评估结果"""
    gap: float                   # 与目标的差距 (0.0 = 完美, 1.0 = 完全不匹配)
    strengths: List[str]         # 做得好的地方
    weaknesses: List[str]        # 需要改进的地方
    suggestions: List[str]       # 下一步建议
    confidence: float = 1.0      # 评估的置信度
