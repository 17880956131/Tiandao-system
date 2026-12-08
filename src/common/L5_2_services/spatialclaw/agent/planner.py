# -*- coding: utf-8 -*-
"""SpatialClaw Agent 规划器

包含:
  - PolicyPlanner: 策略解析与默认策略定义
  - benchmark_policy: 策略基准测试
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Tuple

import numpy as np


# ═══════════════════════════════════════════════
#  默认推理策略
# ═══════════════════════════════════════════════

DEFAULT_POLICIES: Dict[str, List[Tuple[str, Dict, str]]] = {
    "scene_understanding": [
        ("get_frame_info", {}, "获取场景基本信息"),
        ("detect_objects", {}, "检测场景中的物体"),
        ("depth_estimate", {}, "估计场景深度"),
        ("compute_spatial_rel", {"obj_a": "objects", "obj_b": "objects"},
         "分析物体间空间关系"),
    ],
    "object_localization": [
        ("get_frame_info", {}, "获取场景信息"),
        ("detect_objects", {}, "检测目标物体"),
        ("depth_estimate", {}, "估计深度"),
        ("measure_distance_3d", {}, "测量物体间3D距离"),
    ],
    "occlusion_analysis": [
        ("depth_estimate", {}, "估计深度"),
        ("depth_to_pointcloud", {}, "转换3D点云"),
        ("compute_occlusion", {"phi": 10.0, "theta": 0.0},
         "检测遮挡区域"),
    ],
    "spatial_complexity": [
        ("get_frame_info", {}, "基本信息"),
        ("detect_objects", {}, "检测物体"),
        ("spatial_entropy", {}, "计算空间复杂度"),
        ("spatial_attention", {}, "空间注意力聚合"),
    ],
    "novel_view_exploration": [
        ("get_frame_info", {}, "基本场景"),
        ("depth_estimate", {}, "深度估计"),
        ("novel_view_synth", {"phi": -5, "theta": 5}, "新视角探索"),
        ("compute_occlusion", {}, "新视角遮挡分析"),
    ],
}


# ═══════════════════════════════════════════════
#  PolicyPlanner — 策略解析器
# ═══════════════════════════════════════════════

class PolicyPlanner(BaseModule):
    """策略规划器 — 解析自然语言策略为原语序列"""

    KEYWORDS_TO_PRIMITIVES: Dict[str, Tuple[str, Dict]] = {
        "物体": ("detect_objects", {}),
        "检测": ("detect_objects", {}),
        "深度": ("depth_estimate", {}),
        "距离": ("measure_distance_3d", {}),
        "3d": ("depth_to_pointcloud", {}),
        "空间关系": ("compute_spatial_rel", {}),
        "遮挡": ("compute_occlusion", {}),
        "视角": ("novel_view_synth", {}),
        "点云": ("depth_to_pointcloud", {}),
        "复杂度": ("spatial_entropy", {}),
        "注意力": ("spatial_attention", {}),
    }

    def is_builtin_policy(self, policy: str) -> bool:
        """检查是否为内置策略"""
        return policy in DEFAULT_POLICIES

    def get_builtin_steps(self, policy: str
                          ) -> List[Tuple[str, Dict, str]]:
        """获取内置策略步骤"""
        return DEFAULT_POLICIES.get(policy, [])

    def parse_policy(self, policy_text: str
                     ) -> List[Tuple[str, Dict, str]]:
        """从自然语言策略解析为原语序列"""
        steps = [("get_frame_info", {}, "获取场景信息")]

        for keyword, (prim, args) in self.KEYWORDS_TO_PRIMITIVES.items():
            if keyword in policy_text:
                steps.append((prim, args, f"自动匹配: {keyword}"))

        return steps


# ═══════════════════════════════════════════════
#  基准测试函数
# ═══════════════════════════════════════════════

def benchmark_policy(agent: Any, policy: str,
                     n_trials: int = 5) -> Dict[str, Any]:
    """基准测试策略 — 对标 SpatialClaw 的 20 基准评估

    Args:
        agent: SpatialClawAgent 实例
        policy: 策略名称
        n_trials: 测试轮次

    Returns:
        {policy, avg_confidence, avg_steps, avg_time_ms, ...}
    """
    confidences = []
    timings = []
    steps_list = []

    for _ in range(n_trials):
        agent.set_policy(policy)
        result = agent.run()
        confidences.append(result.confidence)
        timings.append(result.total_ms)
        steps_list.append(result.total_steps)

    return {
        "policy": policy,
        "n_trials": n_trials,
        "avg_confidence": round(float(np.mean(confidences)), 3),
        "avg_steps": round(float(np.mean(steps_list)), 1),
        "avg_time_ms": round(float(np.mean(timings)), 1),
        "backend": "SpatialClawAgent",
    }


__all__ = [
    "PolicyPlanner",
    "DEFAULT_POLICIES",
    "benchmark_policy",
]
