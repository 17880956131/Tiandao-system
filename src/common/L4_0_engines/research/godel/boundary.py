# -*- coding: utf-8 -*-
"""
CompletenessBoundary — 决策完备性边界检测器

借鉴塔珀公式的"不可达真理"特性：在 GodelDecisionEngine 中引入完备性边界声明，
当搜索落入不可达区域时输出"不可证明"而非强行编造。

参考文档：METACOGNITION_SELF_REFERENCE_OPTIMIZATION.md §3 M2
"""

from typing import Dict, Any, List, Optional, Tuple
from collections import deque

from common.L3_0_base import BaseModule


class CompletenessBoundary(BaseModule):
    """
    完备性边界检测器 — 检测三种不可达模式

    实现塔珀公式"不可达真理"特性的工程映射：
    - 塔珀公式：包含万物但找不到所需信息
    - 本实现：搜索空间完备但目标不可达

    三种不可达模式：
    1. 指纹环（fingerprint_cycle）：状态指纹出现循环（A→B→C→A）
    2. 深度爆炸（depth_explosion）：反思深度超过阈值（默认17，致敬塔珀公式17行）
    3. 信息熵停滞（entropy_stagnation）：连续N步搜索的信息熵变化 < ε
    """

    def __init__(self, max_depth: int = 17, entropy_epsilon: float = 0.01,
                 cycle_detection: bool = True, entropy_window: int = 5):
        super().__init__(name='CompletenessBoundary')
        self.max_depth = max_depth
        self.entropy_epsilon = entropy_epsilon
        self.cycle_detection = cycle_detection
        self.entropy_window = entropy_window

        self._fingerprint_history: deque = deque(maxlen=100)
        self._entropy_history: deque = deque(maxlen=entropy_window)
        self._search_depth = 0

    def check(self, state_fingerprint: Optional[int] = None,
              depth: int = 0, entropy: Optional[float] = None) -> Dict[str, Any]:
        """
        检查当前搜索状态是否落入不可达区域

        Args:
            state_fingerprint: 当前状态指纹（用于检测指纹环）
            depth: 当前搜索深度
            entropy: 当前信息熵值（用于检测熵停滞）

        Returns:
            {
                'unreachable': bool,
                'reason': None | 'fingerprint_cycle' | 'depth_explosion' | 'entropy_stagnation',
                'cycle_length': int | None,
                'search_depth': int,
                'entropy_delta': float | None,
                'recommendation': str
            }
        """
        self._search_depth = depth

        if self.cycle_detection and state_fingerprint is not None:
            cycle_result = self._detect_fingerprint_cycle(state_fingerprint)
            if cycle_result['cycle_detected']:
                return {
                    'unreachable': True,
                    'reason': 'fingerprint_cycle',
                    'cycle_length': cycle_result['cycle_length'],
                    'search_depth': depth,
                    'entropy_delta': None,
                    'recommendation': '搜索陷入指纹环，需要外部信息注入或认知结构升级'
                }

        if depth >= self.max_depth:
            return {
                'unreachable': True,
                'reason': 'depth_explosion',
                'cycle_length': None,
                'search_depth': depth,
                'entropy_delta': None,
                'recommendation': f'反思深度达到阈值({self.max_depth})仍未收敛，判定为不可证明'
            }

        if entropy is not None:
            stagnation_result = self._detect_entropy_stagnation(entropy)
            if stagnation_result['stagnation_detected']:
                return {
                    'unreachable': True,
                    'reason': 'entropy_stagnation',
                    'cycle_length': None,
                    'search_depth': depth,
                    'entropy_delta': stagnation_result['delta'],
                    'recommendation': '信息熵停滞，搜索已退化，需要引入新的搜索方向'
                }

        return {
            'unreachable': False,
            'reason': None,
            'cycle_length': None,
            'search_depth': depth,
            'entropy_delta': None,
            'recommendation': None
        }

    def _detect_fingerprint_cycle(self, fingerprint: int) -> Dict[str, Any]:
        """检测指纹环"""
        if fingerprint in self._fingerprint_history:
            idx = list(self._fingerprint_history).index(fingerprint)
            cycle_length = len(self._fingerprint_history) - idx
            self._fingerprint_history.append(fingerprint)
            return {'cycle_detected': True, 'cycle_length': cycle_length}

        self._fingerprint_history.append(fingerprint)
        return {'cycle_detected': False, 'cycle_length': 0}

    def _detect_entropy_stagnation(self, entropy: float) -> Dict[str, Any]:
        """检测信息熵停滞"""
        self._entropy_history.append(entropy)

        if len(self._entropy_history) < self.entropy_window:
            return {'stagnation_detected': False, 'delta': None}

        min_entropy = min(self._entropy_history)
        max_entropy = max(self._entropy_history)
        delta = max_entropy - min_entropy

        if delta < self.entropy_epsilon:
            return {'stagnation_detected': True, 'delta': delta}

        return {'stagnation_detected': False, 'delta': delta}

    def reset(self):
        """重置检测器状态"""
        self._fingerprint_history.clear()
        self._entropy_history.clear()
        self._search_depth = 0

    def get_state(self) -> Dict[str, Any]:
        """获取检测器状态"""
        return {
            'max_depth': self.max_depth,
            'entropy_epsilon': self.entropy_epsilon,
            'cycle_detection': self.cycle_detection,
            'fingerprint_history_length': len(self._fingerprint_history),
            'entropy_history_length': len(self._entropy_history),
            'current_depth': self._search_depth
        }


__all__ = ['CompletenessBoundary']


if __name__ == "__main__":
    print("=" * 70)
    print("🔍 CompletenessBoundary — 决策完备性边界检测器 Demo")
    print("=" * 70)

    boundary = CompletenessBoundary(max_depth=5, entropy_epsilon=0.01)

    print("\n📊 测试1: 正常搜索（无不可达）")
    for i in range(3):
        result = boundary.check(state_fingerprint=i, depth=i, entropy=0.5 + i * 0.1)
        print(f"   深度{i}: unreachable={result['unreachable']}, reason={result['reason']}")

    print("\n📊 测试2: 深度爆炸（超过阈值）")
    for i in range(5, 7):
        result = boundary.check(state_fingerprint=i, depth=i, entropy=0.9)
        print(f"   深度{i}: unreachable={result['unreachable']}, reason={result['reason']}")

    boundary.reset()

    print("\n📊 测试3: 指纹环检测")
    fingerprints = [100, 200, 300, 100]
    for i, fp in enumerate(fingerprints):
        result = boundary.check(state_fingerprint=fp, depth=i, entropy=0.5)
        print(f"   指纹{fp}: unreachable={result['unreachable']}, reason={result['reason']}, cycle_length={result['cycle_length']}")

    boundary.reset()

    print("\n📊 测试4: 信息熵停滞")
    for i in range(6):
        entropy = 0.5 + (i % 2) * 0.005
        result = boundary.check(state_fingerprint=i, depth=i, entropy=entropy)
        print(f"   熵={entropy:.4f}: unreachable={result['unreachable']}, reason={result['reason']}, delta={result.get('entropy_delta')}")

    print("\n✅ CompletenessBoundary Demo 完成")
