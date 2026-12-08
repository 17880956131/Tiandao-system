# -*- coding: utf-8 -*-
"""AdaptiveFusionModulator — adaLN-Single自适应融合调制器 (canonical)

迁移自: common.L4_0_engines.research.sana.world.opt.world
完整实现提取内联于本文件 (旧路径为 re-export 壳)。
参考: Sana (NVlabs/MIT, ICLR 2025 Oral)

本模块是 AdaptiveFusionModulator 的唯一真实实现源。
旧路径 common.L4_1_models.world_model.sana_optimizer.fusion 保留下层 re-export 别名。
"""
from __future__ import annotations

import numpy as np
from collections import deque
from typing import Any, Dict

from common.L3_0_base import BaseModule


class AdaptiveFusionModulator(BaseModule):
    """Sana adaLN-Single 自适应融合权重 — 替换固定权重

    现有问题:
      - UnifiedWorldModel._fusion_weights = {'physics':0.4, 'diffusion':0.3, 'memory':0.3}
      - 固定权重不随状态变化 → 低适应性

    Sana 优化:
      - adaLN-Single: 时间/状态嵌入 → 动态调制6组权重 (shift/scale/gate × 3modalities)
      - gate机制: 控制每种模态的有效贡献 (0=关, 1=全开)
      - 分析: 早期→高物理权重, 中期→平衡, 晚期→高扩散/记忆

    对接: UnifiedWorldModel._fused_prediction() 中的权重计算
    """

    def __init__(self, state_dim: int = 256, num_modalities: int = 3):
        self._state_dim = state_dim
        self._num_modalities = num_modalities

        # Sana adaLN-Single: 一个共享表调制所有模态
        # (6, state_dim) → 3组调制参数 (shift/scale/gate), 每组2个 (x2 = 6)
        rng = np.random.RandomState(42)
        self._table = rng.randn(3 * 2, state_dim).astype(np.float32) * 0.02

        self._fusion_history: deque = deque(maxlen=30)
        self._mode_names = ["physics", "diffusion", "memory"]

    def compute_weights(self, state: np.ndarray,
                        t: float = 0.5) -> Dict[str, float]:
        """Sana adaLN 自适应权重计算 — 替代固定 fusion_weights

        Args:
            state: (dim,) 当前状态向量
            t: 时间比率 (0=初始→1=最终)

        Returns: {'physics': w1, 'diffusion': w2, 'memory': w3}, sum=1.0
        """
        if len(state) < self._state_dim:
            state = np.pad(state, (0, self._state_dim - len(state)))
        else:
            state = state[:self._state_dim]

        # Sana 时间嵌入
        half = self._state_dim // 2
        freqs = 1.0 / (10000.0 ** (np.arange(0, half, 2) / half))
        angles = t * freqs
        t_emb = np.zeros(self._state_dim, dtype=np.float32)
        t_emb[:half:2] = np.sin(angles)
        t_emb[1:half:2] = np.cos(angles)

        weights = []
        for i in range(self._num_modalities):
            shift = float(self._table[i * 2] @ t_emb * 0.05)
            scale = float(self._table[i * 2 + 1] @ t_emb * 0.05)

            # gate: sigmoid → (0, 1)
            # 融合状态信号: norm(state) 越大 → 越确定性→ 扩散/记忆权重↑
            state_signal = float(np.linalg.norm(state)) / self._state_dim * 0.5
            gate = 1.0 / (1.0 + np.exp(-state_signal * 3.0 + shift))

            # 根据时间t调整: 早期→物理高, 晚期→扩散/记忆高
            if i == 0:    # physics: 早期高
                gate = gate * (1.0 - t * 0.3) + 0.1
            elif i == 1:  # diffusion: 中期高
                gate = gate * (0.5 + 0.5 * np.sin(t * np.pi))
            else:         # memory: 晚期递增
                gate = gate * (0.2 + 0.8 * t)

            gate = np.clip(gate, 0.05, 0.95)

            raw = gate * (1.0 + scale) + shift
            weights.append(max(0.01, raw))

        # 归一化 → sum=1.0
        total = sum(weights)
        weights = [w / total for w in weights]

        result = {
            self._mode_names[i]: round(weights[i], 4)
            for i in range(self._num_modalities)
        }
        self._fusion_history.append(result)
        return result

    def get_trend(self) -> Dict[str, str]:
        """最近融合权重趋势"""
        if len(self._fusion_history) < 3:
            return {}
        recent = list(self._fusion_history)[-5:]
        trends = {}
        for mode in self._mode_names:
            first = recent[0].get(mode, 0)
            last = recent[-1].get(mode, 0)
            if first > last * 1.5:
                trends[mode] = "decreasing"
            elif last > first * 1.5:
                trends[mode] = "increasing"
            else:
                trends[mode] = "stable"
        return trends

    @property
    def stats(self) -> Dict[str, Any]:
        current = (list(self._fusion_history)[-1]
                   if self._fusion_history else {})
        return {
            "current_weights": current,
            "trends": self.get_trend(),
            "history_size": len(self._fusion_history),
            "method": "adaLN-Single time-modulated",
        }
