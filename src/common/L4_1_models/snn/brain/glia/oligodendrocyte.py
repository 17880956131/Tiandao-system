# -*- coding: utf-8 -*-
"""
天道 SNN — 少突胶质细胞（Oligodendrocyte）
================================================
髓鞘形成 + 跳跃传导

提取自 cells.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L4_1_models/snn/brain/glia/cells.py 行 723-1072
"""
from __future__ import annotations
import torch
import torch.nn as nn
from common.L3_0_base import BaseModule

# [P483] P168 拆分时遗漏 — 补 collections / typing（原 cells.py 模块级导入未带全）
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

# [P483] P168 拆分时遗漏 — 补 numpy 可用性标记（与 cells.py 保持一致）
import numpy as np
import logging
_logger = logging.getLogger(__name__)
try:
    np.zeros(1)  # type: ignore
    NP_AVAILABLE = True
except Exception as e:
    _logger.debug("oligodendrocyte 执行失败: %s", e)
    NP_AVAILABLE = False

# [P483] P168 拆分时遗漏 — 补 GlialCell 基类导入（STATE_* 常量定义于 cells.py）
from .cells import GlialCell  # noqa: E402

class Oligodendrocyte(nn.Module, BaseModule):
    """
    少突胶质细胞 — 髓鞘形成 + 跳跃传导 (Phase 3 实现，支持反向传播)

    核心改进:
      - myelin_gate: nn.Parameter(torch.zeros(num_layers, entity_dim))
      - 髓鞘化参数参与反向传播，通过梯度下降自动学习
      - TransformerLayer.forward() 中调用 apply_myelination() 真正影响计算

    核心功能:
      1. 髓鞘形成 Myelination: 高频通路逐渐被髓鞘包裹 (模拟"用进废退")
      2. 跳跃传导 Saltatory Conduction: 有髓鞘通路信号加速传递 (跳过中间计算)
      3. 信号差异化: 有髓鞘通路 = 快速直达, 无髓鞘通路 = 逐层传递

    接线方式:
      - BrainFluidOrchestrator.tick() → 调用 tick_with_inputs()
      - Astrocyte → 读取突触使用频率, 驱动髓鞘形成
      - TransformerLayer.forward() → apply_myelination() 缩放 FFN 输出
    """

    def __init__(self, num_units: int = 64,
                 entity_dim: Optional[int] = None,
                 num_layers: int = 6,
                 myelin_threshold: float = 0.7,
                 max_speedup: float = 99.0):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name="Oligodendrocyte")
        self.num_units = num_units
        self.entity_dim = entity_dim or num_units
        self.num_layers = num_layers
        self.myelin_threshold = myelin_threshold
        self.max_speedup = max_speedup

        # ── GlialCell 核心功能 (手动保留，因为不再继承 GlialCell) ──
        if NP_AVAILABLE:
            self.calcium = np.zeros(num_units, dtype=np.float32)
        else:
            self.calcium = [0.0] * num_units
        self.activation_state = GlialCell.STATE_RESTING
        self.step_count = 0
        self.last_active_step = -1
        self._wave_history: deque = deque(maxlen=50)

        # ── 可学习的髓鞘化门控: (num_layers, entity_dim) ──
        # 生物学映射: 每层的每个特征维度有自己的髓鞘化程度
        # 通过 sigmoid 约束到 [0, 1]，阈值以上生效
        self.myelin_gate = nn.Parameter(torch.zeros(num_layers, self.entity_dim))

        # ── 保留 dict-based myelin 用于 Astrocyte 交互和统计 ──
        self.myelin: Dict[Tuple[int, int], float] = {}
        self.myelin_log: deque = deque(maxlen=100)
        self.total_myelinated_paths: int = 0
        self.skip_count: int = 0
        self.total_signals: int = 0

    # ── GlialCell 核心方法 (复制自 GlialCell，保持行为一致) ──
    def stimulate(self, unit_indices: Optional[List[int]] = None,
                  amount: float = 0.1) -> Dict[str, Any]:
        if NP_AVAILABLE:
            if unit_indices is None:
                self.calcium = np.clip(self.calcium + amount, 0.0, 1.0)
            else:
                for idx in unit_indices:
                    if 0 <= idx < self.num_units:
                        self.calcium[idx] = min(1.0, self.calcium[idx] + amount)
        else:
            if unit_indices is None:
                for i in range(self.num_units):
                    self.calcium[i] = min(1.0, self.calcium[i] + amount)
            else:
                for idx in unit_indices:
                    if 0 <= idx < self.num_units:
                        self.calcium[idx] = min(1.0, self.calcium[idx] + amount)
        return self._update_activation_state()

    def decay(self, rate: float = 0.02) -> None:
        if NP_AVAILABLE:
            self.calcium = np.clip(self.calcium - rate, 0.0, 1.0)
        else:
            for i in range(self.num_units):
                self.calcium[i] = max(0.0, self.calcium[i] - rate)

    def _update_activation_state(self) -> Dict[str, Any]:
        if NP_AVAILABLE:
            mean_ca = float(np.mean(self.calcium))
            active_units = int(np.sum(self.calcium > 0.5))
        else:
            mean_ca = sum(self.calcium) / max(1, self.num_units)
            active_units = sum(1 for c in self.calcium if c > 0.5)
        active_ratio = active_units / max(1, self.num_units)
        if active_ratio > 0.5:
            self.activation_state = GlialCell.STATE_FULL
            self.last_active_step = self.step_count
        elif active_ratio > 0.1:
            self.activation_state = GlialCell.STATE_PARTIAL
        else:
            self.activation_state = GlialCell.STATE_RESTING
        return {
            "step": self.step_count,
            "mean_calcium": round(mean_ca, 4),
            "active_units": active_units,
            "active_ratio": round(active_ratio, 4),
            "state": self.activation_state,
        }

    def tick(self) -> Dict[str, Any]:
        self.step_count += 1
        self.decay()
        return self._update_activation_state()

    # ------------------------------------------------------------------
    # 可学习髓鞘化门控 (参与反向传播)
    # ------------------------------------------------------------------
    def get_myelination(self, layer_idx: int,
                        dim: Optional[int] = None) -> torch.Tensor:
        """
        获取指定层的髓鞘化缩放因子 [0, 1]。

        Args:
            layer_idx: 层索引
            dim: 目标维度 (如果与 entity_dim 不同则插值)
        
        Returns:
            髓鞘化门控张量 (dim,)
        """
        gate = torch.sigmoid(self.myelin_gate[layer_idx])
        if dim is not None and dim != self.entity_dim:
            gate = torch.nn.functional.interpolate(
                gate.view(1, 1, -1), size=(dim,), mode='linear'
            ).view(-1)
        return gate

    def apply_myelination(self, x: torch.Tensor,
                          layer_idx: int) -> torch.Tensor:
        """
        将髓鞘化门控应用到张量输出 (真正参与运算)。

        生物学: 髓鞘化高的特征维度 → 信号传递更快/更强
        数学:   output = x * sigmoid(myelin_gate[layer_idx])

        Args:
            x: 输入张量 (..., dim)
            layer_idx: 当前层索引
        
        Returns:
            髓鞘化后的张量 (..., dim)
        """
        gate = self.get_myelination(layer_idx, x.size(-1))
        # 广播乘法: x (..., dim) * gate (dim,)
        return x * gate

    def get_myelination_strength(self, layer_idx: int) -> float:
        """获取某层的平均髓鞘化强度 (用于统计，无梯度)"""
        with torch.no_grad():
            gate = torch.sigmoid(self.myelin_gate[layer_idx])
            return float(gate.mean().item())

    # ------------------------------------------------------------------
    # 髓鞘形成: 高频通路 → 髓鞘累积 (dict-based，用于统计和 Astrocyte 交互)
    # ------------------------------------------------------------------
    def myelinate_synapse(self, pre: int, post: int,
                          usage_count: int) -> float:
        """
        根据使用频率累积髓鞘覆盖度。
        
        生物学: 频繁使用的轴突被少突胶质细胞包裹, 形成髓鞘
        """
        key = (int(pre), int(post))
        # 生长速度: 使用次数越多越快, 但有上限 (0.1/次)
        growth = min(0.1, usage_count * 0.005)
        old_val = self.myelin.get(key, 0.0)
        new_val = min(1.0, old_val + growth)
        self.myelin[key] = new_val
        
        # 髓鞘化刺激钙信号
        self.stimulate(
            unit_indices=[pre % self.num_units, post % self.num_units], 
            amount=0.05
        )
        
        # 更新统计
        if old_val < self.myelin_threshold <= new_val:
            self.total_myelinated_paths += 1
            
        return new_val

    def update_myelin_from_astrocyte(self, astrocyte: Astrocyte) -> int:
        """
        从星形胶质细胞的突触使用记录更新髓鞘。
        
        Args:
            astrocyte: Astrocyte 实例, 读取其 synapse_usage
        
        Returns:
            本次更新的髓鞘化突触数
        """
        if astrocyte is None:
            return 0
            
        updated_count = 0
        synapse_usage = astrocyte.synapse_usage if hasattr(astrocyte, 'synapse_usage') else {}
        
        for (pre, post), usage_count in synapse_usage.items():
            if usage_count >= 5:  # 使用次数超过5次才开始髓鞘化
                self.myelinate_synapse(pre, post, usage_count)
                updated_count += 1
                
        if updated_count > 0:
            self.myelin_log.append({
                "step": self.step_count,
                "updated": updated_count,
                "total_myelinated": self.total_myelinated_paths,
            })
            
        return updated_count

    # ------------------------------------------------------------------
    # 跳跃传导: 有髓鞘通路 → 信号加速
    # ------------------------------------------------------------------
    def is_myelinated(self, pre: int, post: int) -> bool:
        """检查突触是否已髓鞘化 (覆盖度 >= threshold)"""
        return self.myelin.get((int(pre), int(post)), 0.0) >= self.myelin_threshold

    def speedup_factor(self, pre: int, post: int) -> float:
        """
        计算通路的信号加速因子。
        
        生物学: 有髓鞘的轴突信号以"跳跃传导"方式传递, 速度可快 100x
        """
        cov = self.myelin.get((int(pre), int(post)), 0.0)
        if cov < self.myelin_threshold:
            return 1.0  # 无髓鞘 → 正常速度
        # 渐进式加速: 覆盖度越高, 加速越多
        return 1.0 + (cov - self.myelin_threshold) / (1.0 - self.myelin_threshold) * self.max_speedup

    def should_skip_layer(self, pre: int, post: int, 
                          current_layer: int, total_layers: int) -> bool:
        """
        判断当前层是否可以跳过 (跳跃传导生效时)。
        
        当通路完全髓鞘化时, 信号可以直接跳到目标层, 跳过中间计算。
        """
        if not self.is_myelinated(pre, post):
            return False
            
        speedup = self.speedup_factor(pre, post)
        # 加速因子 >= 50x 时, 可以跳过某些层
        if speedup < 50.0:
            return False
            
        # 髓鞘覆盖度 >= 0.9 时, 允许跳过中间层
        cov = self.myelin.get((int(pre), int(post)), 0.0)
        if cov >= 0.9 and total_layers > 2:
            # 每隔一层跳过 (模拟跳跃传导的"郎飞结"效应)
            if current_layer % 2 == 1:
                self.skip_count += 1
                return True
                
        return False

    def get_signal_delay(self, pre: int, post: int, 
                          base_delay: float = 1.0) -> float:
        """
        计算通路的信号延迟。
        
        有髓鞘 → 延迟降低 (信号更快到达)
        """
        cov = self.myelin.get((int(pre), int(post)), 0.0)
        if cov < self.myelin_threshold:
            return base_delay
        # 延迟随覆盖度降低: 从 base_delay 降到 base_delay / max_speedup
        reduced_delay = base_delay / self.speedup_factor(pre, post)
        return max(0.01, reduced_delay)

    def count_myelinated(self) -> int:
        """返回已髓鞘化的通路数"""
        return sum(1 for v in self.myelin.values() if v >= self.myelin_threshold)

    def get_top_myelinated(self, top_n: int = 10) -> List[Tuple[Tuple[int, int], float]]:
        """返回髓鞘覆盖度最高的前 N 条通路"""
        sorted_items = sorted(
            self.myelin.items(), key=lambda kv: kv[1], reverse=True
        )
        return sorted_items[:top_n]

    # ------------------------------------------------------------------
    # 完整 tick: 每步调用 (集成到 BFO)
    # ------------------------------------------------------------------
    def tick_with_inputs(self,
                         astrocyte: Optional[Astrocyte] = None,
                         force_update: bool = False) -> Dict[str, Any]:
        """
        少突胶质完整 tick 流程。

        Args:
            astrocyte: Astrocyte 实例 (读取突触使用频率)
            force_update: 是否强制更新髓鞘 (即使没有新突触)
        
        Returns:
            本次 tick 的统计信息
        """
        self.step_count += 1

        # 1. 从 Astrocyte 更新髓鞘
        updated = 0
        if astrocyte is not None:
            updated = self.update_myelin_from_astrocyte(astrocyte)

        # 2. 统计当前髓鞘状态
        myelinated_count = self.count_myelinated()
        total_paths = len(self.myelin)
        
        # 3. 触发跳跃传导检查 (返回可跳过的通路)
        skipable_paths = []
        if myelinated_count > 0:
            for (pre, post), cov in self.myelin.items():
                if cov >= 0.9:
                    skipable_paths.append({
                        "pre": pre,
                        "post": post,
                        "coverage": cov,
                        "speedup": self.speedup_factor(pre, post),
                    })

        # 4. 基础: 钙衰减
        self.decay()
        base_state = self._update_activation_state()

        return {
            **base_state,
            "myelin": {
                "updated_synapses": updated,
                "total_paths": total_paths,
                "myelinated_paths": myelinated_count,
                "coverage_mean": float(np.mean(list(self.myelin.values()))) if self.myelin else 0.0,
            },
            "conduction": {
                "skipable_paths": len(skipable_paths),
                "skip_count_total": self.skip_count,
            },
            "top_myelinated": self.get_top_myelinated(5),
        }


__all__ = [
    "GlialCell",
    "Oligodendrocyte",
]
