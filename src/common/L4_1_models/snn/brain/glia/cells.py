# -*- coding: utf-8 -*-
"""
神经胶质细胞网络 — 星形胶质、小胶质、少突胶质、基类

基于 NYU Grossman 医学院 2025 活体3D胶质细胞网研究:
  1. 星形胶质 (Astrocyte): 代谢调节 + K+ 离子稳态 + 突触支持 (三突触模型)
  2. 小胶质 (Microglia):   免疫监视 + 突触修剪 (睡眠期 20% 整体收缩)
  3. 少突胶质 (Oligodendrocyte): 髓鞘形成 + 跳跃传导 (信号加速 100x)

与现有组件接线方式:
  BrainFluidOrchestrator → .astrocyte (代谢/离子/突触三功能调节)
  NeuronLifecycleManager → .microglia (已存在的修剪逻辑)
  LiquidCognitiveBridge  → .myelination (髓鞘跳步计算)
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from typing import Dict, Any, Optional, List, Tuple
from collections import deque
import logging

_logger = logging.getLogger("glia")

try:
    import numpy as np
    NP_AVAILABLE = True
except Exception as e:
    _logger.debug("cells 执行失败: %s", e)
    NP_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception as e:
    _logger.debug("cells 执行失败: %s", e)
    TORCH_AVAILABLE = False


# ════════════════════════════════════════════════════════════════
# 1. GlialCell — 所有胶质细胞的基类
# ════════════════════════════════════════════════════════════════

class GlialCell(BaseModule):
    """
    胶质细胞基类

    所有胶质细胞共享以下通用机制:
      - 钙波 (calcium wave): 慢速 (~秒级) 局部信号扩散
      - 神经递质受体: 接收谷氨酸/ATP/腺苷等胶质递质
      - 激活状态: resting / partially_active / fully_active
      - 生命周期步数统计
    """

    STATE_RESTING = "resting"
    STATE_PARTIAL = "partial"
    STATE_FULL = "active"

    def __init__(self, cell_id: str = "", num_units: int = 64):
        super().__init__(name=cell_id or self.__class__.__name__)
        self.num_units = num_units
        self.cell_id = cell_id or self.__class__.__name__

        # 钙浓度 (0.0 ~ 1.0, 超出触发钙波)
        if NP_AVAILABLE:
            self.calcium = np.zeros(num_units, dtype=np.float32)
        else:
            self.calcium = [0.0] * num_units

        self.activation_state = self.STATE_RESTING
        self.step_count = 0
        self.last_active_step = -1

        # 钙波传播历史 (最近 50 步)
        self._wave_history: deque = deque(maxlen=50)

    # ------------------------------------------------------------------
    # 基础机制
    # ------------------------------------------------------------------
    def stimulate(self, unit_indices: Optional[List[int]] = None,
                  amount: float = 0.1) -> Dict[str, Any]:
        """
        刺激指定单元: 提高钙浓度
        Args:
            unit_indices: 要刺激的单元索引, None=全部
            amount: 钙浓度增量
        Returns:
            刺激后的激活统计
        """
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

        stats = self._update_activation_state()
        return stats

    def decay(self, rate: float = 0.02) -> None:
        """每步自然衰减钙浓度 (模拟胶质细胞钙回收)"""
        if NP_AVAILABLE:
            self.calcium = np.clip(self.calcium - rate, 0.0, 1.0)
        else:
            for i in range(self.num_units):
                self.calcium[i] = max(0.0, self.calcium[i] - rate)

    def propagate_calcium_wave(self, spread: int = 2,
                               factor: float = 0.6) -> Dict[str, Any]:
        """
        钙波传播: 活跃单元 → 相邻扩散 (类似 NYU 胶质网)
        Args:
            spread: 相邻扩散半径
            factor: 扩散衰减系数
        Returns:
            本次波传播统计
        """
        if not NP_AVAILABLE:
            return {"wave_propagated": False, "reason": "numpy unavailable"}

        active = np.where(self.calcium > 0.5)[0]
        if len(active) == 0:
            self._wave_history.append({"active_count": 0, "spread_count": 0})
            return {"wave_propagated": False, "active_count": 0}

        n = self.num_units
        new_calcium = self.calcium.copy()
        spread_count = 0

        for idx in active:
            for dx in range(-spread, spread + 1):
                if dx == 0:
                    continue
                j = idx + dx
                if 0 <= j < n:
                    contribution = self.calcium[idx] * factor * (1.0 - abs(dx) / (spread + 1))
                    new_calcium[j] = min(1.0, new_calcium[j] + contribution)
                    spread_count += 1

        self.calcium = new_calcium
        stats = self._update_activation_state()
        stats["wave_propagated"] = True
        stats["spread_count"] = spread_count
        stats["active_seeds"] = int(len(active))
        self._wave_history.append(stats)
        return stats

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _update_activation_state(self) -> Dict[str, Any]:
        """根据钙浓度更新激活状态"""
        if NP_AVAILABLE:
            mean_ca = float(np.mean(self.calcium))
            active_units = int(np.sum(self.calcium > 0.5))
        else:
            mean_ca = sum(self.calcium) / max(1, self.num_units)
            active_units = sum(1 for c in self.calcium if c > 0.5)

        active_ratio = active_units / max(1, self.num_units)
        if active_ratio > 0.5:
            self.activation_state = self.STATE_FULL
            self.last_active_step = self.step_count
        elif active_ratio > 0.1:
            self.activation_state = self.STATE_PARTIAL
        else:
            self.activation_state = self.STATE_RESTING

        return {
            "step": self.step_count,
            "mean_calcium": round(mean_ca, 4),
            "active_units": active_units,
            "active_ratio": round(active_ratio, 4),
            "state": self.activation_state,
        }

    def tick(self) -> Dict[str, Any]:
        """每步调用：衰减 + 返回状态"""
        self.step_count += 1
        self.decay()
        return self._update_activation_state()

    def get_state(self) -> Dict[str, Any]:
        return self._update_activation_state()


# ════════════════════════════════════════════════════════════════
# 2. Astrocyte — 星形胶质细胞 (Phase 1 完整实现)
# ════════════════════════════════════════════════════════════════

class Astrocyte(GlialCell):
    """
    星形胶质细胞 (三突触模型: 突触前 + 突触后 + 星形胶质终足)

    三项核心功能 (P2 Phase 1 实现):
      1. 代谢调节 MetabolicRegulation: 根据活跃度分配"能量配额"给脑区
      2. 离子稳态 IonicHomeostasis:   清除突触外 K+, 动态调节 SNN 阈值
      3. 突触支持 SynapticSupport:     记录高频突触 → 标记"重要" (保护免于修剪)

    与 BrainFluidOrchestrator 的接线点:
      在 BFO.tick() 末尾:
        - 给 encoder_spike_sum 加权 (代谢: 活跃区获得更多能量)
        - 调 snn_encoder/snn_decoder 的 LIF 阈值 (离子: 高频区阈值降低)
        - 记录 synapse 使用频率 → 返回 important_synapses 给 Microglia
    """

    # 区域名 → 索引范围映射 (默认64单元: 8区域 × 8单元)
    DEFAULT_REGIONS = {
        "frontal": (0, 8), "parietal": (8, 16), "temporal": (16, 24),
        "occipital": (24, 32), "hippocampus": (32, 40), "amygdala": (40, 48),
        "thalamus": (48, 56), "cerebellum": (56, 64),
    }

    def __init__(self, num_units: int = 64,
                 region_map: Optional[Dict[str, Tuple[int, int]]] = None,
                 energy_total: float = 100.0,
                 ionic_gain: float = 0.15,
                 importance_threshold: int = 50,
                 usage_decay_rate: float = 0.995):
        super().__init__(cell_id="Astrocyte", num_units=num_units)

        # 区域配置
        self.region_map = region_map or (
            self.DEFAULT_REGIONS if num_units >= 64 else {"global": (0, num_units)}
        )

        # ── 功能一: 代谢调节 ──
        self.total_energy_budget = energy_total
        self.region_allocation = {
            r: energy_total / len(self.region_map) for r in self.region_map
        }
        self.usage_history: deque = deque(maxlen=200)  # 每区域最近 200 步使用量

        # ── 功能二: 离子稳态 ──
        self.ionic_gain = ionic_gain
        self.extracellular_k = np.zeros(num_units, dtype=np.float32) if NP_AVAILABLE else [0.0] * num_units
        self.threshold_modulation = np.ones(num_units, dtype=np.float32) if NP_AVAILABLE else [1.0] * num_units

        # ── 功能三: 突触支持 ──
        # (pre, post) 元组 → 使用计数
        self.synapse_usage: Dict[Tuple[int, int], int] = {}
        self.important_synapses: set = set()  # 被标记重要, 免于修剪
        self.importance_threshold = importance_threshold  # 使用次数超过此值 → 重要
        self.usage_decay_rate = usage_decay_rate   # 每步衰减旧计数

    # ============================================================
    #  功能一: 代谢调节 — 基于活跃度的能量动态配额
    # ============================================================
    def allocate_energy(self, activity_vector: Any,
                        min_ratio: float = 0.05) -> Dict[str, float]:
        """
        根据各区域当前活动度分配下一阶段的能量配额。

        思路 (NYU 胶质细胞网观察):
          活跃星形胶质终足 → 血流增加 → 该脑区能量增加
        Args:
            activity_vector: 每个单元的活动量 (spike_count / firing_rate)
            min_ratio: 任一区域至少占总预算的比例 (防止饿死)
        Returns:
            {区域名: 下阶段能量配额}
        """
        if not NP_AVAILABLE:
            return {r: self.region_allocation[r] for r in self.region_map}

        activity = np.asarray(activity_vector, dtype=np.float32).ravel()
        if len(activity) < self.num_units:
            padded = np.zeros(self.num_units, dtype=np.float32)
            padded[:len(activity)] = activity
            activity = padded
        else:
            activity = activity[:self.num_units]

        # 1. 按区域统计活动度
        region_activity: Dict[str, float] = {}
        for region, (s, e) in self.region_map.items():
            region_activity[region] = float(np.sum(activity[s:e])) + 1e-6

        # 2. 总活动度 & 归一化比例
        total_activity = sum(region_activity.values())
        if total_activity < 1e-8:
            norm_ratios = {r: 1.0 / len(self.region_map) for r in self.region_map}
        else:
            norm_ratios = {r: region_activity[r] / total_activity for r in self.region_map}

        # 3. 应用最小比例保底, 重新归一化
        n = len(self.region_map)
        floor = min_ratio
        adjusted = {r: max(floor, norm_ratios[r]) for r in self.region_map}
        total_adj = sum(adjusted.values())
        final_ratios = {r: adjusted[r] / total_adj for r in self.region_map}

        # 4. 写回配额
        for r in self.region_map:
            self.region_allocation[r] = final_ratios[r] * self.total_energy_budget

        self.usage_history.append(region_activity)
        return dict(self.region_allocation)

    def get_region_energy(self, region: str) -> float:
        return self.region_allocation.get(region, 0.0)

    # ============================================================
    #  功能二: 离子稳态 — K+ 清除 & 阈值动态调制
    # ============================================================
    def accumulate_potassium(self, unit_activity: Any,
                             k_release: float = 0.05) -> Dict[str, Any]:
        """
        神经元活动 → 释放 K+ → 细胞外 K+ 上升 → 阈值上调 (保护过度兴奋)

        星形胶质通过 Kir4.1 通道清除 K+, 每步部分回收。
        Args:
            unit_activity: 每个单元的活动量
            k_release: 每单位活动释放的 K+ 量
        Returns:
            当前 K+ 分布 & 阈值调制因子
        """
        if not NP_AVAILABLE:
            return {"k_mean": 0.0, "threshold_mean": 1.0}

        act = np.asarray(unit_activity, dtype=np.float32).ravel()
        if len(act) < self.num_units:
            padded = np.zeros(self.num_units, dtype=np.float32)
            padded[:len(act)] = act
            act = padded
        else:
            act = act[:self.num_units]

        # K+ 释放 + 部分清除 (每步清除 30%)
        self.extracellular_k = (self.extracellular_k + act * k_release) * 0.7
        self.extracellular_k = np.clip(self.extracellular_k, 0.0, 1.0)

        # 阈值调制: 高 K+ → 阈值升高 (防止癫痫样放电) / 低 K+ → 阈值略降
        # threshold_mod ∈ [0.7, 1.5]
        self.threshold_modulation = 1.0 + self.ionic_gain * (self.extracellular_k - 0.25) * 4.0
        self.threshold_modulation = np.clip(self.threshold_modulation, 0.7, 1.5)

        return {
            "k_mean": float(np.mean(self.extracellular_k)),
            "k_max": float(np.max(self.extracellular_k)),
            "threshold_mean": float(np.mean(self.threshold_modulation)),
            "threshold_std": float(np.std(self.threshold_modulation)),
            "units_above_1_2": int(np.sum(self.threshold_modulation > 1.2)),
        }

    def get_threshold_modulation(self, unit_idx: Optional[int] = None) -> Any:
        """获取指定单元或全部单元的阈值调制因子"""
        if not NP_AVAILABLE:
            return 1.0
        if unit_idx is None:
            return self.threshold_modulation.copy()
        if 0 <= unit_idx < self.num_units:
            return float(self.threshold_modulation[unit_idx])
        return 1.0

    # ============================================================
    #  功能三: 突触支持 — 记录使用频率 & 标记"重要突触"
    # ============================================================
    def record_synapse_activity(self,
                                synapses: List[Tuple[int, int, int]]) -> int:
        """
        记录突触使用, 累计使用计数并标记重要突触。

        Args:
            synapses: [(pre_idx, post_idx, count), ...]
        Returns:
            本次新增标记为重要的突触数
        """
        newly_marked = 0
        # 先整体衰减旧计数 (模拟使用痕迹淡化)
        self.synapse_usage = {
            k: int(v * self.usage_decay_rate)
            for k, v in self.synapse_usage.items()
            if int(v * self.usage_decay_rate) > 0
        }

        for (pre, post, cnt) in synapses:
            key = (int(pre), int(post))
            self.synapse_usage[key] = self.synapse_usage.get(key, 0) + int(cnt)
            count_now = self.synapse_usage[key]
            if count_now >= self.importance_threshold and key not in self.important_synapses:
                self.important_synapses.add(key)
                newly_marked += 1

        return newly_marked

    def is_important_synapse(self, pre: int, post: int) -> bool:
        """查询某突触是否被星形胶质标记为重要 (免于修剪)"""
        return (int(pre), int(post)) in self.important_synapses

    def get_important_synapse_count(self) -> int:
        return len(self.important_synapses)

    def get_top_synapses(self, top_n: int = 20) -> List[Tuple[Tuple[int, int], int]]:
        sorted_items = sorted(
            self.synapse_usage.items(), key=lambda kv: kv[1], reverse=True
        )
        return sorted_items[:top_n]

    # ============================================================
    #  总 tick: 每步调用 → 三个子功能串联
    # ============================================================
    def tick_with_inputs(self,
                         activity_vector: Any = None,
                         unit_activity: Any = None,
                         synapses: Optional[List[Tuple[int, int, int]]] = None,
                         do_calcium_wave: bool = True) -> Dict[str, Any]:
        """
        星形胶质完整 tick 流程 (集成到 BFO)。

        顺序:
          [1] 离子稳态: 处理 K+ 累积 → 计算阈值调制
          [2] 代谢调节: 根据活动度分配能量
          [3] 突触支持: 记录突触活动 + 标记重要
          [4] 钙波传播: 胶质细胞间通信
        """
        self.step_count += 1

        # 0. 输入默认值
        if NP_AVAILABLE:
            if activity_vector is None:
                activity_vector = np.zeros(self.num_units, dtype=np.float32)
            if unit_activity is None:
                unit_activity = np.zeros(self.num_units, dtype=np.float32)

        # 1. 离子稳态
        ionic_stats = self.accumulate_potassium(unit_activity)

        # 2. 代谢调节
        energy_alloc = self.allocate_energy(activity_vector)

        # 3. 突触支持
        syn_new_important = 0
        if synapses:
            syn_new_important = self.record_synapse_activity(synapses)

        # 4. 基础: 钙衰减 + 钙波
        self.decay()
        wave_stats = {}
        if do_calcium_wave:
            # 活动单元 → 刺激钙浓度 → 传播
            if NP_AVAILABLE:
                act = np.asarray(activity_vector, dtype=np.float32).ravel()
                if len(act) >= self.num_units:
                    act = act[:self.num_units]
                else:
                    padded = np.zeros(self.num_units, dtype=np.float32)
                    padded[:len(act)] = act
                    act = padded
                hotspots = np.where(act > np.percentile(act, 80))[0].tolist()
                if hotspots:
                    self.stimulate(unit_indices=hotspots[:10], amount=0.12)
            wave_stats = self.propagate_calcium_wave(spread=2, factor=0.5)

        base_state = self._update_activation_state()

        return {
            **base_state,
            "ionic": ionic_stats,
            "energy_allocation": energy_alloc,
            "synapses": {
                "newly_marked_important": syn_new_important,
                "total_important": self.get_important_synapse_count(),
                "tracked_synapse_count": len(self.synapse_usage),
            },
            "calcium_wave": wave_stats,
        }


# ════════════════════════════════════════════════════════════════
# 3. Microglia — 小胶质细胞 (Phase 2 完整实现)
# ════════════════════════════════════════════════════════════════

class Microglia(GlialCell):
    """
    小胶质细胞 — 脑内免疫细胞 + 突触修剪 (Phase 2 实现)

    核心功能:
      1. 免疫监视: 检测异常高频发放 (类似癫痫放电) → 隔离/修剪
      2. 突触修剪: 主动识别弱权重突触 (|w| < threshold) → 标记/清除
      3. 睡眠清理: 模拟睡眠期突触整体缩小 (~20%), 防止饱和

    接线方式:
      - BrainFluidOrchestrator.tick() → 调用 tick_with_inputs() 进行异常检测
      - NeuronLifecycleManager → 被调用执行具体修剪 (本类作为决策层)
      - Astrocyte → 查询重要突触, 保护其免于修剪
    """

    def __init__(self, num_units: int = 64,
                 prune_threshold: float = 0.01,
                 sleep_shrink_ratio: float = 0.2):
        super().__init__(cell_id="Microglia", num_units=num_units)
        self.prune_threshold = prune_threshold
        self.sleep_shrink_ratio = sleep_shrink_ratio

        # 异常检测记录
        self.anomaly_log: deque = deque(maxlen=100)
        # 修剪历史
        self.prune_history: deque = deque(maxlen=100)
        
        # 修剪计数器
        self.total_pruned: int = 0
        self.total_dormant: int = 0

    # ------------------------------------------------------------------
    # 免疫监视: 检测异常激活模式
    # ------------------------------------------------------------------
    def detect_anomaly(self, firing_rates: Any,
                       z_threshold: float = 3.0) -> Dict[str, Any]:
        """
        检测异常激活模式 (类似小胶质监测病理性放电)。

        判定: 某单元发放率 z-score > z_threshold 且持续 → 标记异常
        """
        if not NP_AVAILABLE:
            return {"anomalies": [], "count": 0}

        rates = np.asarray(firing_rates, dtype=np.float32).ravel()
        if rates.size < 8:
            return {"anomalies": [], "count": 0}

        mean_r = float(np.mean(rates))
        std_r = float(np.std(rates)) + 1e-8
        z = (rates - mean_r) / std_r
        anomalies = [(int(i), float(rates[i]), float(z[i]))
                     for i in np.where(np.abs(z) > z_threshold)[0]]

        if anomalies:
            self.anomaly_log.append({"step": self.step_count, "anomalies": anomalies})

        # 刺激小胶质钙浓度 → 活化态 (吞噬模式)
        if anomalies:
            indices = [a[0] for a in anomalies[:20]]
            self.stimulate(unit_indices=indices, amount=0.2)

        return {
            "count": len(anomalies),
            "anomalies": anomalies[:10],
            "mean": round(mean_r, 4),
            "std": round(std_r, 4),
        }

    def should_prune(self, weight_value: float, dormant_steps: int,
                     pre: int, post: int,
                     astrocyte: Optional[Astrocyte] = None) -> bool:
        """
        综合判断某突触是否应该被修剪。

        若星形胶质标记此突触为"重要" → 不修剪 (保护机制)
        """
        if astrocyte is not None and astrocyte.is_important_synapse(pre, post):
            return False
        if abs(weight_value) < self.prune_threshold and dormant_steps >= 10:
            return True
        return False

    # ------------------------------------------------------------------
    # 突触修剪执行: 调用 NeuronLifecycleManager 的能力
    # ------------------------------------------------------------------
    def prune_synapses(self, lifecycle_manager=None, 
                       weight_tensor=None, 
                       current_step: int = 0) -> Dict[str, Any]:
        """
        执行主动突触修剪。

        Args:
            lifecycle_manager: NeuronLifecycleManager 实例
            weight_tensor: 需要修剪的权重张量 (可选, 如果不用 lifecycle_manager)
            current_step: 当前训练步数
        
        Returns:
            修剪统计
        """
        if lifecycle_manager is not None and hasattr(lifecycle_manager, 'prune_weight_tensor'):
            # 使用生命周期管理器的修剪功能
            if weight_tensor is not None:
                stats = lifecycle_manager.prune_weight_tensor(
                    weight_tensor, 
                    threshold=self.prune_threshold,
                    dormant_steps=5,  # 5步宽限期
                    current_step=current_step
                )
                self.total_pruned += stats.get('pruned', 0)
                self.total_dormant += stats.get('dormant', 0)
                self.prune_history.append({"step": current_step, **stats})
                return stats
            else:
                # 调用无参数修剪 (如果管理器支持)
                pruned_count = lifecycle_manager.prune_weak_synapses(
                    pruning_ratio=0.1  # 修剪最弱的 10%
                )
                self.total_pruned += pruned_count
                self.prune_history.append({"step": current_step, "pruned": pruned_count})
                return {"pruned": pruned_count}
        else:
            # 桩实现: 返回空统计
            return {"pruned": 0, "reason": "lifecycle_manager not available"}

    # ------------------------------------------------------------------
    # 睡眠期清理
    # ------------------------------------------------------------------
    def trigger_sleep_consolidation(self, nn_model=None) -> Dict[str, Any]:
        """
        触发睡眠期突触整体缩小 (生物学: 睡眠时突触缩小 ~20%)。

        Args:
            nn_model: nn.Module, 需要进行权重缩减的模型
        
        Returns:
            清理统计
        """
        self.step_count += 1
        # 小胶质切换到清理模式: 钙浓度升高
        if NP_AVAILABLE:
            self.calcium = np.clip(self.calcium + 0.3, 0.0, 1.0)
        
        if nn_model is not None and TORCH_AVAILABLE and isinstance(nn_model, nn.Module):
            # 直接在模型上执行睡眠清理 (利用 NeuronLifecycleManager 的逻辑)
            # 为了不直接依赖 NeuronLifecycleManager, 我们在这里实现基本的缩减逻辑
            layers_processed = 0
            total_params = 0
            total_shrink = 0.0
            
            for name, param in nn_model.named_parameters():
                if 'weight' not in name or param.dim() < 2:
                    continue
                if 'norm' in name.lower() or 'embed' in name.lower():
                    continue
                
                w = param.data
                abs_w = w.abs()
                max_w = abs_w.max().clamp(min=1e-8)
                relative = abs_w / max_w
                adaptive_shrink = self.sleep_shrink_ratio * (1.5 - relative * 1.0)
                w *= (1.0 - adaptive_shrink)
                
                layers_processed += 1
                total_params += w.numel()
                total_shrink += float(adaptive_shrink.mean().item())
            
            avg_shrink = total_shrink / max(layers_processed, 1)
            return {
                "shrink_ratio": self.sleep_shrink_ratio,
                "layers_processed": layers_processed,
                "total_params": total_params,
                "avg_shrink": avg_shrink,
            }
        else:
            return {
                "shrink_ratio": self.sleep_shrink_ratio,
                "layers_processed": 0,
                "reason": "nn_model not available or not a valid nn.Module"
            }

    # ------------------------------------------------------------------
    # 完整 tick: 每步调用 (集成到 BFO)
    # ------------------------------------------------------------------
    def tick_with_inputs(self,
                         firing_rates: Any = None,
                         weight_tensor: Any = None,
                         lifecycle_manager: Any = None,
                         astrocyte: Optional[Astrocyte] = None,
                         nn_model: Any = None,
                         force_sleep: bool = False) -> Dict[str, Any]:
        """
        小胶质完整 tick 流程。

        Args:
            firing_rates: 每个单元的发放率 (用于异常检测)
            weight_tensor: 需要修剪的权重张量
            lifecycle_manager: NeuronLifecycleManager 实例
            astrocyte: Astrocyte 实例 (用于查询重要突触保护)
            nn_model: nn.Module 实例 (用于睡眠清理时的权重缩减)
            force_sleep: 是否强制触发睡眠清理
        
        Returns:
            本次 tick 的统计信息
        """
        self.step_count += 1

        # 1. 异常检测
        anomaly_stats = self.detect_anomaly(firing_rates)

        # 2. 主动修剪 (如果有异常或定期)
        prune_stats = {"pruned": 0}
        should_prune_now = anomaly_stats.get("count", 0) > 0 or (self.step_count % 100 == 0)
        
        if should_prune_now and weight_tensor is not None:
            prune_stats = self.prune_synapses(
                lifecycle_manager=lifecycle_manager,
                weight_tensor=weight_tensor,
                current_step=self.step_count
            )

        # 3. 睡眠清理 (每 500 步或强制)
        sleep_stats = {}
        if force_sleep or (self.step_count > 0 and self.step_count % 500 == 0):
            sleep_stats = self.trigger_sleep_consolidation(nn_model=nn_model)

        # 4. 基础: 钙衰减
        self.decay()
        base_state = self._update_activation_state()

        return {
            **base_state,
            "anomaly": anomaly_stats,
            "prune": prune_stats,
            "sleep": sleep_stats,
            "total_pruned": self.total_pruned,
        }


# ════════════════════════════════════════════════════════════════
# 4. Oligodendrocyte — 少突胶质细胞 (Phase 3 完整实现)


# [P168] 少突胶质细胞已拆分到单独文件。
# [2026-10-04 修复] 不再在此顶层 import Oligodendrocyte —— 该符号仅作 re-export 给 __init__，
# 却与 oligodendrocyte.py 的顶层 `from .cells import GlialCell` 形成 cells<->oligodendrocyte 循环导入
# （当前仅因 GlialCell 定义早于本行才碰巧通过，脆弱）。Oligodendrocyte 改由 glia/__init__.py
# 从 .oligodendrocyte 直接导入。
