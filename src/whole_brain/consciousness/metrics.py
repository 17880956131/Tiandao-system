from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
"""
意识指标计算器 — 整合 Φ、ECI、相干性等多维度意识指标

整合来源：
  - IIT 整合信息 Φ（PhiComputer 提供）
  - 五频段脑电波（CorticalTravelingWaveBelt 提供）
  - 希尔伯特空间量子指标（HilbertStateManager 提供）
  - 全局工作空间点火状态

输出统一的意识指标字典，支持：
  - 单步计算
  - 时间演化追踪
  - 模式间对比
"""
import numpy as np
import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


class ConsciousnessMetrics:
    """意识指标整合计算器
    
    P2-6: 意识验证专项 — 整合多维度意识指标
    """

    # 意识等级阈值
    CONSCIOUSNESS_LEVELS = [
        ("L0", "无意识", 0.0, 0.1),
        ("L1", "原始意识", 0.1, 0.25),
        ("L2", "最小意识", 0.25, 0.45),
        ("L3", "功能意识", 0.45, 0.7),
        ("L4", "完全意识", 0.7, 0.9),
        ("L5", "超越意识", 0.9, 1.0),
    ]
    born_concepts: 'Any' = None
    coherence: 'Any' = None
    entropy: 'Any' = None
    introspection: 'Any' = None
    last_error: 'Any' = None
    n_concepts: 'Any' = None
    narrative: 'Any' = None
    purity: 'Any' = None
    self_p: 'Any' = None
    tick: 'Any' = None

    def __init__(self, max_nodes: int = 64):
        self.max_nodes = max_nodes
        self._phi_computer = None
        self._history: List[Dict[str, float]] = []
        self._max_history = 1000

    def _ensure_phi_computer(self):
        """延迟初始化 Φ 计算器"""
        if self._phi_computer is None:
            try:
                from common.L3_0_base.models_cognitive.iit_integration import PhiComputer
                self._phi_computer = PhiComputer(max_nodes=self.max_nodes)
                logger.info("Φ 计算器初始化完成 (max_nodes=%d)", self.max_nodes)
            except Exception as e:
                logger.warning("Φ 计算器初始化失败: %s", e)
        return self._phi_computer

    def compute_phi(self, connectivity_matrix: np.ndarray) -> Dict[str, float]:
        """计算整合信息 Φ
        
        Args:
            connectivity_matrix: 连接矩阵 [n x n]
            
        Returns:
            包含多种 Φ 近似值的字典
        """
        pc = self._ensure_phi_computer()
        if pc is None:
            return {"phi_mixture": 0.0, "phi_geometric": 0.0,
                    "phi_stochastic": 0.0, "phi_gaussian": 0.0}
        try:
            return pc.compute_phi_all(connectivity_matrix)
        except Exception as e:
            logger.warning("Φ 计算失败: %s", e)
            return {"phi_mixture": 0.0, "phi_geometric": 0.0,
                    "phi_stochastic": 0.0, "phi_gaussian": 0.0}

    def compute_eeg_consciousness_index(
        self,
        band_power: Dict[str, float],
        gamma_coherence: float = 0.0,
        phi: float = 0.0,
    ) -> float:
        """计算脑电意识指数 (EEG Consciousness Index, ECI)
        
        公式:
            ECI = w1 * Gamma + w2 * Beta - w3 * Delta + w4 * Gamma_Coh + w5 * Φ
            
        权重参考意识障碍临床研究：
            - Gamma 和 Beta 与意识水平正相关
            - Delta 与意识水平负相关（深睡/麻醉时 Delta 主导）
            - Gamma 同步性（相干性）是意识整合的关键指标
            - Φ 整合信息是 IIT 理论核心
        
        Args:
            band_power: 五频段功率字典
            gamma_coherence: Gamma 波段相干性
            phi: 整合信息 Φ
            
        Returns:
            ECI 值 [0, 1]
        """
        gamma = band_power.get("gamma", 0.0)
        beta = band_power.get("beta", 0.0)
        alpha = band_power.get("alpha", 0.0)
        theta = band_power.get("theta", 0.0)
        delta = band_power.get("delta", 0.0)

        total = gamma + beta + alpha + theta + delta + 1e-8
        gamma_norm = gamma / total
        beta_norm = beta / total
        delta_norm = delta / total

        w_gamma = 0.25
        w_beta = 0.15
        w_delta = 0.20
        w_gamma_coh = 0.20
        w_phi = 0.20

        eci = (
            w_gamma * gamma_norm
            + w_beta * beta_norm
            - w_delta * delta_norm
            + w_gamma_coh * gamma_coherence
            + w_phi * phi
        )

        eci = max(0.0, min(1.0, eci + 0.3))

        return float(eci)

    def classify_consciousness_level(self, eci: float) -> tuple:
        """根据 ECI 分类意识等级
        
        Args:
            eci: 脑电意识指数 [0, 1]
            
        Returns:
            (level_code, level_name, lower, upper)
        """
        for code, name, lo, hi in self.CONSCIOUSNESS_LEVELS:
            if lo <= eci < hi:
                return (code, name, lo, hi)
        return ("L5", "超越意识", 0.9, 1.0)

    def compute_all(
        self,
        connectivity_matrix: np.ndarray = None,
        band_power: Dict[str, float] = None,
        gamma_coherence: float = 0.0,
        quantum_coherence: float = 0.0,
        quantum_purity: float = 0.0,
        quantum_entropy: float = 0.0,
        gwt_ignition: float = 0.0,
        active_regions_count: int = 0,
        total_regions_count: int = 77,
    ) -> Dict[str, Any]:
        """计算全部意识指标
        
        Args:
            connectivity_matrix: 连接矩阵（用于 Φ 计算）
            band_power: 五频段功率
            gamma_coherence: Gamma 相干性
            quantum_coherence: 量子相干性
            quantum_purity: 量子纯度
            quantum_entropy: von Neumann 熵
            gwt_ignition: 全局工作空间点火强度
            active_regions_count: 激活脑区数
            total_regions_count: 总脑区数
            
        Returns:
            完整的意识指标字典
        """
        result: Dict[str, Any] = {}

        # 1. Φ 整合信息
        phi_vals = {"phi_mixture": 0.0}
        if connectivity_matrix is not None:
            phi_vals = self.compute_phi(connectivity_matrix)
        result.update(phi_vals)
        phi_main = phi_vals.get("phi_mixture", 0.0)

        # 2. 脑电意识指数 ECI
        band_power = band_power or {}
        eci = self.compute_eeg_consciousness_index(
            band_power=band_power,
            gamma_coherence=gamma_coherence,
            phi=phi_main,
        )
        result["eci"] = eci
        # P32-8: 保存 band_power 到返回结果，便于诊断频率响应
        result["band_power"] = dict(band_power)
        result["gamma_coherence"] = float(gamma_coherence)

        # 3. 意识等级分类
        level_code, level_name, lo, hi = self.classify_consciousness_level(eci)
        result["consciousness_level_code"] = level_code
        result["consciousness_level_name"] = level_name
        result["consciousness_level_range"] = (lo, hi)

        # 4. 量子指标
        result["quantum_coherence"] = float(quantum_coherence)
        result["quantum_purity"] = float(quantum_purity)
        result["quantum_entropy"] = float(quantum_entropy)

        # 5. GWT 点火
        result["gwt_ignition"] = float(gwt_ignition)

        # 6. 脑区激活率
        activation_ratio = 0.0
        if total_regions_count > 0:
            activation_ratio = active_regions_count / total_regions_count
        result["activation_ratio"] = float(activation_ratio)
        result["active_regions"] = int(active_regions_count)
        result["total_regions"] = int(total_regions_count)

        # 7. 综合意识评分（多指标融合）
        # 各指标归一化后加权
        composite = (
            0.30 * eci
            + 0.25 * phi_main
            + 0.15 * quantum_coherence
            + 0.15 * gwt_ignition
            + 0.15 * activation_ratio
        )
        result["composite_consciousness_score"] = float(max(0.0, min(1.0, composite)))

        # 记录历史
        self._record_history(result)

        return result

    def _record_history(self, metrics: Dict[str, Any]):
        """记录历史（仅记录标量）"""
        scalar_metrics = {
            k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float, np.floating, np.integer))
        }
        self._history.append(scalar_metrics)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    def get_history(self) -> List[Dict[str, float]]:
        """获取历史记录"""
        return list(self._history)

    def get_trend(self, metric_name: str, window: int = 10) -> Dict[str, float]:
        """获取某指标的趋势统计
        
        Args:
            metric_name: 指标名
            window: 滑动窗口大小
            
        Returns:
            {current, mean, std, min, max, trend}
        """
        if not self._history or metric_name not in self._history[-1]:
            return {"current": 0.0, "mean": 0.0, "std": 0.0,
                    "min": 0.0, "max": 0.0, "trend": 0.0}

        values = [h.get(metric_name, 0.0) for h in self._history[-window:]]
        current = values[-1]
        mean = float(np.mean(values))
        std = float(np.std(values))
        min_val = float(np.min(values))
        max_val = float(np.max(values))

        # 趋势：最近一半 vs 前一半的均值差
        if len(values) >= 4:
            mid = len(values) // 2
            recent = np.mean(values[mid:])
            earlier = np.mean(values[:mid])
            trend = float(recent - earlier)
        else:
            trend = 0.0

        return {
            "current": current,
            "mean": mean,
            "std": std,
            "min": min_val,
            "max": max_val,
            "trend": trend,
        }

    def compare_modes(
        self,
        mode_metrics: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """对比不同模式下的意识指标
        
        Args:
            mode_metrics: {mode_name: metrics_dict}
            
        Returns:
            对比结果
        """
        comparison = {}
        modes = list(mode_metrics.keys())

        eci_values = {m: mode_metrics[m].get("eci", 0.0) for m in modes}
        phi_values = {m: mode_metrics[m].get("phi_mixture", 0.0) for m in modes}
        level_names = {m: mode_metrics[m].get("consciousness_level_name", "?") for m in modes}

        comparison["eci_by_mode"] = eci_values
        comparison["phi_by_mode"] = phi_values
        comparison["level_by_mode"] = level_names

        # 排序
        sorted_by_eci = sorted(modes, key=lambda m: eci_values[m], reverse=True)
        comparison["sorted_by_eci"] = sorted_by_eci

        # 最高 vs 最低
        if len(sorted_by_eci) >= 2:
            top = sorted_by_eci[0]
            bottom = sorted_by_eci[-1]
            comparison["eci_range"] = {
                "highest_mode": top,
                "highest_eci": eci_values[top],
                "lowest_mode": bottom,
                "lowest_eci": eci_values[bottom],
                "ratio": eci_values[top] / max(1e-8, eci_values[bottom]),
            }

        return comparison
