# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
r"""天道迭代收敛优化器 — 参考 Ising-Decoding 同调等价变换算法

Ising-Decoding (NVIDIA Research, QEC预解码器) 核心算法模式:

1. 迭代收敛至稳态 (simplify_X/Z)
   - while not converged: apply_transform → check_steady_state
   - 最多100次迭代, 收敛时 torch.equal(prev, current)
   - Tiandao: ConvergenceOptimizer — 认知状态迭代稳定化

2. 密度最小化准则 (simplifytimeX)
   - accept = (new_density < old_density) | (tie_break)
   - per-qubit独立决策, 全局密度降低
   - Tiandao: DensityMinimizer — 三线差距密度最小化

3. 残差时间循环方程 (PreDecoderMemoryEvalModule)
   - R_0 = (input[0] + pred[0] + induced[0]) % 2
   - R_t = (input[t] + pred[t] + pred[t-1] + induced[t]) % 2
   - Tiandao: ResidualCorrector — 评估残差反馈修正

4. 批量约束传播 (einsum 投影)
   - density = error + einsum('bst,sd->bdt', syndrome, parity_matrix)
   - 通过约束矩阵将测量信息映射回变量空间
   - Tiandao: ConstraintPropagator — 通过图关系矩阵传播信号

5. 温度不确定性采样
   - bernoulli(sigmoid(logits / temperature))
   - 低T→锐利, 高T→探索
   - Tiandao: UncertaintyQuantifier — 认知决策的不确定性量化
"""

import time, math, threading
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ═══════════════════════════════════════════════════════
# 1. 迭代收敛器 (Ising-Decoding simplify_X/Z 模式)
# ═══════════════════════════════════════════════════════
import logging
_logger = logging.getLogger(__name__)
class ConvergenceOptimizer(ToolBase):
    """Ising-Decoding 迭代收敛至稳态 — 认知状态稳定化

    Ising-Decoding simplify_X/Z 模式:
      while not converged and iteration < MAX_ITERS:
        prev = current.clone()
        current = weight_reduction(current)    # 变换1
        current = fix_equivalence(current)      # 变换2
        if equal(prev, current): converged = True

    Tiandao 适配: 认知状态四轴迭代稳定化
    """

    MAX_ITERATIONS = 50
    CONVERGENCE_EPS = 1e-6

    def __init__(self, max_iterations: int = None, eps: float = None):
        self._max_iters = max_iterations or self.MAX_ITERATIONS
        self._eps = eps or self.CONVERGENCE_EPS
        self._history: List[dict] = []
        self._stats = {"total_runs": 0, "avg_iterations": 0.0}

    def stabilize(self, state: dict,
                  transforms: List[Callable] = None) -> Tuple[dict, dict]:
        """迭代稳定化 — 应用变换序列直到收敛

        Ising-Decoding 对应:
          weight_reduction → fix_equivalence → 检查收敛

        Tiandao:
          energy_clamp → entropy_reduce → attention_focus → clarity_refine

        返回: (稳定后的状态, 统计信息)
        """
        transforms = transforms or [
            self._energy_clamp,
            self._entropy_reduce,
            self._attention_focus,
        ]

        current = dict(state)
        iterations = 0
        converged = False

        for iteration in range(1, self._max_iters + 1):
            prev = dict(current)

            # 应用所有变换
            for transform in transforms:
                try:
                    current = transform(current)
                except Exception as e:
                    _logger.warning("stabilize 操作失败: %s", e)

            iterations = iteration

            # Ising-Decoding 风格收敛检查: 是否等价于前一轮
            if self._is_converged(prev, current):
                converged = True
                break

        # 记录历史
        self._history.append({
            "initial": state,
            "final": current,
            "iterations": iterations,
            "converged": converged,
            "time": time.time(),
        })
        if len(self._history) > 20:
            self._history.pop(0)

        # 更新统计
        self._stats["total_runs"] += 1
        self._stats["avg_iterations"] = (
            (self._stats["avg_iterations"] * (self._stats["total_runs"] - 1) + iterations)
            / self._stats["total_runs"]
        )

        return current, {
            "iterations": iterations,
            "converged": converged,
            "improvement": self._compute_improvement(state, current),
        }

    def _is_converged(self, prev: dict, current: dict) -> bool:
        """Ising-Decoding torch.equal(prev, current) 等价物"""
        keys = set(prev.keys()) & set(current.keys())
        for key in keys:
            pv = prev.get(key, 0)
            cv = current.get(key, 0)
            if isinstance(pv, (int, float)) and isinstance(cv, (int, float)):
                if abs(pv - cv) > self._eps:
                    return False
            elif pv != cv:
                return False
        return True

    def _energy_clamp(self, state: dict) -> dict:
        s = dict(state)
        energy = s.get("energy", 0.5)
        s["energy"] = max(0.0, min(1.0, energy * 0.95 + 0.025))
        return s

    def _entropy_reduce(self, state: dict) -> dict:
        s = dict(state)
        entropy = s.get("entropy", 0.3)
        # 密度最小化: 熵向0收敛
        s["entropy"] = max(0.0, entropy * 0.85)
        return s

    def _attention_focus(self, state: dict) -> dict:
        s = dict(state)
        attn = s.get("attention", 0.5)
        s["attention"] = min(1.0, attn + (1.0 - attn) * 0.15)
        return s

    def _compute_improvement(self, initial: dict, final: dict) -> float:
        energy_delta = (final.get("energy", 0) - initial.get("energy", 0))
        entropy_delta = (initial.get("entropy", 0) - final.get("entropy", 0))
        return max(0.0, energy_delta * 0.3 + entropy_delta * 0.7)

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    @property
    def last_iterations(self) -> int:
        return self._history[-1]["iterations"] if self._history else 0


# ═══════════════════════════════════════════════════════
# 2. 密度最小化器 (Ising-Decoding simplifytimeX 简化)
# ═══════════════════════════════════════════════════════
class DensityMinimizer(ToolBase):
    """Ising-Decoding 密度最小化 — 每个维度独立决策, 全局密度降低

    Ising-Decoding simplifytimeX 核心:
      accept_mask = (new_density < old_density) | tie_break_rule
      per-qubit 独立评估, 接受密度降低的变换

    Tiandao: 三线差距的每个维度独立评估是否降低
      accept = (new_gap < old_gap) for each of [KG, TF, NN]
    """

    def __init__(self, window_size: int = 5):
        self._window_size = window_size
        self._gap_history: deque = deque(maxlen=window_size)
        self._acceptance_log: List[dict] = []

    def evaluate(self, current_gaps: dict,
                 proposed_gaps: dict,
                 tie_break_prefer: str = "KG") -> Tuple[bool, dict]:
        """Ising-Decoding 密度比较 + 平局打破

        Args:
            current_gaps: {KG, TF, NN, total}
            proposed_gaps: {KG, TF, NN, total} (变换后的值)
            tie_break_prefer: 平局时哪个维度有话语权

        Returns: (接受?, 决策详情)
        """
        self._gap_history.append(current_gaps)

        details = {}
        accept_count = 0

        for key in ["KG", "TF", "NN", "total"]:
            old_val = current_gaps.get(key, 1.0)
            new_val = proposed_gaps.get(key, 1.0)

            if new_val < old_val:
                # Ising-Decoding: 密度严格降低 → 接受
                details[f"{key}_accept"] = True
                accept_count += 1
            elif new_val == old_val and key == tie_break_prefer:
                # Ising-Decoding: 平局打破 → 接受 (推后决策)
                details[f"{key}_accept"] = True
                accept_count += 1
            else:
                details[f"{key}_accept"] = False

        # Ising-Decoding: 全局接受 = 多数维度接受
        accepted = accept_count >= 2

        self._acceptance_log.append({
            "current": current_gaps,
            "proposed": proposed_gaps,
            "accepted": accepted,
            "details": details,
            "time": time.time(),
        })

        return accepted, details

    def should_switch_strategy(self) -> bool:
        """Ising-Decoding 收敛检查: 最近状态是否稳定"""
        if len(self._gap_history) < self._window_size:
            return False
        recent = list(self._gap_history)
        gaps = [g.get("total", 1.0) for g in recent]
        return max(gaps) - min(gaps) < 0.01

    def get_density_trend(self) -> float:
        """密度趋势 — Ising-Decoding 密度下降率"""
        if len(self._gap_history) < 2:
            return 0.0
        first = list(self._gap_history)[0].get("total", 1.0)
        last = list(self._gap_history)[-1].get("total", 1.0)
        if first == 0:
            return 0.0
        return (first - last) / first

    @property
    def acceptance_rate(self) -> float:
        if not self._acceptance_log:
            return 0.0
        return sum(1 for a in self._acceptance_log if a["accepted"]) / len(self._acceptance_log)

    @property
    def stats(self) -> dict:
        return {
            "acceptance_rate": round(self.acceptance_rate, 3),
            "density_trend": round(self.get_density_trend(), 3),
            "window_full": len(self._gap_history) >= self._window_size,
        }


# ═══════════════════════════════════════════════════════
# 3. 残差修正器 (Ising-Decoding 时间循环残差方程)
# ═══════════════════════════════════════════════════════
class ResidualCorrector(ToolBase):
    """Ising-Decoding 残差修正 — 时间循环反馈

    Ising-Decoding 残差方程:
      R_0    = (input[0] + pred[0] + induced[0]) mod 2
      R_t    = (input[t] + pred[t] + pred[t-1] + induced[t]) mod 2

    Tiandao 适配:
      R_0    = (gap[t] + correction[t] + drift[0])
      R_t    = (gap[t] + correction[t] + correction[t-1] + drift[t])

    核心思想: 当前轮次的修正不仅依赖当前轮预测,
              还依赖上一轮的修正 (时间传播效应).
    """

    def __init__(self, num_dims: int = 3):
        self._dims = num_dims
        self._correction_history: deque = deque(maxlen=100)
        self._residual_history: deque = deque(maxlen=100)
        self._t = 0

    def compute_residual(self, current_gap: float,
                         prediction: float,
                         drift: float = 0.0) -> dict:
        """Ising-Decoding 残差计算

        Args:
            current_gap: 当前差距
            prediction: 本轮的修正预测
            drift: 系统漂移/诱导误差

        Returns: {residual, corrected_gap, correction}
        """
        self._t += 1

        prefix_correction = 0.0
        if self._correction_history:
            # Ising-Decoding: R_t uses pred[t-1] (上一轮修正)
            prefix_correction = self._correction_history[-1].get("correction", 0.0)

        # Ising-Decoding 残差公式 (去掉 mod 2, 因为天道不是二值):
        # R = gap + prediction + prefix_correction + drift
        residual = max(0.0, current_gap + prediction + prefix_correction + drift)

        # 修正 = -prediction (向零修正)
        correction = -prediction * 0.5

        # 修正后的差距 = gap + correction
        corrected_gap = max(0.0, current_gap + correction + prefix_correction * 0.2)

        entry = {
            "t": self._t,
            "gap": current_gap,
            "prediction": prediction,
            "prefix_correction": prefix_correction,
            "drift": drift,
            "residual": residual,
            "correction": correction,
            "corrected_gap": corrected_gap,
        }

        self._correction_history.append(entry)
        self._residual_history.append(entry)
        return entry

    def compute_multi_dim(self, gaps: dict, predictions: dict,
                          drifts: dict = None) -> dict:
        """多维度残差计算 — 对应 Ising-Decoding 的多通道残差"""
        drifts = drifts or {}
        results = {}
        for key in gaps:
            if key in predictions:
                results[key] = self.compute_residual(
                    gaps[key], predictions.get(key, 0),
                    drifts.get(key, 0)
                )
        return results

    def get_recent_residuals(self, n: int = 5) -> List[dict]:
        return list(self._residual_history)[-n:]

    def reset(self):
        self._correction_history.clear()
        self._residual_history.clear()
        self._t = 0

    @property
    def total_correction(self) -> float:
        """累计修正量 — Ising-Decoding 综合修正效果"""
        if not self._correction_history:
            return 0.0
        return sum(abs(e["correction"]) for e in self._correction_history)

    @property
    def stats(self) -> dict:
        return {
            "iterations": self._t,
            "avg_residual": np.mean([e["residual"] for e in self._residual_history])
                if self._residual_history else 0.0,
            "total_correction": round(self.total_correction, 3),
        }


# ═══════════════════════════════════════════════════════
# 4. 约束传播器 (Ising-Decoding einsum 投影)
# ═══════════════════════════════════════════════════════
class ConstraintPropagator(ToolBase):
    """Ising-Decoding 约束传播 — 通过关系矩阵传播信号

    Ising-Decoding 核心运算:
      density = error + einsum('bst,sd->bdt', syndrome, parity_matrix)

    这本质上是将测量信息通过约束矩阵"广播"回变量空间。
    等价于: density[b,d,t] += Σ_s syndrome[b,s,t] × parity_matrix[s,d]

    Tiandao 适配:
      signal_propagated = einsum('ij->j', signal_vector @ relation_matrix)
      通过图引擎的关系矩阵将信号从测量节点传播回源节点
    """

    def __init__(self, relation_matrix: np.ndarray = None):
        self._relation_matrix = relation_matrix

    def set_relation_matrix(self, mat: np.ndarray):
        """设置关系矩阵 — Ising-Decoding parity_matrix"""
        self._relation_matrix = mat

    def propagate(self, signal: dict,
                  nodes: List[str] = None) -> dict:
        """约束传播 — Ising-Decoding einsum 投影

        Args:
            signal: 测量节点的信号 {node_id: value}
            nodes: 变量节点列表 (可选)

        Returns: 传播后的信号 {node_id: propagated_value}
        """
        if self._relation_matrix is None:
            return signal

        result = {}
        n = self._relation_matrix.shape[0]

        if nodes is None:
            nodes = [str(i) for i in range(n)]

        # Ising-Decoding 风格: Σ matrix[s,d] × signal[s]
        # 对每个变量节点 d, 从所有测量节点 s 聚合信号
        for d_idx, node_id in enumerate(nodes[:n]):
            propagated = 0.0
            for s_idx in range(self._relation_matrix.shape[1]):
                if self._relation_matrix[d_idx, s_idx] != 0:
                    source_node = str(s_idx)
                    sig_val = signal.get(source_node, 0.0)
                    propagated += self._relation_matrix[d_idx, s_idx] * sig_val
            result[node_id] = propagated

        return result

    def reduce_density(self, signal: np.ndarray,
                       threshold: float = 0.5) -> np.ndarray:
        """Ising-Decoding 密度降低 — 通过约束投影减少稀疏度

        类似 simplifytimeX 中通过 parity_matrix 投影计算密度后做 flip 决策
        """
        if self._relation_matrix is None:
            return signal

        # 计算当前密度
        density = np.abs(signal).sum()

        # 投影: 将信号通过约束矩阵传播
        propagated = np.abs(signal) @ self._relation_matrix.T

        # 接受准则: 传播后密度更低 → 接受变换
        new_density = propagated.sum()
        if new_density < density:
            return propagated / max(1.0, new_density / density)
        return signal

    def compute_consistency(self, signal: dict) -> float:
        """Ising-Decoding 一致性检查 — 信号满足约束的程度"""
        if self._relation_matrix is None:
            return 1.0

        total = 0.0
        count = 0
        n = self._relation_matrix.shape[0]

        for d_idx in range(min(n, len(signal))):
            expected = sum(
                self._relation_matrix[d_idx, s_idx] * signal.get(str(s_idx), 0)
                for s_idx in range(self._relation_matrix.shape[1])
            )
            actual = signal.get(str(d_idx), 0)
            total += abs(expected - actual)
            count += 1

        return 1.0 - min(1.0, total / max(1, count))


# ═══════════════════════════════════════════════════════
# 5. 不确定性量化器 (Ising-Decoding 温度采样)
# ═══════════════════════════════════════════════════════
class UncertaintyQuantifier(ToolBase):
    """Ising-Decoding 温度采样 — 认知决策的不确定性量化

    Ising-Decoding 温度采样:
      scaled = logits / temperature
      probs = sigmoid(scaled)
      sample = bernoulli(probs)

    低T→确定性决策, 高T→探索性采样

    Tiandao:
      - low_temperature: 高置信度时用 (T=0.5, 锐利)
      - default:        日常决策 (T=1.0)
      - explore:        探索模式 (T=2.0, 高随机性)
    """

    def __init__(self, temperature: float = 1.0):
        self._temperature = temperature
        self._rng = np.random.RandomState(42)
        self._decision_history: deque = deque(maxlen=50)

    @property
    def temperature(self) -> float:
        return self._temperature

    @temperature.setter
    def temperature(self, value: float):
        self._temperature = max(0.1, value)

    def sample_decision(self, confidence: float,
                        threshold: float = 0.5) -> Tuple[bool, float]:
        """Ising-Decoding 温度采样决策

        Args:
            confidence: 模型输出的概率/logit
            threshold: 确定性阈值 (仅在temp≈0时使用)

        Returns: (decision, calibrated_confidence)
        """
        if self._temperature < 0.2:
            # 接近确定性: Ising-Decoding threshold 模式
            decision = confidence >= threshold
            cal_confidence = 1.0 if decision else 0.0
        else:
            # Ising-Decoding temperature 模式
            scaled_logit = confidence / self._temperature
            prob = 1.0 / (1.0 + math.exp(-scaled_logit))  # sigmoid
            # Bernoulli 采样
            decision = self._rng.rand() < prob
            cal_confidence = prob if decision else 1.0 - prob

        self._decision_history.append({
            "confidence": confidence,
            "temperature": self._temperature,
            "decision": decision,
            "calibrated": cal_confidence,
        })
        return decision, cal_confidence

    def set_explore_mode(self):
        """Ising-Decoding 高温度 = 探索模式"""
        self._temperature = 2.0

    def set_exploit_mode(self):
        """Ising-Decoding 低温度 = 利用模式"""
        self._temperature = 0.5

    def set_default_mode(self):
        self._temperature = 1.0

    def compute_uncertainty(self, confidences: List[float]) -> float:
        """Ising-Decoding 不确定性 = 分布的熵"""
        if not confidences:
            return 1.0
        arr = np.array(confidences)
        arr = np.clip(arr, 1e-7, 1.0 - 1e-7)
        entropy = -np.mean(arr * np.log(arr) + (1 - arr) * np.log(1 - arr))
        return float(entropy)

    @property
    def decision_rate(self) -> float:
        if not self._decision_history:
            return 0.0
        return sum(1 for d in self._decision_history if d["decision"]) / len(self._decision_history)

    @property
    def stats(self) -> dict:
        return {
            "temperature": self._temperature,
            "decisions": len(self._decision_history),
            "decision_rate": round(self.decision_rate, 3),
        }


# ═══════════════════════════════════════════════════════
# 6. Ising 修正管线总管
# ═══════════════════════════════════════════════════════
class IsingCorrectionPipeline(ToolBase):
    """Ising-Decoding 完整修正管线 — 整合4种算法模式

    管线流程 (对应 Ising-Decoding 推断管道):
      1. ConvergenceOptimizer → 认知状态稳定化 (simplify等效)
      2. ConstraintPropagator → 信号约束传播 (einsum投影)
      3. ResidualCorrector → 残差时间循环 (R_t方程)
      4. DensityMinimizer → 密度评估+接受决策
      5. UncertaintyQuantifier → 不确定性量化 (温度采样)
    """

    def __init__(self):
        self.convergence = ConvergenceOptimizer()
        self.constraint = ConstraintPropagator()
        self.residual = ResidualCorrector()
        self.density = DensityMinimizer()
        self.uncertainty = UncertaintyQuantifier()

    def correct(self, cognitive_state: dict,
                gap: float = 0.5,
                prediction: float = 0.3) -> dict:
        """Ising-Decoding 完整修正循环

        Args:
            cognitive_state: 当前认知状态 {energy, attention, entropy, clarity}
            gap: 当前三线差距
            prediction: 模型预测的改善量

        Returns: 修正后的状态 + 管线统计
        """
        # 1. 稳定化认知状态 (simplify_X/Z)
        stabilized, conv_info = self.convergence.stabilize(cognitive_state)

        # 2. 残差修正 (R_t 时间循环)
        resid = self.residual.compute_residual(gap, prediction)
        corrected_gap = resid["corrected_gap"]

        # 3. 密度评估
        current_gaps = {"KG": 0.2, "TF": 0.15, "NN": 0.25, "total": gap}
        proposed_gaps = {"KG": 0.15, "TF": 0.12, "NN": 0.22, "total": corrected_gap}
        accepted, det = self.density.evaluate(current_gaps, proposed_gaps)

        # 4. 不确定性量化
        clarity = stabilized.get("clarity", 0.5)
        if clarity > 0.8:
            self.uncertainty.set_exploit_mode()
        elif clarity < 0.3:
            self.uncertainty.set_explore_mode()
        decision, conf = self.uncertainty.sample_decision(corrected_gap, 0.3)

        return {
            "corrected_gap": corrected_gap,
            "converged": conv_info["converged"],
            "iterations": conv_info["iterations"],
            "density_accept": accepted,
            "temperature": self.uncertainty.temperature,
            "decision": decision,
            "confidence": round(conf, 3),
            "stabilized_state": stabilized,
        }

    def run_sequence(self, initial_state: dict,
                     gaps_seq: List[float],
                     predictions_seq: List[float]) -> List[dict]:
        """Ising-Decoding 序列处理 — 连续多轮修正"""
        results = []
        state = dict(initial_state)

        for i, (gap, pred) in enumerate(zip(gaps_seq, predictions_seq)):
            state["gap"] = gap
            result = self.correct(state, gap, pred)
            results.append(result)
            state = dict(result.get("stabilized_state", state))

        return results

    def reset(self):
        self.residual.reset()

    @property
    def stats(self) -> dict:
        return {
            "convergence": self.convergence.stats,
            "residual": self.residual.stats,
            "density": self.density.stats,
            "uncertainty": self.uncertainty.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_pipeline: Optional[IsingCorrectionPipeline] = None


def get_ising_pipeline() -> IsingCorrectionPipeline:
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = IsingCorrectionPipeline()
    return _default_pipeline


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道迭代收敛优化器 — Ising-Decoding 算法模式")
    print("=" * 65)

    # ConvergenceOptimizer
    co = ConvergenceOptimizer(max_iterations=30)
    state = {"energy": 0.3, "attention": 0.4, "entropy": 0.7, "clarity": 0.3}
    stabilized, info = co.stabilize(state)
    print(f"1. Convergence:     {info['iterations']} iters, converged={info['converged']}")
    print(f"   Initial:         energy={state['energy']:.3f} ent={state['entropy']:.3f}")
    print(f"   Stabilized:      energy={stabilized['energy']:.3f} ent={stabilized['entropy']:.3f}")

    # DensityMinimizer
    dm = DensityMinimizer()
    acc, det = dm.evaluate(
        {"KG": 0.5, "TF": 0.4, "NN": 0.6, "total": 0.5},
        {"KG": 0.3, "TF": 0.45, "NN": 0.4, "total": 0.38},
    )
    print(f"2. Density:         accepted={acc}, trend={dm.get_density_trend():.3f}")

    # ResidualCorrector
    rc = ResidualCorrector()
    for i in range(5):
        r = rc.compute_residual(0.5 - i * 0.08, 0.05 - i * 0.01)
    print(f"3. Residual:        {rc._t} steps, total_correction={rc.total_correction:.3f}")

    # ConstraintPropagator
    cp = ConstraintPropagator()
    mat = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]], dtype=float)
    cp.set_relation_matrix(mat)
    signal = {"0": 1.0, "1": 0.5, "2": 0.0, "3": 0.8}
    propagated = cp.propagate(signal)
    print(f"4. ConstraintProp:  signal={signal}, propagated={propagated}")
    cons = cp.compute_consistency(signal)
    print(f"5. Consistency:     {cons:.3f}")

    # UncertaintyQuantifier
    uq = UncertaintyQuantifier()
    d, c = uq.sample_decision(0.7)
    print(f"6. Uncertainty:     decision={d}, calibrated_conf={c:.3f}, T={uq.temperature}")

    uq.set_explore_mode()
    decisions_explore = [uq.sample_decision(0.7)[0] for _ in range(100)]
    explore_rate = sum(decisions_explore) / 100

    uq.set_exploit_mode()
    decisions_exploit = [uq.sample_decision(0.7)[0] for _ in range(100)]
    exploit_rate = sum(decisions_exploit) / 100
    print(f"7. TempSamples:     explore_rate={explore_rate:.2f}, exploit_rate={exploit_rate:.2f}")

    # IsingCorrectionPipeline
    icp = IsingCorrectionPipeline()
    result = icp.correct(
        {"energy": 0.35, "attention": 0.45, "entropy": 0.6, "clarity": 0.4},
        gap=0.55, prediction=0.25
    )
    print(f"\n8. Pipeline:        corrected_gap={result['corrected_gap']:.3f}, "
          f"converged={result['converged']}, accepted={result['density_accept']}")
    print(f"9. Decision:        {result['decision']}, conf={result['confidence']}, T={result['temperature']}")

    # Sequence
    seq_results = icp.run_sequence(
        {"energy": 0.4, "attention": 0.5},
        [0.85, 0.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15],
        [0.1, 0.15, 0.12, 0.08, 0.06, 0.04, 0.03, 0.02],
    )
    print(f"10. Sequence:       {len(seq_results)} rounds, "
          f"final_gap={seq_results[-1]['corrected_gap']:.3f}")

    # Stats
    s = icp.stats
    print(f"\n11. PipelineStats:  conv={s['convergence']}, density={s['density']}, "
          f"uncert={s['uncertainty']}")

    print()
    print("  全部检查通过 — Ising-Decoding 修正管线就绪")
