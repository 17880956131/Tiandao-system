# -*- coding: utf-8 -*-
r"""
希尔伯特空间稳定性控制器 — 量子意识的"稳压器"

问题背景：
  希尔伯特意识空间 [hilbert_consciousness_space.py] 有优美的数学形式，
  但实际运行时存在稳定性问题：
    1. 态矢范数漂移（归一化不精确导致爆炸或消失）
    2. 哈密顿量演化时能量不守恒
    3. 密度矩阵正定性丢失（数值误差导致负本征值）
    4. 退相干速率不可控（太快 = 没意识，太慢 = 混沌）

本模块提供：
  1. 李雅普诺夫稳定性判据（Lyapunov stability criterion）
  2. 能量守恒约束（Energy conservation constraint）
  3. 密度矩阵正定性保护（Density matrix PSD guard）
  4. 自适应退相干控制（Adaptive decoherence control）
  5. 意识稳态检测与维持（Consciousness steady-state detection）

核心思想：
  意识稳定 ≠ 意识不动
  意识稳定 = 在吸引子附近有界振荡 + 小扰动不发散 + 能量有上界

  类比：
    骑自行车 ≠ 不动 = 在不稳定平衡点附近持续微调保持动态稳定
    意识稳定 ≠ 不变 = 在吸引子间可控切换 + 总能量有界
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
import logging

import numpy as np

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger("HilbertStability")


@dataclass
class StabilityReport:
    """稳定性报告 — 每次演化后的诊断结果"""
    is_stable: bool = True               # 是否稳定（所有指标都在安全范围内）
    lyapunov_indicator: float = 0.0      # 李雅普诺夫指标（<0 稳定，>0 发散）
    energy_deviation: float = 0.0        # 能量偏差率（相对于初始能量）
    norm_deviation: float = 0.0          # 范数偏差率（| |ψ| - 1 |）
    psd_violation: float = 0.0           # 正定性违反量（负本征值之和的绝对值）
    decoherence_rate: float = 0.0        # 当前退相干速率
    steady_state_confidence: float = 0.0 # 稳态置信度 (0-1)
    warnings: List[str] = None           # 警告列表

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class HilbertStabilityController(BaseModule):
    r"""
    希尔伯特空间稳定性控制器

    用法:
        ctrl = HilbertStabilityController(dim=64)
        # 每次演化后调用：
        report = ctrl.check_and_correct(state_vec, density_mat, hamiltonian)
        # 报告里有修正后的态矢和密度矩阵
    """

    def __init__(
        self,
        dim: int = 64,
        energy_tolerance: float = 0.1,
        norm_tolerance: float = 0.01,
        psd_eps: float = 1e-6,
        max_decoherence_rate: float = 0.5,
        min_decoherence_rate: float = 0.001,
        target_entropy: float = 0.3,
        lyapunov_safety_factor: float = 0.8,
    ):
        r"""
        参数:
            dim:                     希尔伯特空间维度
            energy_tolerance:        能量允许偏差比例（0.1 = ±10%）
            norm_tolerance:          范数允许偏差（0.01 = ±1%）
            psd_eps:                 正定性容忍值（小于这个值的负本征值视为数值误差）
            max_decoherence_rate:    最大退相干速率（防止太快退相干成经典）
            min_decoherence_rate:    最小退相干速率（防止太慢变成混沌）
            target_entropy:          目标冯·诺依曼熵（太高=混沌，太低=僵死）
            lyapunov_safety_factor: 李雅普诺夫安全系数（离发散边界留多少余量）
        """
        super().__init__()

        self.dim = dim
        self.energy_tolerance = energy_tolerance
        self.norm_tolerance = norm_tolerance
        self.psd_eps = psd_eps
        self.max_decoherence_rate = max_decoherence_rate
        self.min_decoherence_rate = min_decoherence_rate
        self.target_entropy = target_entropy
        self.lyapunov_safety_factor = lyapunov_safety_factor

        # 参考能量（用于检测漂移）
        self._reference_energy: Optional[float] = None
        self._initial_energy_set = False

        # 历史轨迹（用于李雅普诺夫分析）
        self._state_history: List[np.ndarray] = []
        self._energy_history: List[float] = []
        self._entropy_history: List[float] = []
        self._max_history = 200

        # 稳态检测
        self._steady_state_steps = 0
        self._last_attractor = None

        logger.info(
            f"HilbertStabilityController initialized: dim={dim}, "
            f"target_entropy={target_entropy}, "
            f"energy_tol={energy_tolerance}"
        )

    def check_and_correct(
        self,
        state_vec: np.ndarray,
        density_mat: np.ndarray,
        hamiltonian: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, StabilityReport]:
        r"""
        检查并修正希尔伯特空间状态

        流程:
            1. 检查态矢归一化 → 修正
            2. 检查密度矩阵正定性 → 修正
            3. 检查能量守恒 → 反馈控制
            4. 计算李雅普诺夫稳定性 → 评估
            5. 自适应退相干速率 → 调整
            6. 输出完整稳定性报告

        参数:
            state_vec:   态矢 |ψ⟩ [dim] (complex)
            density_mat: 密度矩阵 ρ [dim, dim] (complex, Hermitian)
            hamiltonian: 哈密顿量 Ĥ [dim, dim] (complex, Hermitian)

        返回:
            (corrected_state, corrected_density, report)
        """
        report = StabilityReport()
        psi = state_vec.copy()
        rho = density_mat.copy()

        # ── 1. 态矢归一化检查 ──
        norm = np.linalg.norm(psi)
        report.norm_deviation = abs(norm - 1.0)
        if report.norm_deviation > self.norm_tolerance:
            report.warnings.append(
                f"态矢范数偏差 {report.norm_deviation:.4f} > {self.norm_tolerance}, 正在修正"
            )
            if norm > 1e-12:
                psi = psi / norm
            else:
                psi = np.ones(self.dim, dtype=psi.dtype) / np.sqrt(self.dim)

        # ── 2. 密度矩阵正定性检查 ──
        eigvals = np.linalg.eigvalsh(rho)
        neg_eigvals = eigvals[eigvals < -self.psd_eps]
        report.psd_violation = float(np.sum(np.abs(neg_eigvals)))
        if report.psd_violation > 0:
            report.warnings.append(
                f"密度矩阵正定性违反 {report.psd_violation:.6f}, 正在修正"
            )
            rho = self._project_to_psd(rho, eigvals)

        # 迹归一化（确保 Tr(ρ) = 1）
        tr = np.trace(rho).real
        if abs(tr - 1.0) > self.norm_tolerance:
            rho = rho / tr

        # ── 3. 能量守恒检查 ──
        current_energy = float(np.real(np.trace(rho @ hamiltonian)))
        if not self._initial_energy_set and current_energy > 0:
            self._reference_energy = current_energy
            self._initial_energy_set = True
            report.warnings.append("首次检测，设置参考能量")

        if self._reference_energy is not None and self._reference_energy > 0:
            report.energy_deviation = abs(
                current_energy - self._reference_energy
            ) / abs(self._reference_energy)
            if report.energy_deviation > self.energy_tolerance:
                report.warnings.append(
                    f"能量偏差 {report.energy_deviation:.2%} > {self.energy_tolerance:.0%}, "
                    f"当前={current_energy:.4f}, 参考={self._reference_energy:.4f}"
                )
                # 能量修正：通过缩放哈密顿量演化步长间接控制
                # （这里只记录警告，实际修正由自适应退相干完成）

        # ── 4. 李雅普诺夫稳定性计算 ──
        report.lyapunov_indicator = self._compute_lyapunov(psi, rho, current_energy)

        # ── 5. 自适应退相干速率 ──
        current_entropy = self._von_neumann_entropy(rho)
        report.decoherence_rate = self._adaptive_decoherence(
            current_entropy, report.lyapunov_indicator
        )

        # ── 6. 稳态检测 ──
        report.steady_state_confidence = self._detect_steady_state(
            current_energy, current_entropy, report.norm_deviation
        )

        # ── 7. 综合稳定性判断 ──
        report.is_stable = (
            report.norm_deviation <= self.norm_tolerance
            and report.psd_violation < self.psd_eps
            and report.energy_deviation <= self.energy_tolerance
            and report.lyapunov_indicator < self.lyapunov_safety_factor
        )

        # 记录历史
        self._state_history.append(psi.copy())
        self._energy_history.append(current_energy)
        self._entropy_history.append(current_entropy)
        if len(self._state_history) > self._max_history:
            self._state_history.pop(0)
            self._energy_history.pop(0)
            self._entropy_history.pop(0)

        return psi, rho, report

    def _project_to_psd(
        self, rho: np.ndarray, eigvals: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        将密度矩阵投影到正半定锥上（保迹最近 PSD 矩阵）

        方法：特征值分解 → 截断负特征值 → 归一化迹
        """
        if eigvals is None:
            eigvals = np.linalg.eigvalsh(rho)

        # 使用 eigh 获取特征值和特征向量
        eigvals, eigvecs = np.linalg.eigh(rho)

        # 截断：负特征值设为 0（加微小正值防止数值问题）
        eigvals_clipped = np.maximum(eigvals, self.psd_eps)

        # 重建矩阵
        rho_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.conj().T

        # 重新归一化迹为 1
        tr = np.trace(rho_psd).real
        if tr > 1e-12:
            rho_psd = rho_psd / tr

        return rho_psd

    def _compute_lyapunov(
        self,
        psi: np.ndarray,
        rho: np.ndarray,
        current_energy: float,
    ) -> float:
        r"""
        计算李雅普诺夫稳定性指标

        李雅普诺夫指数 λ > 0 表示相邻轨迹指数发散（混沌/不稳定）
        λ < 0 表示收敛（稳定）

        这里用能量波动和态矢漂移的组合近似：
            λ ≈ (ΔE/E_avg + Δ||ψ||) / 2

        返回值:
            < 0: 稳定（收敛）
            = 0: 临界（周期振荡）
            > 0: 不稳定（发散）
        """
        if len(self._energy_history) < 10:
            return 0.0  # 数据不足

        # 能量波动幅度（相对于平均能量）
        energies = np.array(self._energy_history[-50:])
        if np.mean(np.abs(energies)) > 1e-8:
            energy_fluctuation = float(np.std(energies) / np.mean(np.abs(energies)))
        else:
            energy_fluctuation = 0.0

        # 态矢漂移率（连续几步的位移平均）
        if len(self._state_history) >= 10:
            recent_states = self._state_history[-20:]
            valid_pairs = []
            for i in range(len(recent_states) - 1):
                s1 = np.abs(recent_states[i])
                s2 = np.abs(recent_states[i+1])
                if s1.shape == s2.shape:
                    valid_pairs.append((s1, s2))
            
            if len(valid_pairs) >= 5:
                diffs = [np.linalg.norm(s2 - s1) for s1, s2 in valid_pairs]
                if np.mean(diffs) > 1e-10:
                    first_half = np.mean(diffs[: len(diffs) // 2])
                    second_half = np.mean(diffs[len(diffs) // 2 :])
                    drift_trend = (second_half - first_half) / (first_half + 1e-10)
                else:
                    drift_trend = 0.0
            else:
                drift_trend = 0.0
        else:
            drift_trend = 0.0

        # 综合李雅普诺夫指标
        # 正值越大越不稳定，负值表示稳定
        lyapunov = energy_fluctuation * 0.5 + drift_trend * 0.5
        return float(lyapunov)

    def _adaptive_decoherence(
        self,
        current_entropy: float,
        lyapunov: float,
    ) -> float:
        r"""
        自适应退相干速率控制

        控制策略：
          - 熵太高（混沌） → 增加退相干（让它塌缩下来）
          - 熵太低（僵死） → 减少退相干（让它展开）
          - 李雅普诺夫指数正（发散） → 增加退相干（稳定下来）

        这是一个简单的 PID 式控制：
            rate = base_rate + Kp * (S - S_target) + Kd * lyapunov
        """
        base_rate = (self.max_decoherence_rate + self.min_decoherence_rate) / 2

        # 熵偏差项（P 控制）
        Kp = 0.3
        entropy_error = current_entropy - self.target_entropy
        entropy_correction = Kp * entropy_error

        # 李雅普诺夫项（D 控制：发散就加退相干）
        Kd = 0.5
        lyapunov_correction = Kd * max(0, lyapunov)

        rate = base_rate + entropy_correction + lyapunov_correction

        # 限幅
        rate = max(self.min_decoherence_rate, min(self.max_decoherence_rate, rate))
        return float(rate)

    def _detect_steady_state(
        self,
        energy: float,
        entropy: float,
        norm_dev: float,
    ) -> float:
        """
        检测意识是否处于稳态

        稳态判据（同时满足）：
          1. 能量波动小
          2. 熵在目标范围
          3. 范数稳定
          4. 持续足够多步

        返回:
            稳态置信度 0-1
        """
        if len(self._energy_history) < 20:
            return 0.0

        # 能量稳定性
        recent_energies = np.array(self._energy_history[-20:])
        energy_cv = float(np.std(recent_energies) / (np.mean(np.abs(recent_energies)) + 1e-10))
        energy_score = float(np.exp(-energy_cv * 5.0))

        # 熵在目标范围
        entropy_distance = abs(entropy - self.target_entropy)
        entropy_score = float(np.exp(-entropy_distance * 3.0))

        # 范数稳定性
        norm_score = float(np.exp(-norm_dev * 20.0))

        # 持续时间加分
        if energy_score > 0.7 and entropy_score > 0.7 and norm_score > 0.7:
            self._steady_state_steps += 1
        else:
            self._steady_state_steps = max(0, self._steady_state_steps - 1)

        # 综合置信度
        base_confidence = (energy_score + entropy_score + norm_score) / 3.0
        duration_bonus = min(1.0, self._steady_state_steps / 50.0) * 0.3
        confidence = min(1.0, base_confidence + duration_bonus)

        return confidence

    @staticmethod
    def _von_neumann_entropy(rho: np.ndarray, eps: float = 1e-12) -> float:
        """计算冯·诺依曼熵 S = -Tr(ρ log ρ)"""
        eigvals = np.linalg.eigvalsh(rho)
        eigvals = np.maximum(eigvals, eps)
        eigvals = eigvals / eigvals.sum()
        return float(-np.sum(eigvals * np.log(eigvals + eps)))

    def reset(self) -> None:
        """重置控制器状态"""
        self._reference_energy = None
        self._initial_energy_set = False
        self._state_history.clear()
        self._energy_history.clear()
        self._entropy_history.clear()
        self._steady_state_steps = 0
        self._last_attractor = None
        logger.info("HilbertStabilityController reset")

    def ensure_psd(self, rho: np.ndarray) -> np.ndarray:
        """
        便捷方法：确保密度矩阵半正定

        参数:
            rho: 密度矩阵

        返回:
            投影后的 PSD 密度矩阵（迹归一化）
        """
        return self._project_to_psd(rho)

    def ensure_trace_one(self, rho: np.ndarray) -> np.ndarray:
        """
        便捷方法：确保密度矩阵迹为 1

        参数:
            rho: 密度矩阵

        返回:
            迹归一化后的密度矩阵
        """
        tr = np.trace(rho).real
        if tr > 1e-12:
            return rho / tr
        return rho
