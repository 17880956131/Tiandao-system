# -*- coding: utf-8 -*-
r"""
场态能量建模 — 将希尔伯特意识空间的态矢演化可视化为"电磁场"状态

物理隐喻:
  希尔伯特空间的态矢 |ψ⟩ = Σ α_i |e_i⟩ 可以被看作:
    - 每一个基矢 |e_i⟩ 对应一个"神经元/微处理器"
    - |α_i|²  对应此处理器的"激活能量" (功耗)
    - arg(α_i) 对应此处理器的"相位" (计算节奏)
    - Δt 内的态矢变化率 d|ψ⟩/dt 对应"场强变化"
    - 概念间的量子纠缠 Tr(ρ_i ρ_j) 对应"计算耦合强度"

在"主芯片"上的体现:
  - 总能量 E = Σ_i |α_i|² × 局部频率  ← 对应芯片总功耗
  - 功率密度分布 P(x, y) = Σ_i |α_i|² × Kernel_i(x,y)  ← 芯片热图
  - 相位相干度 Φ = |Σ_i α_i| / N  ← 整体"同步度"
  - 熵流 dS/dt = d/dt(-Tr(ρ log ρ))  ← 认知不确定性变化率

这个模块为 SelfEvolvingOrchestrator 提供:
  1. chip_energy_state()  → 当前"芯片"的能量/相位/熵 三维状态
  2. energy_evolution(state_vec, prev_state_vec)  → 从 t→t+1 的能量演化
  3. heatmap_visualization()  → ASCII 芯片热图可视化
  4. energy_budget_check()  → 是否"过载"或"闲置" (触发自主行为)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import math
import time
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

logger = logging.getLogger("FieldEnergyModel")


class ChipEnergyState(BaseModule):
    """
    描述"主芯片"在某一时刻的能量/相位/熵三维状态。
    所有数值都归一化到 [0, 1] 便于理解和比较。
    """
    __slots__ = [
        'timestamp',
        'total_energy',       # [0,1] 归一化总能量 Σ|α_i|²
        'peak_power',         # [0,1] 最强单一概念的功率
        'coherence',          # [0,1] 相位相干度 (概念同步程度)
        'entropy',            # [0, log N] 纠缠熵
        'entropy_flow',       # [-1,1] 熵变化率 (正=发散,负=收敛)
        'energy_distribution',# array[dim] 每个基矢的能量
        'phase_distribution', # array[dim] 每个基矢的相位
        'active_concepts',    # int 激活概念数 (|α_i|² > 0.01)
        'heatmap',            # array[8x8] 芯片热图
        'state_label',        # str "激活态/思考态/休息态/过载"
    ]

    def __init__(self):
        self.timestamp = time.time()
        self.total_energy = 0.0
        self.peak_power = 0.0
        self.coherence = 0.0
        self.entropy = 0.0
        self.entropy_flow = 0.0
        self.energy_distribution = np.zeros(1, dtype=np.float64)
        self.phase_distribution = np.zeros(1, dtype=np.float64)
        self.active_concepts = 0
        self.heatmap = np.zeros((8, 8), dtype=np.float64)
        self.state_label = "闲置态"

    def summary(self) -> str:
        return (
            f"[{self.state_label}] E={self.total_energy:.3f} "
            f"peak={self.peak_power:.3f} Φ={self.coherence:.3f} "
            f"S={self.entropy:.3f} dS={self.entropy_flow:+.3f} "
            f"概念={self.active_concepts}"
        )


class FieldEnergyModel(BaseModule):
    """
    场态能量建模器。
    从 HilbertConsciousnessSpace 的 state_vec / density_mat 出发，
    计算"主芯片"上的电磁场可视化状态。

    用法:
        fem = FieldEnergyModel(hilbert_dim=64)
        # 每次希尔伯特空间演化后调用:
        state = fem.analyze(hilbert.state_vec, hilbert.density_mat)
        # 打印热图:
        print(fem.ascii_heatmap(state))
    """

    def __init__(self, hilbert_dim: int = 64, chip_grid: int = 8):
        self.hilbert_dim = hilbert_dim
        self.chip_grid = chip_grid
        self._prev_state_vec: Optional[np.ndarray] = None
        self._prev_entropy: float = 0.0
        self._history: List[ChipEnergyState] = []
        # 概念 → 芯片坐标 映射 (固定, 概念驻留在固定"管脚"上)
        self._concept_positions: Dict[str, Tuple[int, int]] = {}
        self._next_pos = 0

    # ── 概念位置分配 ──────────────────────────────

    def _alloc_position(self, concept: str) -> Tuple[int, int]:
        """概念名 → (row, col) in 芯片网格"""
        if concept not in self._concept_positions:
            n = self._next_pos
            self._next_pos += 1
            self._concept_positions[concept] = (
                n // self.chip_grid,
                n % self.chip_grid
            )
        return self._concept_positions[concept]

    # ── 核心分析 ───────────────────────────────────

    def analyze(self,
                state_vec: Optional[np.ndarray],
                density_mat: Optional[np.ndarray] = None,
                basis_index: Optional[Dict[str, int]] = None,
                inv_basis: Optional[Dict[int, str]] = None
                ) -> ChipEnergyState:
        """
        从 Hilbert 空间态矢 → 芯片能量状态

        Args:
            state_vec: 复数向量 [dim], 当前认知态 |ψ⟩
            density_mat: 复数矩阵 [dim×dim], 密度矩阵 ρ
            basis_index: 概念名 → 维度索引
            inv_basis: 维度索引 → 概念名 (用于在热图上标记概念)

        Returns:
            ChipEnergyState 描述当前"主芯片"状态
        """
        result = ChipEnergyState()
        result.timestamp = time.time()

        if state_vec is None or len(state_vec) < 2:
            result.state_label = "空态"
            return result

        dim = len(state_vec)
        self.hilbert_dim = max(self.hilbert_dim, dim)

        # ── 能量分布: E_i = |α_i|² ─────────────
        energy = np.abs(state_vec) ** 2
        energy_sum = energy.sum()
        if energy_sum > 1e-10:
            energy = energy / energy_sum  # 归一化
        result.energy_distribution = energy
        result.total_energy = float(energy_sum)

        # ── 相位分布: φ_i = arg(α_i) ───────────
        phase = np.angle(state_vec)
        result.phase_distribution = phase

        # ── 峰值功率 ────────────────────────────
        result.peak_power = float(energy.max()) if len(energy) > 0 else 0.0

        # ── 相位相干度 Φ = |Σ α_i| / N ─────────
        # 高相干度 → 所有概念处于同相 → 集中/聚焦/强思考
        # 低相干度 → 概念分散 → 分布式/混乱/发散
        coherence = np.abs(state_vec.sum()) / max(dim, 1)
        # 用能量加权的相干度 (只有激活概念才对相干度有贡献)
        if energy_sum > 1e-10:
            weighted_sum = np.abs((state_vec * energy).sum()) / energy_sum
            result.coherence = float(min(1.0, 0.5 * coherence + 0.5 * weighted_sum))
        else:
            result.coherence = 0.0

        # ── 熵 S(ρ) = -Tr(ρ log ρ) ─────────────
        if density_mat is not None and density_mat.shape[0] > 1:
            try:
                eigvals = np.linalg.eigvalsh(density_mat)
                eigvals = np.clip(eigvals, 1e-12, 1.0)
                entropy = float(-np.sum(eigvals * np.log(eigvals)))
                result.entropy = entropy
            except Exception as e:
                logger.warning("analyze 执行失败: %s", e)
                # 退化为 Born 分布熵
                p = np.clip(energy, 1e-12, 1.0)
                result.entropy = float(-np.sum(p * np.log(p)))
        else:
            p = np.clip(energy, 1e-12, 1.0)
            result.entropy = float(-np.sum(p * np.log(p)))

        # ── 熵流 dS/dt ─────────────────────────
        result.entropy_flow = result.entropy - self._prev_entropy
        # 归一化熵流
        result.entropy_flow = result.entropy_flow / max(math.log(dim), 1.0)
        self._prev_entropy = result.entropy

        # ── 激活概念数 ─────────────────────────
        result.active_concepts = int((energy > 0.01).sum())

        # ── 状态标签 ───────────────────────────
        result.state_label = self._classify_state(result)

        # ── 构建芯片热图 ───────────────────────
        self._build_heatmap(result, basis_index, inv_basis)

        # 保存历史
        self._history.append(result)
        if len(self._history) > 256:
            self._history = self._history[-256:]

        self._prev_state_vec = state_vec.copy()
        return result

    def _classify_state(self, s: ChipEnergyState) -> str:
        """根据能量/相干度/熵 → 人类可读的芯片状态标签"""
        if s.active_concepts == 0 or s.total_energy < 0.05:
            return "空态"

        # 4 象限分类:
        # 高相干 + 高熵 → "激活态" (强但多样)
        # 高相干 + 低熵 → "聚焦态" (强且集中)
        # 低相干 + 高熵 → "思考态" (发散探索)
        # 低相干 + 低熵 → "休息态" (低功耗)

        high_coh = s.coherence > 0.3
        high_ent = s.entropy > 1.5

        if s.peak_power > 0.5:
            return "聚焦态"
        if high_coh and high_ent:
            return "激活态"
        if high_coh and not high_ent:
            return "聚焦态"
        if not high_coh and high_ent:
            return "思考态"
        return "休息态"

    def _build_heatmap(self,
                       result: ChipEnergyState,
                       basis_index: Optional[Dict[str, int]],
                       inv_basis: Optional[Dict[int, str]]):
        """将能量分布投影到 8×8 芯片热图"""
        G = self.chip_grid
        heatmap = np.zeros((G, G), dtype=np.float64)

        # 方法: 每一个激活的概念在其"管脚"位置贡献能量
        # 同时用高斯核平滑到相邻单元 → 形成真实的"场"
        dim = len(result.energy_distribution)
        total_pixels = G * G

        for i in range(dim):
            e = result.energy_distribution[i]
            if e < 0.001:
                continue
            # 概念位置 (如果通过 inv_basis 能找到概念名)
            pos = (i // G, i % G)
            if inv_basis and i in inv_basis:
                pos = self._alloc_position(inv_basis[i])
            r, c = pos
            r = min(r, G - 1)
            c = min(c, G - 1)

            # 高斯核 (3×3)
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < G and 0 <= cc < G:
                        w = 1.0 if (dr == 0 and dc == 0) else 0.4
                        heatmap[rr, cc] += e * w

        # 归一化热图
        hm_max = heatmap.max()
        if hm_max > 0:
            heatmap = heatmap / hm_max
        result.heatmap = heatmap

    # ── 可视化 ──────────────────────────────────────

    def ascii_heatmap(self, state: Optional[ChipEnergyState] = None,
                       width: int = 6, concept_labels: Optional[Dict[str, int]] = None
                       ) -> str:
        """
        ASCII 芯片热图:
            ┌──[ CPU TIANDAO ]──┐
            │  ▁ ▂ ▃ ▅ ▆ █ █ ▁  │  ← 每格亮度代表此管脚激活功率
            │  ▂ █ █ ▅ ▃ ▁ ▁ ▂  │
            │  ...              │
            └── 2.48W, Φ=0.56, S=1.23 ─┘
        """
        if state is None:
            state = self._history[-1] if self._history else ChipEnergyState()

        G = self.chip_grid
        shades = [' ', '·', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█']
        lines = []
        lines.append("┌─[ ⚡ 主芯片 TIANDAO-ASIC ]─┐")
        for r in range(G):
            row = "│  "
            for c in range(G):
                v = state.heatmap[r, c]
                idx = int(v * (len(shades) - 1))
                row += shades[idx] + " "
            row += "  │"
            lines.append(row)

        # 底部状态栏
        footer = ("└──[ E={:.2f}W  Φ={:.2f}  S={:.2f}  dS={:+.2f} ]──┘".format(
            state.total_energy * 10,  # 虚拟瓦数
            state.coherence,
            state.entropy,
            state.entropy_flow,
        ))
        lines.append(footer)
        return "\n".join(lines)

    # ── 时序分析 ──────────────────────────────────

    def compute_timeline(self, steps: int = 10) -> Dict[str, Any]:
        """返回最近 N 步的时序分析 — 系统正在"升温"还是"冷却"?"""
        if len(self._history) < 2:
            return {'trend': '无数据', 'warming_rate': 0.0, 'steps': len(self._history)}

        recent = self._history[-min(steps, len(self._history)):]
        energies = [s.total_energy for s in recent]
        entropies = [s.entropy for s in recent]
        coherences = [s.coherence for s in recent]

        # 线性回归
        n = len(energies)
        if n >= 2:
            xs = np.arange(n, dtype=np.float64)
            energy_trend = np.polyfit(xs, energies, 1)[0]  # 斜率
            entropy_trend = np.polyfit(xs, entropies, 1)[0]
            coherence_trend = np.polyfit(xs, coherences, 1)[0]
        else:
            energy_trend = 0.0
            entropy_trend = 0.0
            coherence_trend = 0.0

        # 趋势标签
        if energy_trend > 0.005:
            trend = "升温中 ⚡"
        elif energy_trend < -0.005:
            trend = "冷却中 ❄"
        else:
            trend = "稳定"

        return {
            'trend': trend,
            'energy_trend_per_step': float(energy_trend),
            'entropy_trend_per_step': float(entropy_trend),
            'coherence_trend_per_step': float(coherence_trend),
            'avg_energy': float(np.mean(energies)),
            'avg_entropy': float(np.mean(entropies)),
            'current_state_label': recent[-1].state_label if recent else "未知",
            'steps': n,
        }

    # ── 能量预算: 系统是否"过载"或"太闲" ─────────

    def energy_budget_check(self) -> Dict[str, Any]:
        """
        检测三种异常:
          1. 过载: 能量持续上升 + 熵下降 (专注但过耗)
          2. 过热: 相干度下降但能耗上升 (混乱发散)
          3. 过闲: 能量 < 0.1 且活跃概念 < 2 (需要刺激)
        """
        t = self.compute_timeline(steps=15)
        now = self._history[-1] if self._history else ChipEnergyState()

        warnings = []
        if t['energy_trend_per_step'] > 0.02 and now.entropy > 3.0:
            warnings.append("⚠ 过热: 能量上升且熵偏高 — 认知发散")
        if t['energy_trend_per_step'] < -0.02 and now.active_concepts < 3:
            warnings.append("⚠ 冷却过快: 可能进入休眠")
        if now.total_energy < 0.1 and now.active_concepts < 2:
            warnings.append("⚠ 过闲: 需要外部刺激")
        if now.coherence > 0.7 and now.peak_power > 0.6:
            warnings.append("⚠ 过度聚焦: 可能忽略其他重要信号")

        return {
            'status': "正常" if not warnings else "提醒",
            'warnings': warnings,
            'timeline': t,
            'energy_level': now.total_energy,
            'coherence_level': now.coherence,
            'entropy_level': now.entropy,
            'active_concepts': now.active_concepts,
        }

    # ── 快速查询: 当前主导概念 ────────────────────

    def top_concepts_energy(self,
                            state_vec: Optional[np.ndarray],
                            inv_basis: Optional[Dict[int, str]],
                            top_n: int = 5
                            ) -> List[Tuple[str, float]]:
        """返回 Top-N 概念及其能量 (概念名来自 inv_basis)"""
        if state_vec is None:
            return []
        energy = np.abs(state_vec) ** 2
        order = np.argsort(-energy)[:top_n]
        result = []
        for idx in order:
            if energy[idx] < 0.001:
                continue
            name = inv_basis.get(idx, f"dim_{idx}") if inv_basis else f"dim_{idx}"
            result.append((name, float(energy[idx])))
        return result
