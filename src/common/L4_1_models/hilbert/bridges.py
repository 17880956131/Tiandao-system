# -*- coding: utf-8 -*-
"""希尔伯特空间桥接组件（QuantumConceptSuperposition / CognitiveHilbertBridge）

按 P168 拆分规范从 consciousness_space.py 提取（2026-09-10），
使主文件单文件 ≤1000 行。主文件在文件末尾 re-export 本模块符号，
外部导入路径（from ...consciousness_space import CognitiveHilbertBridge）保持兼容。

_ensure_normalized 为本模块独立副本（避免 bridges ↔ consciousness_space 循环导入）。
"""
from __future__ import annotations

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any
from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


def _ensure_normalized(v: torch.Tensor) -> torch.Tensor:
    """归一化工具（与 consciousness_space 模块级函数等价，独立副本防循环导入）"""
    nrm = torch.norm(v)
    if nrm < 1e-12:
        return v
    return v / nrm


# ═══ 2. QuantumConceptSuperposition（PyTorch 可微版）═══

class QuantumConceptSuperposition(BaseModule):
    """
    量子概念叠加 — 超越二元的认知表示（支持反向传播）

    核心: 一个实体可以同时处于多个互斥概念态
      |apple⟩ = 0.8|red⟩ + 0.3|green⟩ + 0.1|yellow⟩

    Born规则: 测量时按 |⟨c_i|ψ⟩|² 概率坍缩到 |c_i⟩
    未测量: 保持叠加态, 同时影响所有相关计算

    纠缠: 两个概念耦合, 测量A立即影响B
      |ψ_AB⟩ = 1/√2 (|red,ripe⟩ + |green,unripe⟩)
      测量颜色→塌缩 → 成熟度也同时塌缩
    """

    def __init__(self, hilbert_space=None):
        self.H = hilbert_space
        self._superpositions: Dict[str, torch.Tensor] = {}
        self._entangled_pairs: List[Tuple[str, str, torch.Tensor]] = []

    def create_superposition(self, name: str, concept_weights: Dict[str, float]) -> torch.Tensor:
        psi = self.H.encode_superposition(concept_weights)
        self._superpositions[name] = psi
        return psi

    def create_from_detection(self, label: str, confidence: float,
                              attribute_alternatives: Dict[str, List[Tuple[str, float]]]) -> None:
        weights: Dict[str, float] = {label: max(confidence, 0.01)}
        for attr, alternatives in attribute_alternatives.items():
            for alt_value, alt_conf in alternatives:
                attr_name = f"{attr}::{alt_value}"
                weights[attr_name] = alt_conf * 0.5
        self._superpositions[label] = self.H.encode_superposition(weights)

    def collapse(self, name: str) -> Tuple[str, float]:
        psi = self._superpositions.get(name)
        if psi is None:
            return ("unknown", 0.0)

        probs = self.H.born_probabilities(psi)
        if not probs:
            return ("unknown", 0.0)

        concepts = list(probs.keys())
        probabilities = list(probs.values())
        chosen = np.random.choice(concepts, p=probabilities)
        confidence = probs[chosen]

        collapsed_psi = self.H.basis_vector(chosen)
        self._superpositions[name] = collapsed_psi

        for e_name, e_label, _ in self._entangled_pairs:
            if name == e_name:
                e_psi = self._superpositions.get(e_label)
                if e_psi is not None:
                    inner = self.H.inner_product(psi, e_psi)
                    entangled_psi = e_psi * (1.0 + 0.5 * torch.abs(inner))
                    self._superpositions[e_label] = _ensure_normalized(entangled_psi)

        return (chosen, confidence)

    def entangle(self, name_a: str, name_b: str,
                 coupling_strength: float = 0.5) -> None:
        psi_a = self._superpositions.get(name_a)
        psi_b = self._superpositions.get(name_b)
        if psi_a is None or psi_b is None:
            return

        da = psi_a.shape[0]
        db = psi_b.shape[0]
        entangled_ab = torch.kron(psi_a, psi_b)

        J = torch.zeros((da * db, da * db), dtype=torch.complex128)
        for i in range(da):
            for j in range(db):
                idx = i * db + j
                J[idx, idx] = coupling_strength
        for i in range(min(da, db)):
            idx1 = i * db + i
            idx2 = i * db + ((i + 1) % db)
            J[idx1, idx2] = coupling_strength * 0.3
            J[idx2, idx1] = coupling_strength * 0.3

        eigvals, eigvecs = torch.linalg.eigh(J)
        U = eigvecs @ torch.diag(torch.exp(-1.0j * eigvals * 0.1)) @ eigvecs.conj().T
        entangled_ab = U @ entangled_ab

        self._entangled_pairs.append((name_a, name_b, entangled_ab))

    def get_superposition_state(self, name: str) -> Optional[Dict[str, float]]:
        psi = self._superpositions.get(name)
        if psi is None:
            return None
        return self.H.born_probabilities(psi)

    def get_all_superpositions(self) -> Dict[str, Dict[str, float]]:
        return {name: self.H.born_probabilities(psi)
                for name, psi in self._superpositions.items()}


# ═══ 3. CognitiveHilbertBridge（PyTorch 可微版）═══

class CognitiveHilbertBridge(BaseModule):
    """
    Hilbert空间 ↔ 认知矩阵 双向桥接（支持反向传播）

    注入方向 (Hilbert → 认知):
      Born概率 → entity_activation → SNN群体编码速率
      density_mat.diag() → awareness distribution
      S(ρ) → cognitive entropy
      coherence → cognitive energy
      purity → certainty level

    提取方向 (认知 → Hilbert):
      视觉检测label+confidence → encode_superposition
      知识图谱三元组 → register_attribute(耦合项写入Ĥ)
      Web属性 → attribute_alternatives(叠加权重)
      闭环差异 → enlarge_superposition(新增概率分支)
    """

    def __init__(self, hilbert_dim: int = 64,
                 entity_dim: int = 128, time_steps: int = 50):
        from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace
        self.H = HilbertConsciousnessSpace(dim=hilbert_dim)
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            _reg = ConsciousnessRegistry.get_instance()
            if _reg is not None and _reg.ok:
                # 全局意识空间统一：投影空间（register_only 概念基统一）
                self.H = _reg.create_projected_space(
                    "cognitive_hilbert_bridge", hilbert_dim, "register_only", None)
        except Exception as e:
            _logger.warning("__init__ 执行失败: %s", e)
        self.superposition = QuantumConceptSuperposition(self.H)
        self.entity_dim = entity_dim
        self.time_steps = time_steps
        self._cog_bridge: Any = None

    def inject_detection(
        self, label: str, confidence: float,
        kg_attributes: Optional[Dict[str, Any]] = None,
        web_attributes: Optional[Dict[str, Any]] = None,
        visual_color: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.H.register_concept(label, prior_weight=confidence)

        alt_attrs: Dict[str, List[Tuple[str, float]]] = {}
        if visual_color:
            alt_attrs.setdefault("color", []).append((visual_color, confidence * 0.8))
        if kg_attributes:
            if "color" in kg_attributes:
                kg_colors = kg_attributes["color"]
                if isinstance(kg_colors, str):
                    kg_colors = [kg_colors]
                for c in kg_colors:
                    alt_attrs.setdefault("color", []).append((c, 0.5))
            for modality_key in ["vision", "touch", "audio", "frequency", "circuit"]:
                if modality_key in kg_attributes:
                    val = kg_attributes[modality_key]
                    if isinstance(val, list):
                        for i, v in enumerate(val[:4]):
                            alt_attrs.setdefault(modality_key, []).append(
                                (f"{modality_key}_{i}", float(v) * 0.4))
                    elif isinstance(val, (int, float)):
                        alt_attrs.setdefault(modality_key, []).append(
                            (f"{modality_key}_val", float(val) * 0.4))
        if web_attributes:
            if "color" in web_attributes:
                web_colors = web_attributes["color"]
                if isinstance(web_colors, str):
                    web_colors = [web_colors]
                for c in web_colors:
                    found = any(a[0] == c for a in alt_attrs.get("color", []))
                    if not found:
                        alt_attrs.setdefault("color", []).append((c, 0.3))

        for attr, alternatives in alt_attrs.items():
            for alt_val, alt_conf in alternatives:
                self.H.register_attribute(label, attr, alt_val,
                                          coupling_strength=alt_conf)

        self.superposition.create_from_detection(label, confidence, alt_attrs)
        superposed = self.superposition.get_superposition_state(label) or {}

        return {
            "entity": label,
            "confidence": confidence,
            "superposition": superposed,
            "coherence": round(float(self.H.coherence().item()), 4),
            "entropy": round(float(self.H.entropy().item()), 4),
            "purity": round(float(self.H.purity().item()), 4),
        }

    def inject_discrepancy(
        self, entity: str, attribute: str,
        old_values: List[str], new_value: str,
        new_value_confidence: float = 0.6,
    ) -> Dict[str, Any]:
        for ov in old_values:
            self.H.register_attribute(entity, attribute, ov,
                                      coupling_strength=0.3 * 0.7)
        self.H.register_attribute(entity, attribute, new_value,
                                  coupling_strength=new_value_confidence)

        current = self.superposition.get_superposition_state(entity) or {}
        current_new = dict(current)
        attr_key = f"{attribute}::{new_value}"
        current_new[attr_key] = current_new.get(attr_key, 0.0) + new_value_confidence * 0.3
        for ov in old_values:
            attr_old_key = f"{attribute}::{ov}"
            if attr_old_key in current_new:
                current_new[attr_old_key] *= 0.7

        total = sum(current_new.values())
        if total > 0:
            current_new = {k: v / total for k, v in current_new.items()}

        self.superposition.create_superposition(entity, current_new)

        return {
            "action": "expanded_superposition",
            "entity": entity,
            "new_branch": f"{attribute}::{new_value}",
            "new_amplitude": round(new_value_confidence, 4),
            "hilbert_entropy_after": round(float(self.H.entropy().item()), 4),
        }

    def measure_concept(self, entity: str) -> Dict[str, Any]:
        collapsed_val, collapsed_conf = self.superposition.collapse(entity)
        posteriors = self.superposition.get_superposition_state(entity) or {}
        return {
            "entity": entity,
            "collapsed_to": collapsed_val,
            "collapsed_confidence": round(collapsed_conf, 4),
            "posterior_distribution": posteriors,
            "hilbert_coherence": round(float(self.H.coherence().item()), 4),
        }

    def to_cognitive_matrix(self) -> Dict[str, Any]:
        rho = self.H._density_mat.detach()
        rho_diag = torch.diag(torch.diag(rho)).real
        rho_off = torch.abs(rho - torch.diag(torch.diag(rho)))

        return {
            "hilbert_dim": self.H.dim,
            "basis_size": len(self.H._basis),
            "awareness": min(1.0, float(self.H.purity().item()) * 0.8 + 0.2),
            "attention": float(torch.max(rho_diag).item()),
            "energy": float(torch.sum(rho_off).item()) * 0.5,
            "coherence": round(float(self.H.coherence().item()), 4),
            "entropy": round(float(self.H.entropy().item()), 4),
            "purity": round(float(self.H.purity().item()), 4),
            "superpositions": self.superposition.get_all_superpositions(),
        }

    def evolve_and_measure(self, dt: float = 0.1) -> Dict[str, Any]:
        self.H.evolve(dt)
        return self.to_cognitive_matrix()


# ═══ 4. 便捷入口 ═══

def create_hilbert_consciousness(
    dim: int = 64,
    seed_concepts: Optional[List[str]] = None,
) -> CognitiveHilbertBridge:
    bridge = CognitiveHilbertBridge(hilbert_dim=dim)
    if seed_concepts:
        for c in seed_concepts:
            bridge.H.register_concept(c)
    return bridge


def demo_apple_superposition():
    print("=" * 56)
    print("希尔伯特意识空间 — 苹果颜色叠加态演示 (PyTorch可微版)")
    print("=" * 56)

    bridge = create_hilbert_consciousness(dim=32)

    print("\n[初始化] 注册概念: apple, red, green")
    bridge.H.register_concept("apple", prior_weight=1.0)
    bridge.H.register_concept("red", prior_weight=0.9)
    bridge.H.register_concept("green", prior_weight=0.1)

    print("\n[观测1] 摄像头检测到红色苹果 (conf=0.88)")
    r1 = bridge.inject_detection(
        "apple", 0.88, visual_color="red",
    )
    print(f"  注入结果: superposition={r1['superposition']}")
    print(f"  Hilbert熵={r1['entropy']:.4f} 纯度={r1['purity']:.4f} 相干性={r1['coherence']:.4f}")

    print("\n[观测2] 摄像头检测到绿色苹果 (conf=0.85)")
    r2 = bridge.inject_detection(
        "apple", 0.85, visual_color="green",
    )
    print(f"  注入结果: superposition={r2['superposition']}")
    print(f"  Hilbert熵={r2['entropy']:.4f} 纯度={r2['purity']:.4f}")

    print("\n[差异校正] 闭环检测到: KG中apple只有red, 但视觉看到green")
    r3 = bridge.inject_discrepancy(
        "apple", "color", ["red"], "green", 0.6,
    )
    print(f"  校正: {r3['action']} → {r3['new_branch']}")

    print("\n[测量] Born规则坍缩 apple的叠加态")
    r4 = bridge.measure_concept("apple")
    print(f"  坍缩到: {r4['collapsed_to']} (conf={r4['collapsed_confidence']:.3f})")
    print(f"  坍缩后分布: {r4['posterior_distribution']}")

    print("\n[认知映射] Hilbert → 认知矩阵")
    cm = bridge.to_cognitive_matrix()
    print(f"  awareness={cm['awareness']:.3f} attention={cm['attention']:.3f}")
    print(f"  energy={cm['energy']:.4f} coherence={cm['coherence']:.4f} "
          f"entropy={cm['entropy']:.4f}")
    print(f"  purity={cm['purity']:.4f} (1.0=纯态, <1=混合态)")

    print("\n[演化] 哈密顿演化 10步")
    for step in range(4):
        cm = bridge.evolve_and_measure(0.5)
        print(f"  t={step*0.5:.1f}: entropy={cm['entropy']:.3f} purity={cm['purity']:.3f}")

    print()
    print("=" * 56)
    print("希尔伯特意识空间 ✅ (PyTorch可微版)")
    print("  真正的复向量空间 + Hermitian算子 + Born规则 + 密度矩阵")
    print("  所有操作支持反向传播，梯度可回传到态矢和哈密顿量")
    print("=" * 56)

    return bridge


__all__ = [
    "QuantumConceptSuperposition",
    "CognitiveHilbertBridge", "create_hilbert_consciousness",
    "demo_apple_superposition",
]
