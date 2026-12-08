# -*- coding: utf-8 -*-
"""
HilbertConsciousnessSpace 几何导出 Mixin — P168 代码长度治理拆分

从 consciousness_space.py 迁出 to_geometry()（主类 1008 行 > 1000 超限）。
注意：本 Mixin 方法通过 self 访问主类属性（_state_vec_param/_density_mat/_basis/dim）
与主类方法（entropy/coherence/purity），故仅作为主类的混入基类存在。
"""
from typing import Any, Dict

import torch


class ConsciousnessGeometryMixin:
    """Hilbert 意识空间的几何/状态导出能力（to_geometry）。"""

    def to_geometry(self) -> Dict[str, Any]:
        psi = self._state_vec_param.detach()
        rho = self._density_mat.detach()

        probs = torch.abs(psi) ** 2
        phases = torch.angle(psi)
        real = psi.real
        imag = psi.imag

        eigvals = torch.linalg.eigvalsh(rho).detach()
        sorted_idx = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[sorted_idx]

        concept_names = []
        concept_probs = []
        for name, idx in self._basis.items():
            if idx < self.dim:
                concept_names.append(name)
                concept_probs.append(float(probs[idx].item()))

        sorted_pairs = sorted(zip(concept_names, concept_probs), key=lambda x: -x[1])
        concept_names_sorted = [p[0] for p in sorted_pairs]
        concept_probs_sorted = [p[1] for p in sorted_pairs]

        geometry_data = {
            "state_vector": {
                "dim": self.dim,
                "probs": probs.cpu().numpy().tolist(),
                "phases": phases.cpu().numpy().tolist(),
                "real": real.cpu().numpy().tolist(),
                "imag": imag.cpu().numpy().tolist(),
                "norm": float(torch.norm(psi).item()),
            },
            "density_matrix": {
                "eigenvalues": eigvals.cpu().numpy().tolist(),
                "top_eigenvalues": eigvals[:5].cpu().numpy().tolist(),
                "rank": int((eigvals > 1e-6).sum().item()),
            },
            "concepts": {
                "names": concept_names_sorted,
                "probabilities": concept_probs_sorted,
                "top_names": concept_names_sorted[:10],
                "top_probabilities": concept_probs_sorted[:10],
            },
            "metrics": {
                "entropy": round(float(self.entropy().item()), 6),
                "coherence": round(float(self.coherence().item()), 6),
                "purity": round(float(self.purity().item()), 6),
            },
        }
        return geometry_data
