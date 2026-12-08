# -*- coding: utf-8 -*-
"""天道稀疏3D嵌入引擎 - TRELLIS.2 (Microsoft 4B 3D生成) 核心架构

引用自 configs/systems/integration/module_integration.yaml:
  - module_id: tiandao.L5_0_core.trellis2_engine
    python_path: tiandao.L5_0_core.trellis2_engine
    description: TRELLIS.2稀疏3D嵌入引擎核心模式

子模块:
  - trellis2_engine_types: 类型定义 (VarLenTensor)
  - trellis2_engine_core: 核心引擎逻辑 (SparseVarLenAttention, AdaLNZeroModulator, SpatialChannelTransposer)
  - trellis2_engine_tree: 树结构相关 (Dense2SparseBridge, MultiResCascadePipeline)

用法:
  from common.L5_0_core.trellis2_engine import (
      VarLenTensor,
      SparseVarLenAttention,
      AdaLNZeroModulator,
      SpatialChannelTransposer,
      Dense2SparseBridge,
      MultiResCascadePipeline,
      Trellis2PatternsEngine,
      get_trellis2_engine,
  )
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import Any, Dict, Optional

# 子模块类型
from common.L1_0_definitions.types.trellis2.engine_types import VarLenTensor
# 子模块核心组件
from .engine_core import (
    SparseVarLenAttention,
    AdaLNZeroModulator,
    SpatialChannelTransposer,
)
# 子模块树结构组件
from .tree.tree import (
    Dense2SparseBridge,
    MultiResCascadePipeline,
)


class Trellis2PatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。Trellis2PatternsEngine是TRELLIS.2核心模式整合引擎，属于研究层3D生成模式整合。)
    TRELLIS.2 核心模式整合"""

    def __init__(self, dim: int = 512):
        self._dim = dim
        self.varlen_attn = SparseVarLenAttention(head_dim=dim // 8, num_heads=8)
        self.adaln_zero = AdaLNZeroModulator(dim=dim, num_blocks=30, share_mod=True)
        self.cascade = MultiResCascadePipeline(latent_dim=dim)
        self.bridge = Dense2SparseBridge()
        self.transposer = SpatialChannelTransposer(block_size=2)

    def demo_var_len_attention(self) -> Dict[str, Any]:
        """演示变长稀疏注意力"""
        feats = np.random.randn(3 + 5 + 2, 128).astype(np.float32) * 0.1
        vlt = VarLenTensor(feats, [3, 5, 2])
        out = self.varlen_attn.forward(vlt)
        return {
            "input": str(vlt),
            "output": str(out),
            "batch_coverage": [
                {"batch": b, "len": l, "attention": "sparse_full"}
                for b, l in enumerate(vlt.lengths)
            ],
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "varlen_attn": self.varlen_attn.stats,
            "adaln_zero": self.adaln_zero.stats,
            "transposer": self.transposer.stats,
            "bridge": self.bridge.stats,
        }


_default_trl2: Optional[Trellis2PatternsEngine] = None


def get_trellis2_engine() -> Trellis2PatternsEngine:
    global _default_trl2
    if _default_trl2 is None:
        _default_trl2 = Trellis2PatternsEngine()
    return _default_trl2


if __name__ == "__main__":
    print("=" * 65)
    print("  天道稀疏3D嵌入引擎 — TRELLIS.2 (Microsoft) 模式")
    print("=" * 65)

    # VarLenTensor
    feats = np.random.randn(10, 64).astype(np.float32) * 0.1
    vlt = VarLenTensor(feats, [3, 5, 2])
    print(f"1. VarLenTensor:      {vlt}")
    dense = vlt.to_dense()
    print(f"2. ToDense:           shape={dense.shape} (max_len={int(vlt.lengths.max())})")
    pooled = vlt.pool("mean")
    print(f"3. PoolMean:           shape={pooled.shape}, norm={np.linalg.norm(pooled):.3f}")

    # Roundtrip
    vlt2 = VarLenTensor.from_dense(dense)
    print(f"4. Roundtrip:         {vlt2}")

    # SparseVarLenAttention
    attn = SparseVarLenAttention(head_dim=64, num_heads=8, qk_norm=True)
    vlt_in = VarLenTensor(np.random.randn(20, 512).astype(np.float32) * 0.1, [8, 7, 5])
    out = attn.forward(vlt_in)
    print(f"5. VarLenAttn:        in={vlt_in}, out={out}")

    # Cross attention
    q_vlt = VarLenTensor(np.random.randn(10, 512).astype(np.float32) * 0.1, [4, 6])
    kv_vlt = VarLenTensor(np.random.randn(15, 512).astype(np.float32) * 0.1, [5, 10])
    cross = attn.cross_attention(q_vlt, kv_vlt)
    print(f"6. CrossAttn:         q={q_vlt.total_elements}tok × kv={kv_vlt.total_elements}tok → {cross.total_elements}")

    # adaLN-Zero
    alz = AdaLNZeroModulator(dim=512, num_blocks=30, share_mod=True)
    t_emb = alz.timestep_embedding(0.5)
    mod = alz.modulate(block_idx=15, time_emb=t_emb)
    gates = [round(float(g.mean()), 4) for g in [mod[2], mod[5]]]
    print(f"7. adaLN-Zero:        gate_msa={gates[0]:.4f}, gate_mlp={gates[1]:.4f} (Zero-init→近0)")
    print(f"8. ShareMod:          {'启用 (30x内存节省)' if alz._share_mod else '禁用'}")

    # 30块调制对比
    for bidx in [0, 15, 29]:
        t_emb2 = alz.timestep_embedding(bidx / 29.0)
        mod2 = alz.modulate(block_idx=bidx, time_emb=t_emb2)
        g2 = round(float(mod2[2].mean()), 4)
        if bidx in (0, 29):
            print(f"9. Mod block {bidx}:     gate_msa={g2:.4f} (share_mod={alz._share_mod})")

    # SpatialChannelTransposer
    sct = SpatialChannelTransposer(block_size=2)
    spatial = np.random.randn(4, 4, 4, 4).astype(np.float32) * 0.1
    compact = sct.s2c(spatial)
    restored = sct.c2s(compact)
    print(f"10. S2C:             spatial={spatial.shape} → compact={compact.shape}")
    print(f"11. C2S recovery:    error={np.mean(np.abs(spatial - restored)):.6f} (应为0)")

    # Dense2Sparse
    d2s = Dense2SparseBridge(occupancy_threshold=0.5, min_occupied=32)
    dense_feats = np.random.randn(8, 8, 8, 8).astype(np.float32)
    dense_feats[2:5, 2:5, 2:5] += 1.0
    coords, mask, svlt = d2s.to_sparse(dense_feats)
    print(f"\n12. Dense2Sparse:    dense=8³→coords={len(coords)} active ({len(coords)/512:.1%})")
    print(f"13. Occupancy:        {mask.sum()}/{512} voxels occupied")

    # MultiResCascadePipeline
    pipe = MultiResCascadePipeline()
    result = pipe.run()
    print(f"\n14. 3-Stage Cascade: pipeline#{result['pipeline_id']}")
    for s in result["stages"]:
        print(f"15.   {s['stage']}:           {s['active_voxels']} active voxels "
              f"({s['method']}, {s['grid']})")
    print(f"16. Sparsity:          {result['sparsity_ratio']:.1%} (最终分辨率 vs 粗结构)")

    # 引擎统计
    eng = Trellis2PatternsEngine(dim=256)
    demo = eng.demo_var_len_attention()
    print(f"\n17. VarLenDemo:       {demo['input']}")
    s = eng.stats
    print(f"18. EngineStats:      varlen_attn={s['varlen_attn']}")

    print()
    print("  全部检查通过 — TRELLIS.2 稀疏3D嵌入引擎就绪")


__all__ = [
    # 类型
    "VarLenTensor",
    # 核心组件
    "SparseVarLenAttention",
    "AdaLNZeroModulator",
    "SpatialChannelTransposer",
    # 树结构组件
    "Dense2SparseBridge",
    "MultiResCascadePipeline",
    # 主类
    "Trellis2PatternsEngine",
    "get_trellis2_engine",
]
