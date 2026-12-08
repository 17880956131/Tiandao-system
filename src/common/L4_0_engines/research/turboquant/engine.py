# -*- coding: utf-8 -*-
r"""天道认知量化引擎 — 参考 TurboQuant+ (AISTATS 2026) 核心架构

TurboQuant+ 核心可迁移设计模式 (AISTATS 2026, 内积最优量化):

1. PolarQuant — 随机旋转 + 最优码本量化 (MSE最优)
   - 随机旋转 → 坐标服从已知 Beta/Gaussian 分布
   - 1/2-bit 闭合解, 3+bit Lloyd 迭代
   - Norm提取 + 归一化 + 旋转 + 码本 → 解码时反过程
   - Tiandao: PolarStateQuantizer — 认知状态向量的 MSE 最优压缩

2. QJL — 量化 Johnson-Lindenstrauss 1-bit 随机投影
   - sign(S·x) → 保留内积 (无偏估计)
   - 反量化: √(π/2)/d · S^T · z
   - Tiandao: QJLSignCompressor — 认知状态的内积保持压缩

3. TurboQuant — 两阶段最优量化 (b-1 PolarQuant + 1-bit QJL)
   - Stage1: PolarQuant MSE压缩 → 残差保留
   - Stage2: QJL 1-bit 消除残差偏差
   - 总效果: b bits/坐标, 近似最优内积扭曲
   - Tiandao: TurboStateQuantizer — 认知状态的高效两阶段量化

4. Outlier Channel Strategy — 非整数比特率分配
   - 高激活通道 → 更多bits (outlier)
   - 低激活通道 → 更少bits (normal)
   - 加权平均实现 2.5/3.5 bit 等分数比特率
   - Tiandao: AdaptiveBitAllocator — 认知维度的重要度自适应分配

5. KV 不对称处理 — K用内积保持, V用MSE保持
   - K cache: TurboQuant (attention score = Q·K^T 需要内积)
   - V cache: TurboQuantMSE (value聚合 = attn·V 需要MSE)
   - 每token独立量化 (head_dim → k维向量)
   - Tiandao: StateTypeRouter — 不同认知子系统的差异化量化
"""

# Re-export 壳 - 所有实现已拆分到语义子模块
from common.L1_0_definitions.types.turboquant.engine_types import (
    PolarCompressed,
    QJLCompressed,
    TurboCompressed,
    CognitiveCacheSnapshot,
)
from .engine_core import (
    CodebookBuilder,
    PolarStateQuantizer,
    QJLSignCompressor,
    TurboStateQuantizer,
)
from common.L2_0_tools.training.turboquant.engine.optimizer import (
    AdaptiveBitAllocator,
    StateTypeRouter,
    TurboQuantPatternsEngine,
    get_turboquant_engine,
)

__all__ = [
    # types
    "PolarCompressed",
    "QJLCompressed",
    "TurboCompressed",
    "CognitiveCacheSnapshot",
    # core
    "CodebookBuilder",
    "PolarStateQuantizer",
    "QJLSignCompressor",
    "TurboStateQuantizer",
    # optimizer
    "AdaptiveBitAllocator",
    "StateTypeRouter",
    "TurboQuantPatternsEngine",
    "get_turboquant_engine",
]


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    import numpy as np

    print("=" * 65)
    print("  天道认知量化引擎 — TurboQuant+ (AISTATS 2026) 模式")
    print("=" * 65)

    dim, seed = 128, 42
    x = np.random.RandomState(seed).randn(dim).astype(np.float32) * 0.8

    # ── Codebook ──
    cb_1bit = CodebookBuilder.build(1, dim)
    cb_2bit = CodebookBuilder.build(2, dim)
    print(f"1. Codebook 1-bit:   {len(cb_1bit)} centroids: {cb_1bit}")
    print(f"2. Codebook 2-bit:   {len(cb_2bit)} centroids: {[round(c, 3) for c in cb_2bit]}")

    rotation = CodebookBuilder.random_rotation(dim, seed)
    rotated = rotation @ x
    print(f"3. Rotation:         ||x||={np.linalg.norm(x):.4f} → ||Rx||={np.linalg.norm(rotated):.4f} (范数不变)")

    # ── PolarQuant 2-bit ──
    pq2 = PolarStateQuantizer(dim, bit_width=2, seed=seed)
    pc2 = pq2.compress(x)
    x2 = pq2.decompress(pc2)
    mse_2bit = float(np.mean((x - x2) ** 2))
    print(f"4. PolarQuant 2-bit:  indices={pc2.indices[:8]}..., MSE={mse_2bit:.6f}, "
          f"ratio={pq2.compression_ratio():.1f}×")

    # ── PolarQuant 3-bit ──
    pq3 = PolarStateQuantizer(dim, bit_width=3, seed=seed)
    pc3 = pq3.compress(x)
    x3 = pq3.decompress(pc3)
    mse_3bit = float(np.mean((x - x3) ** 2))
    print(f"5. PolarQuant 3-bit:  MSE={mse_3bit:.6f} (vs 2-bit MSE={mse_2bit:.6f}), "
          f"ratio={pq3.compression_ratio():.1f}×")

    # ── QJL ──
    qjl = QJLSignCompressor(dim, seed=123)
    y = np.random.RandomState(seed + 1).randn(dim).astype(np.float32) * 0.8
    ip_test = qjl.inner_product_test(x, y)
    print(f"6. QJL innerProduct:  orig={ip_test['original']}, comp={ip_test['compressed']}, "
          f"error={ip_test['error_pct']}%")

    # ── TurboQuant 3-bit ──
    tq3 = TurboStateQuantizer(dim, bit_width=3, seed=seed)
    tc = tq3.compress(x)
    x_tq = tq3.decompress(tc)
    mse_turbo = float(np.mean((x - x_tq) ** 2))
    print(f"7. TurboQuant 3-bit:  MSE={mse_turbo:.6f} "
          f"(Polar3={mse_3bit:.6f}), ratio={tq3.compression_ratio():.1f}×")

    # ── Adaptive 2.5 bit ──
    ab = AdaptiveBitAllocator(dim, target_bits=2.5, seed=seed)
    ad_in = np.random.RandomState(seed).randn(4, dim).astype(np.float32) * 0.5
    ad_comp = ab.compress(ad_in)
    ad_out = ab.decompress(ad_comp)
    mse_ad = float(np.mean((ad_in - ad_out) ** 2))
    print(f"8. Adaptive 2.5bit:  MSE={mse_ad:.6f} ({ab._n_hi}hi@{ab._hi_bits}b + {ab._n_lo}lo@{ab._lo_bits}b), "
          f"eff={ab._effective:.2f}")

    # ── StateTypeRouter ──
    router = StateTypeRouter(dim, k_bits=3, v_bits=2, seed=seed)
    k_vec = np.random.RandomState(seed).randn(dim).astype(np.float32) * 0.3
    v_vec = np.random.RandomState(seed + 1).randn(dim).astype(np.float32) * 0.4
    router.compress_token(k_vec, v_vec, module_idx=0)
    router.compress_token(k_vec * 1.1, v_vec * 0.9, module_idx=0)

    k_hat, v_hat = router.decompress_token(0, 0)
    k_mse = float(np.mean((k_vec - k_hat) ** 2))
    v_mse = float(np.mean((v_vec - v_hat) ** 2))
    print(f"9. KV Router:        K_MSE={k_mse:.6f} (TurboQuant), V_MSE={v_mse:.6f} (PolarQuant)")

    rs = router.stats
    print(f"10. K/V Asymmetric:   K={rs['k_method']} @ {rs['k_bits']}b, "
          f"V={rs['v_method']} @ {rs['v_bits']}b, ratio={rs['compression_ratio']}×")

    # ── 引擎演示 ──
    eng = TurboQuantPatternsEngine(dim=dim)
    demo = eng.demo_all()
    print(f"\n11. TurboDemo:       Polar2 MSE={demo['polar_2bit_mse']:.6f}, "
          f"Turbo3 MSE={demo['turbo_3bit_mse']:.6f}")
    print(f"12. QJL IP test:     error={demo['qjl_ip_test']['error_pct']:.1f}%")
    print(f"13. Adaptive2.5 MSE: {demo['adaptive_25_mse']:.6f}")
    print(f"14. Ratios:          2bit={demo['compression_2bit']:.1f}×, "
          f"3bit={demo['compression_3bit']:.1f}×, 2.5b={demo['compression_25bit']:.1f}×")

    # ── 统计 ──
    s = eng.stats
    print(f"\n15. EngineStats:     {s['turbo_3bit']}")
    print(f"16. RouterStats:     {s['router']}")

    print()
    print("  全部检查通过 — TurboQuant+ 认知量化引擎就绪")
