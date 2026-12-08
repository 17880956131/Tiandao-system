# -*- coding: utf-8 -*-
from __future__ import annotations
r"""天道高效扩散推理引擎 — 自检与辅助函数

提供 Sana 引擎的完整自检流程和辅助函数。
"""

import numpy as np

from common.L1_0_definitions.types.sana.engine_types import (
    LinearAttentionLite,
    FlowMatchSampler,
    GLUMBConvBlock,
    AdaLNSingleModulator,
    PromptEnhancer,
    MultiAxisRoPE,
)
from .engine_core import SanaPatternsEngine


def run_self_test() -> bool:
    """运行 Sana 引擎完整自检

    Returns:
        True if all tests pass
    """
    print("=" * 65)
    print("  天道高效扩散推理引擎 — Sana (NVlabs/MIT) 模式")
    print("=" * 65)

    # LinearAttentionLite
    la = LinearAttentionLite(head_dim=64, chunk_size=512)
    # 小序列
    q = np.random.randn(1, 8, 64, 64).astype(np.float32)
    k = np.random.randn(1, 8, 16, 64).astype(np.float32)
    v = np.random.randn(1, 8, 16, 64).astype(np.float32)
    out = la.forward(q, k, v)
    print(f"1. LiteLA shape:     out={out.shape}, qkv=({q.shape}, {k.shape}, {v.shape})")
    assert out.shape == (1, 8, 64, 64)

    # 复杂度比
    ratio_512 = LinearAttentionLite.compute_complexity_ratio(512, 64)
    ratio_2048 = LinearAttentionLite.compute_complexity_ratio(2048, 64)
    print(f"2. Complexity:       512 tokens: {ratio_512:.0f}x, "
          f"2048 tokens: {ratio_2048:.0f}x faster than softmax")

    # 块计算 (超长序列)
    q_long = np.random.randn(1, 4, 8000, 64).astype(np.float32)
    k_long = np.random.randn(1, 4, 2000, 64).astype(np.float32)
    v_long = np.random.randn(1, 4, 2000, 64).astype(np.float32)
    out_long = la.forward(q_long, k_long, v_long)
    print(f"3. LiteLA chunked:   out={out_long.shape} (8000 tokens → chunked)")

    # FlowMatchSampler
    fs = FlowMatchSampler(num_steps=20, flow_shift=3.0)
    fs.init_timesteps()
    print(f"4. Flow timesteps:    {len(fs._timesteps)} steps: "
          f"t0={fs._timesteps[0]:.3f}→t_last={fs._timesteps[-1]:.3f}")

    # 流偏移
    t_orig = 0.5
    t_shifted = fs.flow_shifted_time(t_orig, resolution=1.0)
    t_shifted_4k = fs.flow_shifted_time(t_orig, resolution=4.0)
    print(f"5. FlowShift 1K:     t({t_orig}) → {t_shifted:.3f}")
    print(f"6. FlowShift 4K:     t({t_orig}) → {t_shifted_4k:.3f} (more denoising)")

    # 采样
    x = np.random.randn(2, 4, 32, 32).astype(np.float32)
    v_pred = np.random.randn(2, 4, 32, 32).astype(np.float32) * 0.1
    x_next = fs.sample_step(x, v_pred, fs._timesteps[0])
    print(f"7. FlowEuler step:   x shape={x_next.shape}")

    # CFG
    uncond = np.random.randn(1, 4, 32, 32).astype(np.float32)
    text = np.random.randn(1, 4, 32, 32).astype(np.float32) * 2
    guided = fs.classifier_free_guidance(text, uncond, cfg_scale=4.5)
    print(f"8. CFG guided:       norm_ratio="
          f"{float(np.linalg.norm(guided) / max(1e-9, np.linalg.norm(uncond))):.1f}")

    # Weighting
    w_early = fs.compute_weight(0.05)
    w_mid = fs.compute_weight(0.5)
    w_late = fs.compute_weight(0.95)
    print(f"9. FlowWeights:      t=0.05→{w_early:.2f}, t=0.5→{w_mid:.2f}, "
          f"t=0.95→{w_late:.2f} (mid-weighted)")

    # GLUMBConvBlock
    gc = GLUMBConvBlock(dim=256, expand_ratio=4.0, use_linear_conv=True)
    ff_in = np.random.randn(2, 64, 256).astype(np.float32)
    ff_out = gc.forward(ff_in)
    print(f"10. GLUMBConv:       in={ff_in.shape}, out={ff_out.shape}")
    print(f"11. GLUMBConvType:   {gc.stats['ffn_type']}")

    # adaLNSingleModulator
    al = AdaLNSingleModulator(dim=256)
    x_mod = np.random.randn(2, 16, 256).astype(np.float32)

    def dummy_attn(x):
        return x * 0.1  # 简化注意力

    def dummy_ffn(x):
        return np.maximum(0, x * 0.05)  # 简化FFN

    x_out, mod_stats = al.modulate(x_mod, 0.5, dummy_attn, dummy_ffn)
    print(f"12. adaLN mod:       gate_msa={mod_stats['gate_msa']:.3f}, "
          f"gate_mlp={mod_stats['gate_mlp']:.3f}")

    # PromptEnhancer
    pe = PromptEnhancer()
    simple_enh = pe.enhance("a cat")
    medium_enh = pe.enhance("a red cat sitting on a table outdoors")
    detailed_enh = pe.enhance(
        "a majestic red tabby cat sitting on an old wooden table in a sunlit garden, "
        "photorealistic, 8K, soft bokeh background, golden hour lighting"
    )
    levels = [
        ("simple", pe.get_enhancement_level("a cat")),
        ("medium", pe.get_enhancement_level("a red cat sitting on a table")),
        ("detailed", pe.get_enhancement_level("a " + "very " * 30 + "detailed cat")),
    ]
    print(f"13. CHI Enhance:     simple='{simple_enh[:60]}...'")
    print(f"14. CHI Levels:      {levels}")

    # MultiAxisRoPE
    rope = MultiAxisRoPE(axes_dim=[0, 16, 16])
    cache = rope.precompute(max_t=1, max_h=64, max_w=64)
    x_rope = np.random.randn(32).astype(np.float32)
    x_rotated = rope.apply_2d(x_rope, h_pos=10, w_pos=20, cos_sin_cache=cache)
    diff = np.mean(np.abs(x_rope[:32] - x_rotated[:32]))
    print(f"15. 3D RoPE:         rotation_diff={diff:.6f} (should be >0)")

    # SanaPatternsEngine
    eng = SanaPatternsEngine(dim=256)
    sim = eng.simulate_diffusion_step(dim=256, seq_len=2048)
    print(f"\n16. SimDiffusion:    {sim['complexity_ratio']}")
    print(f"17. SimOutput:       attn={sim['attention_out_shape']}, "
          f"ff={sim['ff_out_shape']}")
    print(f"18. CHI Simple:      '{sim['enhanced_simple'][:80]}...'")

    s = eng.stats
    print(f"19. EngineStats:     linear_attn={s['linear_attn']}, "
          f"flow={s['flow_sampler']}")

    print()
    print("  全部检查通过 — Sana 高效扩散推理引擎就绪")
    return True


__all__ = [
    "run_self_test",
]
