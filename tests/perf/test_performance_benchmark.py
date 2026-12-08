"""
P3-F6 v4: 全脑逐模块推理 + 训练纯计算时间基准测试

测量范围:
  Part 1: 核心模型完整前向 (model.forward / lm_forward) + 叶子模块单体
  Part 2: 27个扩展模块逐个推理
  Part 3: 5阶段训练纯计算（预注入fake sensor，消除I/O）
"""

import sys, os, time, logging, json
sys.path.insert(0, "src")

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import torch.nn.functional as F
import numpy as np
import psutil

process = psutil.Process()


import logging
_logger = logging.getLogger(__name__)
def measure(name, fn, warmup=2, bench=10):
    for _ in range(warmup):
        fn()
    latencies = []
    for _ in range(bench):
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000)
    latencies.sort()
    return {"module": name, "p50_ms": round(latencies[len(latencies)//2], 2),
            "mean_ms": round(np.mean(latencies), 2)}


def bench_core_model(orch):
    """核心模型完整前向 + 叶子模块单体"""
    model = orch.model
    L = model.layers
    d = model.d_model
    results = []

    with torch.no_grad():
        x  = torch.randint(0, 800, (1, 32))
        v  = torch.randn(1, 3, 64, 64)
        a  = torch.randn(1, 1, 1600)
        s  = torch.randn(1, model.sensory_dim)

        # 叶子模块单体
        results.append(measure("embedding (820x128)",              lambda: L["embedding"](x)))
        results.append(measure("conv2d (3->32, kernel=3)",        lambda: L["vision_encoder"][0](v)))
        results.append(measure("conv1d (1->32, kernel=8,stride=4)", lambda: L["audio_encoder"][0](a)))
        results.append(measure("lm_head (128x821)",                lambda: L["lm_head"](torch.randn(1,32,d))))
        results.append(measure("sensory_encoder (256->128->128)",  lambda: L["sensory_encoder"](s)))
        ec = L["sensory_encoder"](s)
        results.append(measure("sensory_decoder (128->128->256)",  lambda: L["sensory_decoder"](ec)))

        # 核心编码器子层
        enc = L["core_encoder"]
        emb = L["embedding"](x)
        results.append(measure("FourHeadAttention (d=128,h=2)",   lambda: enc["fha"](emb)))
        attn = enc["fha"](emb)
        h1 = enc["norm1"](emb + enc["dropout"](attn))
        results.append(measure("FFN (128->512->128,GELU)",        lambda: enc["ff2"](enc["act"](enc["ff1"](h1)))))

        # MoE experts
        if "moe" in L:
            mg = L["moe_gate"]
            h = torch.randn(1,32,d)
            results.append(measure("moe_gate (128x2)",            lambda: torch.softmax(mg(h.mean(dim=1)), dim=-1)))
            results.append(measure("moe_expert_0 (128->512->128)", lambda: L["moe"][0](h)))

        # 完整前向（两个版本）
        results.append(measure("model.forward(仅语言)",           lambda: model.forward(x)))
        results.append(measure("model.lm_forward(语言+视觉+音频)", lambda: model.lm_forward(x, sensory_context=v, audio_context=a, return_hidden=True)))

    return results


def bench_extension_modules(orch):
    """扩展模块逐个推理（try/except 保护）"""
    ext = getattr(orch, "_extension_modules", {})
    model = orch.model
    d = model.d_model
    results = []

    v   = torch.randn(1, 3, 64, 64)
    v32 = F.interpolate(v, size=(32,32), mode='bilinear')
    t   = torch.randn(1, 64)
    h   = torch.randn(1, 32, d)
    x256 = torch.randn(1, 256)

    def safe_measure(name, fn):
        try:
            results.append(measure(name, fn))
        except Exception as e:
            _logger.debug("safe_measure 操作失败: %s", e)  # 模块无 forward() 或接口不兼容

    with torch.no_grad():
        gv = getattr(orch, "vision_model", None) or ext.get("vision_encoder")
        if gv:
            if hasattr(gv, 'encode'):
                safe_measure("GenVisionEncoder.encode (754K)", lambda: gv.encode(v))
            elif hasattr(gv, 'encode_image'):
                safe_measure("GenVisionEncoder.encode_image(754K)", lambda: gv.encode_image(v))

        te = getattr(orch, "touch_model", None) or ext.get("touch_encoder") or getattr(orch, "touch_encoder", None)
        if te:
            tb = torch.cat([t, t], dim=0)
            safe_measure("TouchEncoder (58K,BatchNorm)", lambda: te(tb))

        snn = getattr(orch, "snn", None)
        if snn and hasattr(snn, "pulse_encoder"):
            pe = snn.pulse_encoder
            safe_measure("PulseEncoder.input_proj (64x128)", lambda: pe.input_projection(t))
        if snn and hasattr(snn, "spiking_models"):
            sv = getattr(snn.spiking_models, "vision", None)
            if sv: safe_measure("SpikingCNN (224K,32x32->10)", lambda: sv(v32))

        br = getattr(orch, "bridge", None) or ext.get("consciousness_bridge")
        if br: safe_measure("ConsciousnessBridge (137K)", lambda: br(h))

        dt = ext.get("deep_transformer")
        if dt: safe_measure("DeepTransformerStack (1.3M)", lambda: dt(h))

        us = ext.get("universal_subspace")
        if us: safe_measure("UniversalSubspace (634K)", lambda: us(h))

        je = ext.get("jepa_encoder")
        if je: safe_measure("JEPAEncoder (149K)", lambda: je(x256))

        H = getattr(orch, "H", None)
        if H: safe_measure("HilbertSpace (64D born概率)", lambda: H.born_probabilities())

        # 小模块
        for key, label in [
            ("horizontal_liquid", "HorizontalLiquid (17K)"),
            ("vertical_liquid", "VerticalLiquid (13K)"),
            ("liquid_coordination", "LiquidCoordination (7K)"),
            ("liquid_cognitive_bridge", "LiquidCognitiveBridge (33K)"),
            ("brain_fluid", "BrainFluidOrch (116K)"),
            ("four_head_attention", "FourHeadAttention(ext) (85K)"),
            ("stdp_learning", "STDPLearningRule (16K)"),
            ("cerebellum", "Cerebellum (41K)"),
            ("motor_cortex", "MotorCortex (24K)"),
            ("sleep_consolidation", "SleepConsolidation (17K)"),
            ("dream_time_model", "DreamTimeModel (9K)"),
            ("thalamus", "Thalamus (4K)"),
            ("basal_ganglia", "BasalGanglia (21K)"),
            ("amygdala", "Amygdala (3K)"),
            ("cerebellum_cmac", "CerebellumCMAC (33K)"),
            ("dopamine", "Dopamine (1K)"),
            ("snn_processor", "SNNProcessor (128K)"),
        ]:
            mod = ext.get(key)
            if mod is not None and isinstance(mod, torch.nn.Module):
                safe_measure(label, lambda m=mod: m(h))

    return results


def bench_training_pure_compute(orch):
    """训练纯计算——fake sensor消除I/O"""
    phases = getattr(orch, "_yaml_config", {}).get("phases", [])
    v = torch.randn(1, 3, 64, 64)
    a = torch.randn(1, 1, 1600)
    t = torch.randn(1, 64)
    total = sum(p.numel() for pg in orch.optimizer.param_groups for p in pg["params"])

    results = []
    for pi, ph in enumerate(phases):
        orch._phase_index = pi
        orch._current_phase = ph.get("name")
        orch._current_phase_weights = ph.get("loss_weights", {})
        orch._sensory_context = v
        orch._audio_context = a
        orch._touch_context = t
        lats = []
        for _ in range(3):
            orch.optimizer.zero_grad()
            t0 = time.perf_counter()
            _ = orch.train_step("基准测试")
            lats.append((time.perf_counter() - t0) * 1000)
        lats.sort()
        results.append({"phase": ph.get("name"), "p50_ms": round(lats[1],1),
                        "min_ms": round(min(lats),1), "max_ms": round(max(lats),1),
                        "losses": list(ph.get("loss_weights",{}).keys())})
    return results, total


def main():
    print("=" * 65)
    print("P3-F6 v4: 全脑逐模块推理 + 训练纯计算基准")
    print("=" * 65)

    from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator
    orch = SelfEvolvingOrchestrator(load_existing=False)
    orch.bootstrap(from_seed=42)
    time.sleep(0.3)

    # ══ Part 1 ══
    print("\n── Part 1: 核心模型 (SelfAssemblingModel) ──")
    c = bench_core_model(orch)
    for r in c:
        print(f"  {r['module']:<46} P50={r['p50_ms']:>6.1f}ms  mean={r['mean_ms']:>6.1f}ms")
    print(f"  {'核心模型模块数':<46} = {len(c)}")

    # ══ Part 2 ══
    print("\n── Part 2: 扩展模块 (_extension_modules) ──")
    e = bench_extension_modules(orch)
    for r in e:
        print(f"  {r['module']:<46} P50={r['p50_ms']:>6.1f}ms  mean={r['mean_ms']:>6.1f}ms")
    print(f"  {'扩展模块数':<46} = {len(e)}")

    # ══ Part 3 ══
    print("\n── Part 3: 训练纯计算 (无传感器I/O) ──")
    tr, tp = bench_training_pure_compute(orch)
    for r in tr:
        ls = ",".join(r["losses"][:2])
        print(f"  {r['phase']:<28} P50={r['p50_ms']:>6.0f}ms  min={r['min_ms']:>5.0f}ms  max={r['max_ms']:>5.0f}ms  [{ls}...]")

    # ══ 汇总 ══
    ram = process.memory_info().rss / 1024 / 1024
    print(f"\n{'='*65}")
    print("全脑性能基准汇总")
    print(f"  硬件: CPU | 内存: {ram:.0f}MB | 总可训练参数: {tp:,}")
    print(f"  核心模型: {len(c)} 子模块 | 扩展模块: {len(e)} 子模块 | 合计: {len(c)+len(e)} 模块")
    print(f"  训练单步最快: {min(r['min_ms'] for r in tr):.0f}ms | 最慢: {max(r['max_ms'] for r in tr):.0f}ms")
    print(f"  全脑推理: model.forward(仅语言) + 扩展模块(串行)")

    os.makedirs("data/benchmarks", exist_ok=True)
    with open("data/benchmarks/perf_v4_full_brain.json", "w", encoding="utf-8") as f:
        json.dump({"version":"v4_full_brain","timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "core_model":c,"extension_modules":e,"training":tr,"total_params":tp},f,ensure_ascii=False,indent=2)
    print(f"  基准: data/benchmarks/perf_v4_full_brain.json\n{'='*65}")


if __name__ == "__main__":
    main()
