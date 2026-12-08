"""
综合优化验证：所有优化组合后的总加速比
基线：无CPU优化 + batch=1 + AdamW
优化：CPU优化 + batch=4 + SGD
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import torch.nn.functional as F
import numpy as np

print("=" * 60)
print("综合优化验证")
print("=" * 60)

# ── 基线（无优化）──
print("\n📊 【基线】无CPU优化 + batch_size=1 + AdamW")
print("-" * 60)

# 重置环境变量到默认状态
import os
for var in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'MKLDNN_VERBOSE', 'KMP_AFFINITY']:
    if var in os.environ:
        del os.environ[var]

import importlib
import common.L2_0_tools.perf.cpu_optimization
importlib.reload(common.L2_0_tools.perf.cpu_optimization)

# 手动设置为默认值（不调用 optimize_for_cpu）
torch.set_num_threads(torch.get_num_threads())  # 保持默认

from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

orch = SelfEvolvingOrchestrator(load_existing=False)
report = orch.bootstrap()

# 基线优化器 = AdamW（系统默认就是）
base_opt = orch.optimizer

def benchmark(opt, batch_size, n_steps=10):
    for i in range(3):
        batch = torch.randint(0, 800, (batch_size, 32))
        out = orch.model.lm_forward(batch, return_hidden=True)
        logits = out['logits'] if isinstance(out, dict) else out[0]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()
    
    step_times = []
    for i in range(n_steps):
        batch = torch.randint(0, 800, (batch_size, 32))
        t0 = time.perf_counter()
        out = orch.model.lm_forward(batch, return_hidden=True)
        logits = out['logits'] if isinstance(out, dict) else out[0]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()
        step_times.append(time.perf_counter() - t0)
    
    step_times.sort()
    p50_ms = step_times[len(step_times)//2] * 1000
    tokens_per_sec = (batch_size * 32) / (p50_ms / 1000)
    return p50_ms, tokens_per_sec

base_p50, base_tps = benchmark(base_opt, batch_size=1, n_steps=8)
print(f"  P50 单步耗时: {base_p50:.2f} ms")
print(f"  吞吐量:       {base_tps:.0f} tokens/s")

# ── 优化1：仅 CPU 优化 ──
print("\n📊 【优化1】CPU优化 + batch_size=1 + AdamW")
print("-" * 60)

from common.L2_0_tools.perf import optimize_for_cpu
cpu_settings = optimize_for_cpu()
print(f"  线程数: {cpu_settings.get('num_threads')}")
print(f"  MKL-DNN: {cpu_settings.get('mkldnn_enabled')}")

opt1_p50, opt1_tps = benchmark(base_opt, batch_size=1, n_steps=8)
print(f"  P50 单步耗时: {opt1_p50:.2f} ms")
print(f"  吞吐量:       {opt1_tps:.0f} tokens/s")
print(f"  加速比:       {base_tps/opt1_tps:.2f}x")

# ── 优化2：CPU优化 + batch_size=4 ──
print("\n📊 【优化2】CPU优化 + batch_size=4 + AdamW")
print("-" * 60)
opt2_p50, opt2_tps = benchmark(base_opt, batch_size=4, n_steps=8)
print(f"  P50 单步耗时: {opt2_p50:.2f} ms")
print(f"  吞吐量:       {opt2_tps:.0f} tokens/s")
print(f"  加速比:       {base_tps/opt2_tps:.2f}x")

# ── 优化3：全部优化（CPU + batch=4 + SGD）──
print("\n📊 【优化3】CPU优化 + batch_size=4 + SGD")
print("-" * 60)

# 创建 SGD 优化器
all_params = []
for name, param in orch.model.named_parameters():
    if param.requires_grad:
        all_params.append(param)
for comp_name in ['consciousness_bridge', 'vision_encoder', 'four_head_attention',
                   'universal_subspace', 'deep_transformer']:
    comp = getattr(orch, comp_name, None)
    if comp is not None and hasattr(comp, 'parameters'):
        for p in comp.parameters():
            if p.requires_grad:
                all_params.append(p)

sgd_opt = torch.optim.SGD(all_params, lr=0.001, momentum=0.9, weight_decay=1e-5)

opt3_p50, opt3_tps = benchmark(sgd_opt, batch_size=4, n_steps=8)
print(f"  P50 单步耗时: {opt3_p50:.2f} ms")
print(f"  吞吐量:       {opt3_tps:.0f} tokens/s")
print(f"  加速比:       {base_tps/opt3_tps:.2f}x")

# ── 总结 ──
print("\n" + "=" * 60)
print("📈 总结：总加速比")
print("=" * 60)
print(f"  基线 (无优化):      {base_tps:6.0f} tokens/s  (1.00x)")
print(f"  + CPU优化:          {opt1_tps:6.0f} tokens/s  ({opt1_tps/base_tps:.2f}x)")
print(f"  + batch_size=4:     {opt2_tps:6.0f} tokens/s  ({opt2_tps/base_tps:.2f}x)")
print(f"  + SGD优化器:        {opt3_tps:6.0f} tokens/s  ({opt3_tps/base_tps:.2f}x)")
print()
print(f"  最终总加速: {opt3_tps/base_tps:.2f}x 吞吐量提升")
