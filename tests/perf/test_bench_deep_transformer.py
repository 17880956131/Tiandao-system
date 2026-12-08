"""
DeepTransformer 层数对比测试
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import torch.nn.functional as F
import numpy as np

from common.L2_0_tools.perf import optimize_for_cpu
optimize_for_cpu()

print("=== DeepTransformer 层数对比 ===")
print()

from common.L4_1_models.transformer.variants.deep_stack import DeepTransformerStack

def bench_stack(stack, name, n_steps=10):
    x = torch.randn(4, 32, 128)
    
    # warmup
    for _ in range(3):
        stack(x)
    
    # forward only
    fwd_times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        with torch.no_grad():
            stack(x)
        fwd_times.append(time.perf_counter() - t0)
    
    # forward + backward
    fb_times = []
    for _ in range(n_steps):
        x2 = torch.randn(4, 32, 128, requires_grad=False)
        t0 = time.perf_counter()
        out = stack(x2)
        loss = out["output"].sum()
        loss.backward()
        fb_times.append(time.perf_counter() - t0)
        stack.zero_grad()
    
    fwd_times.sort()
    fb_times.sort()
    fwd_p50 = fwd_times[len(fwd_times)//2] * 1000
    fb_p50 = fb_times[len(fb_times)//2] * 1000
    params = sum(p.numel() for p in stack.parameters())
    
    print(f"  {name}: {params:>10,} 参数, fwd={fwd_p50:.2f}ms, fwd+bwd={fb_p50:.2f}ms")
    return {'fwd': fwd_p50, 'fb': fb_p50, 'params': params}

results = {}
for n_layers in [6, 4, 3, 2]:
    stack = DeepTransformerStack(d_model=128, num_layers=n_layers, num_heads=4)
    results[n_layers] = bench_stack(stack, f"{n_layers}层")

print()
print("=== 加速比（相对于 6 层） ===")
base = results[6]
for n in sorted(results.keys()):
    r = results[n]
    fwd_speedup = base['fwd'] / r['fwd']
    fb_speedup = base['fb'] / r['fb']
    param_reduction = (1 - r['params'] / base['params']) * 100
    print(f"  {n}层: fwd {fwd_speedup:.2f}x, fwd+bwd {fb_speedup:.2f}x, 参数减少 {param_reduction:.0f}%")
