"""
快速性能验证脚本：对比 CPU 优化前后的推理性能
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import numpy as np

def bench(name, fn, warmup=3, runs=10):
    for _ in range(warmup):
        fn()
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000)
    latencies.sort()
    p50 = latencies[len(latencies)//2]
    mean = np.mean(latencies)
    print(f"  {name}: P50={p50:.2f}ms, mean={mean:.2f}ms")
    return p50

print("=== 加载模型 ===")
from common.L4_0_engines.modeling import SelfAssemblingModel

model = SelfAssemblingModel(task='general')
spec = model.architecture_spec
print(f"参数: {spec['total_params']:,}")
print(f"层: {spec['layers']}")
print(f"线程数（优化前）: {torch.get_num_threads()}")

print()
print("=== 推理性能（优化前） ===")
L = model.layers
d = model.d_model

with torch.no_grad():
    x = torch.randint(0, 800, (1, 32))
    v = torch.randn(1, 3, 64, 64)
    a = torch.randn(1, 1, 1600)
    
    t1_emb = bench('embedding', lambda: L['embedding'](x))
    t1_fha = bench('FourHeadAttention', lambda: L['core_encoder']['fha'](torch.randn(1,32,d)))
    t1_lm = bench('model.forward(仅语言)', lambda: model.forward(x))
    t1_mm = bench('model.lm_forward(多模态)', lambda: model.lm_forward(x, sensory_context=v, audio_context=a, return_hidden=True))

print()
print("=== 应用 CPU 优化 ===")
from common.L2_0_tools.perf import optimize_for_cpu
settings = optimize_for_cpu()
print(f"线程数（优化后）: {torch.get_num_threads()}")
print(f"MKL-DNN: {settings.get('mkldnn_enabled')}")
print(f"矩阵精度: {settings.get('matmul_precision')}")

print()
print("=== 推理性能（优化后） ===")
with torch.no_grad():
    x = torch.randint(0, 800, (1, 32))
    v = torch.randn(1, 3, 64, 64)
    a = torch.randn(1, 1, 1600)
    
    t2_emb = bench('embedding', lambda: L['embedding'](x))
    t2_fha = bench('FourHeadAttention', lambda: L['core_encoder']['fha'](torch.randn(1,32,d)))
    t2_lm = bench('model.forward(仅语言)', lambda: model.forward(x))
    t2_mm = bench('model.lm_forward(多模态)', lambda: model.lm_forward(x, sensory_context=v, audio_context=a, return_hidden=True))

print()
print("=== 加速比总结 ===")
print(f"  Embedding:         {t1_emb/t2_emb:.2f}x")
print(f"  FourHeadAttention: {t1_fha/t2_fha:.2f}x")
print(f"  纯语言推理:        {t1_lm/t2_lm:.2f}x")
print(f"  多模态推理:        {t1_mm/t2_mm:.2f}x")
