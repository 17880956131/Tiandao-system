"""
训练速度对比测试：普通模式 vs 快速模式
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import numpy as np

# 应用 CPU 优化
from common.L2_0_tools.perf import optimize_for_cpu
optimize_for_cpu()

print("=== 初始化 SelfEvolvingOrchestrator ===")
from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

orch = SelfEvolvingOrchestrator(load_existing=False)
report = orch.bootstrap()
print(f"参数: {orch.model.architecture_spec['total_params']:,}")
print()

def bench_train_step(n_steps=5):
    """测量 n_steps 训练步的平均耗时"""
    # warmup
    for i in range(2):
        result = orch.train_step("测试训练语料")
    
    # 正式测量
    latencies = []
    for i in range(n_steps):
        t0 = time.perf_counter()
        result = orch.train_step("测试训练语料人工智能深度学习认知科学")
        latencies.append((time.perf_counter() - t0) * 1000)  # ms
    
    latencies.sort()
    return {
        'p50': latencies[len(latencies)//2],
        'mean': np.mean(latencies),
        'min': latencies[0],
        'max': latencies[-1],
        'n_steps': n_steps,
    }

# 模式1：普通模式（从 yaml 配置读取，默认 fast_training_mode=false）
print("=== 模式1：普通模式（完整损失） ===")
# 确保配置中 fast_training_mode = false
orch._yaml_config.setdefault('performance', {})
orch._yaml_config['performance']['fast_training_mode'] = False
orch._yaml_config['performance']['skip_auxiliary_losses'] = False
orch._train_step_counter = 0

result_normal = bench_train_step(5)
print(f"  P50:  {result_normal['p50']:.1f} ms/step")
print(f"  mean: {result_normal['mean']:.1f} ms/step")
print(f"  min:  {result_normal['min']:.1f} ms/step")
print(f"  max:  {result_normal['max']:.1f} ms/step")

print()

# 模式2：快速模式（关闭辅助损失）
print("=== 模式2：快速模式（仅核心损失） ===")
orch._yaml_config['performance']['fast_training_mode'] = True
orch._yaml_config['performance']['skip_auxiliary_losses'] = True
orch._train_step_counter = 0

result_fast = bench_train_step(5)
print(f"  P50:  {result_fast['p50']:.1f} ms/step")
print(f"  mean: {result_fast['mean']:.1f} ms/step")
print(f"  min:  {result_fast['min']:.1f} ms/step")
print(f"  max:  {result_fast['max']:.1f} ms/step")

print()
print("=== 加速比总结 ===")
speedup_p50 = result_normal['p50'] / result_fast['p50']
speedup_mean = result_normal['mean'] / result_fast['mean']
print(f"  P50 加速比:  {speedup_p50:.2f}x")
print(f"  mean 加速比: {speedup_mean:.2f}x")
print(f"  时间节省:    {(1 - result_fast['p50']/result_normal['p50'])*100:.1f}%")
