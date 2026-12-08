"""
批量大小对比测试：batch_size=1 vs batch_size=4 的吞吐量
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import torch.nn.functional as F
import numpy as np

# 应用 CPU 优化
from common.L2_0_tools.perf import optimize_for_cpu
optimize_for_cpu()

print("=== 初始化 ===")
from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

orch = SelfEvolvingOrchestrator(load_existing=False)
report = orch.bootstrap()
print(f"参数: {orch.model.architecture_spec['total_params']:,}")

# 准备不同 batch 的数据
texts = [
    "人工智能深度学习认知科学",
    "神经网络机器学习自然语言",
    "计算机视觉图像处理识别",
    "知识图谱推理逻辑语义",
    "强化学习策略优化奖励",
    "迁移学习领域适应特征",
    "生成模型扩散采样噪声",
    "注意力机制变换器编码",
]

def bench_batch(batch_size, n_steps=5):
    """测量 batch_size 下的吞吐量（每秒处理的 tokens 数）"""
    # warmup
    for i in range(2):
        batch = torch.randint(0, 800, (batch_size, 32))
        out = orch.model.lm_forward(batch, return_hidden=True)
        logits = out['logits'] if isinstance(out, dict) else out[0]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
        loss.backward()
        orch.optimizer.step()
        orch.optimizer.zero_grad()
    
    # 正式测量
    total_tokens = 0
    start_time = time.perf_counter()
    latencies = []
    
    for step in range(n_steps):
        t0 = time.perf_counter()
        batch = torch.randint(0, 800, (batch_size, 32))
        out = orch.model.lm_forward(batch, return_hidden=True)
        logits = out['logits'] if isinstance(out, dict) else out[0]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
        loss.backward()
        orch.optimizer.step()
        orch.optimizer.zero_grad()
        latencies.append(time.perf_counter() - t0)
        total_tokens += batch_size * 32
    
    total_time = time.perf_counter() - start_time
    tokens_per_sec = total_tokens / total_time
    
    latencies.sort()
    p50 = latencies[len(latencies)//2] * 1000
    
    return {
        'batch_size': batch_size,
        'p50_ms': p50,
        'tokens_per_sec': tokens_per_sec,
        'ms_per_step': p50,
        'ms_per_token': p50 / (batch_size * 32),
    }

print()
print("=== 批量大小对比 ===")
results = {}
for bs in [1, 2, 4, 8]:
    r = bench_batch(bs, n_steps=5)
    results[bs] = r
    print(f"  batch_size={bs:2d}: {r['ms_per_step']:7.2f}ms/step, "
          f"{r['tokens_per_sec']:7.1f} tokens/s, "
          f"{r['ms_per_token']:.3f}ms/token")

print()
print("=== 吞吐量加速比（相对于 batch=1） ===")
base_tps = results[1]['tokens_per_sec']
for bs in sorted(results.keys()):
    speedup = results[bs]['tokens_per_sec'] / base_tps
    print(f"  batch_size={bs:2d}: {speedup:.2f}x 吞吐量")
