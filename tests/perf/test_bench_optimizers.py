"""
优化器对比测试：AdamW vs SGD vs Adam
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

def create_optimizer(kind, lr=0.001):
    """创建不同类型的优化器"""
    # 获取所有可训练参数
    param_groups = []
    for name, param in orch.model.named_parameters():
        if param.requires_grad:
            param_groups.append(param)
    # 加上其他可训练组件
    for comp_name, comp in getattr(orch, '_trainable_parts_dict', {}).items():
        if comp is not orch.model and hasattr(comp, 'named_parameters'):
            for name, param in comp.named_parameters():
                if param.requires_grad:
                    param_groups.append(param)
    
    if kind == 'SGD':
        return torch.optim.SGD(param_groups, lr=lr, momentum=0.9, weight_decay=1e-5)
    elif kind == 'Adam':
        return torch.optim.Adam(param_groups, lr=lr, betas=(0.9, 0.999), weight_decay=1e-5)
    elif kind == 'AdamW':
        return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), weight_decay=1e-5)
    else:
        raise ValueError(f"Unknown optimizer: {kind}")

def bench_optimizer(opt, batch_size=4, n_steps=10):
    """测试优化器性能"""
    # warmup
    for i in range(2):
        batch = torch.randint(0, 800, (batch_size, 32))
        out = orch.model.lm_forward(batch, return_hidden=True)
        logits = out['logits'] if isinstance(out, dict) else out[0]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()
    
    # 分阶段计时
    fwd_times = []
    bwd_times = []
    opt_times = []
    
    for step in range(n_steps):
        batch = torch.randint(0, 800, (batch_size, 32))
        
        # 前向
        t0 = time.perf_counter()
        out = orch.model.lm_forward(batch, return_hidden=True)
        logits = out['logits'] if isinstance(out, dict) else out[0]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
        fwd_times.append(time.perf_counter() - t0)
        
        # 反向
        t0 = time.perf_counter()
        loss.backward()
        bwd_times.append(time.perf_counter() - t0)
        
        # 优化器
        t0 = time.perf_counter()
        opt.step()
        opt.zero_grad()
        opt_times.append(time.perf_counter() - t0)
    
    def avg(arr):
        arr.sort()
        return np.mean(arr) * 1000
    
    fwd_ms = avg(fwd_times)
    bwd_ms = avg(bwd_times)
    opt_ms = avg(opt_times)
    total_ms = fwd_ms + bwd_ms + opt_ms
    
    return {
        'fwd_ms': fwd_ms,
        'bwd_ms': bwd_ms,
        'opt_ms': opt_ms,
        'total_ms': total_ms,
        'opt_pct': opt_ms / total_ms * 100,
    }

print()
print("=== 优化器对比 (batch_size=4) ===")
for opt_kind in ['SGD', 'Adam', 'AdamW']:
    opt = create_optimizer(opt_kind)
    r = bench_optimizer(opt, batch_size=4, n_steps=5)
    print(f"\n  {opt_kind}:")
    print(f"    前向传播:  {r['fwd_ms']:.2f} ms")
    print(f"    反向传播:  {r['bwd_ms']:.2f} ms")
    print(f"    优化器:    {r['opt_ms']:.2f} ms ({r['opt_pct']:.1f}%)")
    print(f"    总计:      {r['total_ms']:.2f} ms")

# 计算加速比
print()
print("=== 加速比（相对于 AdamW） ===")
opt_adamw = create_optimizer('AdamW')
r_adamw = bench_optimizer(opt_adamw, batch_size=4, n_steps=5)

for opt_kind in ['SGD', 'Adam', 'AdamW']:
    opt = create_optimizer(opt_kind)
    r = bench_optimizer(opt, batch_size=4, n_steps=5)
    speedup = r_adamw['total_ms'] / r['total_ms']
    print(f"  {opt_kind}: {speedup:.2f}x 速度 ({r['total_ms']:.1f}ms vs AdamW {r_adamw['total_ms']:.1f}ms)")
