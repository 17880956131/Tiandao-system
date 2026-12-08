"""
训练性能剖析：找出训练一步中各阶段的时间占比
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

text = "人工智能深度学习认知科学神经网络机器学习"

# 给关键方法打桩计时
timings = {}

import logging
_logger = logging.getLogger(__name__)
def timeit(name, func, *args, **kwargs):
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    timings[name] = timings.get(name, 0) + (time.perf_counter() - t0)
    return result

# 手动执行一次完整的训练步骤并剖析
print()
print("=== 训练步骤剖析 ===")

# 重置优化器梯度
orch.optimizer.zero_grad()

# 阶段0：预处理
t_total_start = time.perf_counter()
t0 = time.perf_counter()
try:
    x = torch.tensor([orch._tokenize(text)], dtype=torch.long)
except Exception:
    x = torch.randint(0, 800, (1, 32))
t_prep = time.perf_counter() - t0

# 阶段1：前向传播
t0 = time.perf_counter()
out = orch.model.lm_forward(x, return_hidden=True)
if isinstance(out, dict):
    logits = out['logits']
    hidden = out.get('hidden_states', None)
elif isinstance(out, tuple):
    logits = out[0]
    hidden = out[1] if len(out) > 1 else None
else:
    logits = out
    hidden = None
t_forward = time.perf_counter() - t0

# 阶段2：损失计算
t0 = time.perf_counter()
loss_lm = F.cross_entropy(logits.view(-1, logits.size(-1)), x.view(-1))
loss_total = loss_lm
t_loss_lm = time.perf_counter() - t0

# 意识桥接损失
t0 = time.perf_counter()
try:
    if hidden is not None and hasattr(orch, 'consciousness_bridge') and orch.consciousness_bridge is not None:
        pooled = hidden.mean(dim=1) if hidden.dim() == 3 else hidden
        coh_pred, ent_pred = orch.consciousness_bridge(pooled)
        target_coh = torch.tensor(0.5, dtype=pooled.dtype, device=pooled.device)
        target_ent = torch.tensor(0.7, dtype=pooled.dtype, device=pooled.device)
        loss_bridge = F.mse_loss(coh_pred, target_coh) + F.mse_loss(ent_pred, target_ent)
        loss_total = loss_total + 0.15 * loss_bridge
except Exception as e:
    _logger.warning("模块操作失败: %s", e)
t_loss_bridge = time.perf_counter() - t0

# 概念对齐损失
t0 = time.perf_counter()
try:
    if hidden is not None and hasattr(orch, 'concept_projector') and orch.concept_projector is not None and hasattr(orch, 'H') and orch.H is not None:
        pooled = hidden.mean(dim=1) if hidden.dim() == 3 else hidden
        proj = orch.concept_projector(pooled)
        target_h = torch.tensor(orch.H, dtype=proj.dtype, device=proj.device)
        if proj.shape != target_h.shape:
            min_dim = min(proj.shape[-1], target_h.shape[-1])
            proj = proj[..., :min_dim]
            target_h = target_h[..., :min_dim]
        loss_concept = F.mse_loss(proj, target_h)
        loss_total = loss_total + 0.05 * loss_concept
except Exception as e:
    _logger.warning("模块操作失败: %s", e)
t_loss_concept = time.perf_counter() - t0

# 阶段3：反向传播
t0 = time.perf_counter()
loss_total.backward()
t_backward = time.perf_counter() - t0

# 阶段4：优化器步进
t0 = time.perf_counter()
orch.optimizer.step()
orch.optimizer.zero_grad()
t_optimizer = time.perf_counter() - t0

# 阶段5：认知矩阵更新（numpy，不参与梯度）
t0 = time.perf_counter()
try:
    if hidden is not None:
        feat = hidden.mean(dim=1).detach().cpu().numpy().flatten()
        if hasattr(orch, 'cognitive_matrix') and orch.cognitive_matrix is not None:
            orch.cognitive_matrix.update(text_feat=feat[:64])
            orch.cognitive_matrix.propagate_wave(steps=1)
except Exception as e:
    _logger.warning("模块操作失败: %s", e)
t_cognitive = time.perf_counter() - t0

t_total = time.perf_counter() - t_total_start

def fmt(ms, pct):
    bar = '█' * int(pct / 2) + '░' * (50 - int(pct / 2))
    return f"{bar} {ms:8.2f}ms ({pct:5.1f}%)"

print(f"  分词/预处理:   {fmt(t_prep*1000, t_prep/t_total*100)}")
print(f"  前向传播:       {fmt(t_forward*1000, t_forward/t_total*100)}")
print(f"  LM损失:         {fmt(t_loss_lm*1000, t_loss_lm/t_total*100)}")
print(f"  意识桥接损失:   {fmt(t_loss_bridge*1000, t_loss_bridge/t_total*100)}")
print(f"  概念对齐损失:   {fmt(t_loss_concept*1000, t_loss_concept/t_total*100)}")
print(f"  反向传播:       {fmt(t_backward*1000, t_backward/t_total*100)}")
print(f"  优化器步进:     {fmt(t_optimizer*1000, t_optimizer/t_total*100)}")
print(f"  认知矩阵更新:   {fmt(t_cognitive*1000, t_cognitive/t_total*100)}")
print(f"  ──────────────────────────────────────────────────────────")
print(f"  总计:           {t_total*1000:.2f}ms")

print()
print("=== 结论 ===")
stages = [
    ('前向传播', t_forward),
    ('反向传播', t_backward),
    ('优化器步进', t_optimizer),
    ('认知矩阵更新', t_cognitive),
]
stages.sort(key=lambda x: -x[1])
for name, t in stages[:3]:
    print(f"  {name}: {t/t_total*100:.1f}%")
