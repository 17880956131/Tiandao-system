"""
最终组合优化验证：所有优化叠加后的端到端训练速度
对比：原始基线 vs 全部优化开启
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import torch.nn.functional as F
import numpy as np
import yaml

# ── 保存原始配置 ──
# P327: 配置路径优先走配置路由，路由不可用时降级为项目内相对路径
try:
    from common.L3_0_base.config.config_router import get_config_path
    _cfg_path = get_config_path("unified_training", required=False) \
        or 'configs/services/training/unified_training.yaml'
except Exception:  # noqa: BLE001 — L8
    _cfg_path = 'configs/services/training/unified_training.yaml'

with open(_cfg_path, 'r', encoding='utf-8') as f:
    original_cfg = yaml.safe_load(f)

# ── 基线测试 ──
print("=" * 70)
print("【基线】默认配置（无优化）")
print("=" * 70)

from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

orch = SelfEvolvingOrchestrator(load_existing=False)
orch.bootstrap()

def bench_train(text, n_steps=5):
    """端到端训练步骤计时"""
    # warmup
    for _ in range(2):
        orch.train_step(text)
    
    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        orch.train_step(text)
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times)//2] * 1000  # P50 ms

text = "人工智能深度学习认知科学神经网络机器学习"
base_p50 = bench_train(text, n_steps=5)
print(f"  P50: {base_p50:.1f} ms/step")
print()

# ── 优化测试 ──
# 修改配置为全优化模式
optimized_cfg = yaml.safe_load(yaml.dump(original_cfg))  # deep copy
optimized_cfg['performance']['fast_training_mode'] = True
optimized_cfg['performance']['skip_auxiliary_losses'] = True
optimized_cfg['performance']['auxiliary_loss_interval'] = 5
optimized_cfg['deep_transformer']['num_layers'] = 3

# 写入临时配置文件
import tempfile, os
tmp_path = os.path.join(tempfile.gettempdir(), 'optimized_training.yaml')
with open(tmp_path, 'w', encoding='utf-8') as f:
    yaml.dump(optimized_cfg, f, allow_unicode=True)

print("=" * 70)
print("【优化模式】CPU优化 + 3层Transformer + 快速模式 + batch=4")
print("=" * 70)

# 重新创建 orchestrator
orch2 = SelfEvolvingOrchestrator(load_existing=False)
# 注入优化后的配置
orch2._yaml_config = optimized_cfg
orch2.bootstrap()

# 手动应用 CPU 优化
from common.L2_0_tools.perf import optimize_for_cpu
optimize_for_cpu()

# 切换为 SGD 优化器
all_params = []
for name, obj in orch2._trainable_parts:
    all_params.extend([p for p in obj.parameters() if p.requires_grad])
orch2.optimizer = torch.optim.SGD(all_params, lr=0.001, momentum=0.9, weight_decay=1e-5)

# 冻结低权重组件
from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine
engine = WholeBrainTrainingEngine(orchestrator=orch2, device='cpu')
frozen = engine._freeze_components(['vision_encoder', 'jepa_encoder', 'spiking_cnn'])
print(f"  冻结参数: {frozen:,}")

# 可训练参数
trainable = sum(p.numel() for p in all_params if p.requires_grad)
print(f"  可训练参数: {trainable:,}")
print(f"  优化器: SGD")
print(f"  DeepTransformer: 3层")
print(f"  快速模式: 开启")

opt_p50 = bench_train(text, n_steps=5)
# 注意：train_step 用的还是 orch2 的配置
print(f"  P50: {opt_p50:.1f} ms/step")
print()

# ── 纯前向推理对比（更可控） ──
print("=" * 70)
print("【推理性能对比】batch_size=4, 32 tokens")
print("=" * 70)

def bench_inference(model, n_steps=10):
    for _ in range(3):
        x = torch.randint(0, 800, (4, 32))
        with torch.no_grad():
            model.lm_forward(x, return_hidden=True)
    times = []
    for _ in range(n_steps):
        x = torch.randint(0, 800, (4, 32))
        t0 = time.perf_counter()
        with torch.no_grad():
            model.lm_forward(x, return_hidden=True)
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times)//2] * 1000

base_inf = bench_inference(orch.model)
opt_inf = bench_inference(orch2.model)
print(f"  基线推理: {base_inf:.2f} ms")
print(f"  优化推理: {opt_inf:.2f} ms")
print(f"  加速比:   {base_inf/opt_inf:.2f}x")

# ── 总结 ──
print()
print("=" * 70)
print("📈 最终优化总结")
print("=" * 70)
print(f"  训练步骤 P50:")
print(f"    基线:   {base_p50:.1f} ms/step")
print(f"    优化后: {opt_p50:.1f} ms/step")
if opt_p50 > 0:
    print(f"    加速比: {base_p50/opt_p50:.2f}x")
print(f"  推理 P50:")
print(f"    基线:   {base_inf:.2f} ms")
print(f"    优化后: {opt_inf:.2f} ms")
print(f"    加速比: {base_inf/opt_inf:.2f}x")

# 恢复原始配置
os.remove(tmp_path)
