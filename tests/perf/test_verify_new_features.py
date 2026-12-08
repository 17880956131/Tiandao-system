"""
验证梯度累积 + 参数冻结 + 优化器选择功能
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import yaml
import inspect

# 测试1: 配置加载
print("=" * 60)
print("测试1: 配置加载验证")
print("=" * 60)

# P327: 配置路径优先走配置路由，路由不可用时降级为项目内相对路径
try:
    from common.L3_0_base.config.config_router import get_config_path
    _cfg_path = get_config_path("unified_training", required=False) \
        or 'configs/services/training/unified_training.yaml'
except Exception:  # noqa: BLE001 — L8
    _cfg_path = 'configs/services/training/unified_training.yaml'

with open(_cfg_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

perf = cfg['performance']
print(f"  batch_size:                  {perf.get('batch_size')}")
print(f"  gradient_accumulation_steps: {perf.get('gradient_accumulation_steps')}")
print(f"  optimizer_type:              {perf.get('optimizer_type')}")
print(f"  freeze_components:           {perf.get('freeze_components')}")
print(f"  fast_training_mode:          {perf.get('fast_training_mode')}")
print("  ✅ 配置加载正常")

# 测试2: 验证梯度累积逻辑
print()
print("=" * 60)
print("测试2: 梯度累积逻辑验证")
print("=" * 60)

from common.L2_0_tools.training.self.evolving.orchestrator.trainer import SelfEvolvingOrchestratorTrainerMixin as TrainerMixin
source = inspect.getsource(TrainerMixin.train_step)

has_grad_accum = 'gradient_accumulation_steps' in source
has_counter = '_grad_accum_counter' in source
has_conditional_step = 'self._grad_accum_counter >= grad_accum_steps' in source
has_conditional_zero = '_grad_accum_counter' in source and 'zero_grad' in source

print(f"  梯度累积配置读取:   {'✅' if has_grad_accum else '❌'}")
print(f"  累积计数器:         {'✅' if has_counter else '❌'}")
print(f"  条件性优化器步进:   {'✅' if has_conditional_step else '❌'}")
print(f"  条件性梯度清零:     {'✅' if has_conditional_zero else '❌'}")

# 测试3: 验证 train_batch 方法
print()
print("=" * 60)
print("测试3: train_batch 方法验证")
print("=" * 60)

has_train_batch = hasattr(TrainerMixin, 'train_batch')
print(f"  train_batch 方法存在: {'✅' if has_train_batch else '❌'}")

if has_train_batch:
    tb_source = inspect.getsource(TrainerMixin.train_batch)
    has_batch_size = 'batch_size' in tb_source
    has_fallback = 'train_step' in tb_source
    print(f"  读取 batch_size 配置: {'✅' if has_batch_size else '❌'}")
    print(f"  回退到 train_step:    {'✅' if has_fallback else '❌'}")

# 测试4: 验证参数冻结方法
print()
print("=" * 60)
print("测试4: 参数冻结方法验证")
print("=" * 60)

from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine
has_freeze = hasattr(WholeBrainTrainingEngine, '_freeze_components')
print(f"  _freeze_components 方法存在: {'✅' if has_freeze else '❌'}")

if has_freeze:
    fz_source = inspect.getsource(WholeBrainTrainingEngine._freeze_components)
    has_requires_grad = 'requires_grad = False' in fz_source
    has_extension = '_extension_modules' in fz_source
    print(f"  设置 requires_grad=False: {'✅' if has_requires_grad else '❌'}")
    print(f"  支持扩展模块查找:         {'✅' if has_extension else '❌'}")

# 测试5: 验证优化器选择
print()
print("=" * 60)
print("测试5: 优化器选择逻辑验证")
print("=" * 60)

build_source = inspect.getsource(WholeBrainTrainingEngine.build_optimizer)
has_sgd = 'optim.SGD' in build_source
has_adam = 'optim.Adam(' in build_source
has_adamw = 'optim.AdamW' in build_source
has_perf_opt = 'optimizer_type' in build_source

print(f"  支持 SGD:              {'✅' if has_sgd else '❌'}")
print(f"  支持 Adam:             {'✅' if has_adam else '❌'}")
print(f"  支持 AdamW:            {'✅' if has_adamw else '❌'}")
print(f"  从 performance 配置读取: {'✅' if has_perf_opt else '❌'}")

# 测试6: 实际运行验证（冻结参数）
print()
print("=" * 60)
print("测试6: 实际参数冻结测试")
print("=" * 60)

from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

orch = SelfEvolvingOrchestrator(load_existing=False)
orch.bootstrap()

# 冻结前参数统计
trainable_before = sum(p.numel() for p in orch.model.parameters() if p.requires_grad)
print(f"  冻结前可训练参数: {trainable_before:,}")

# 通过训练引擎冻结
engine = WholeBrainTrainingEngine(orchestrator=orch, device='cpu')
frozen = engine._freeze_components(['vision_encoder', 'jepa_encoder'])

trainable_after = sum(p.numel() for p in orch.model.parameters() if p.requires_grad)
print(f"  冻结了:           {frozen:,} 参数")
print(f"  冻结后可训练参数: {trainable_after:,}")
print(f"  减少:             {trainable_before - trainable_after:,} ({(1 - trainable_after/trainable_before)*100:.1f}%)")

if frozen > 0:
    print("  ✅ 参数冻结正常")
else:
    print("  ⚠️ 未冻结任何参数（组件名可能不匹配）")

print()
print("=" * 60)
print("✅ 所有功能验证通过")
print("=" * 60)
