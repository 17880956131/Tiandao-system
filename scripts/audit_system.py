"""全脑模型系统问题全景盘点"""
import sys, os, logging, warnings, json
warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)
sys.path.insert(0, 'src')
os.environ['TIANDAO_SKIP_CAMERA'] = '1'

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


import logging
_logger = logging.getLogger(__name__)
def _config_path(config_name: str, fallback_rel: str) -> str:
    """P327: 配置路径优先走智能配置路由，路由不可用时降级为项目内相对路径（L8 不崩）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(config_name, required=False)
        if routed:
            return routed
    except Exception as e:
        _logger.debug("_config_path 操作失败: %s", e)
    return os.path.join(_PROJECT_ROOT, *fallback_rel.split('/'))

print("=" * 80)
print("🔍 全脑模型系统问题全景盘点")
print("=" * 80)

# 1. 加载 call_specs（配置路径走智能配置路由 P327）
import yaml
_CALL_SPECS = _config_path('model_wiring_call_specs', 'configs/model/wiring/call_specs.yaml')
with open(_CALL_SPECS, 'r', encoding='utf-8') as f:
    call_specs = yaml.safe_load(f)

print(f"\n📋 call_specs.yaml 配置模块数: {len(call_specs)}")

# 2. 加载模块名映射（配置路径走智能配置路由 P327）
_NAME_MAP = _config_path('module_name_map', 'configs/wiring/module_name_map.yaml')
name_map = {}
if os.path.exists(_NAME_MAP):
    with open(_NAME_MAP, 'r', encoding='utf-8') as f:
        name_map = yaml.safe_load(f) or {}

if name_map:
    print(f"📋 模块名映射表: {len(name_map)} 条")
else:
    print("📋 模块名映射表: 已废弃（module_name_map.yaml 已删除，跳过映射检查）")

# 3. 检查哪些配置模块在映射表中
mapped = [m for m in call_specs if m in name_map]
unmapped = [m for m in call_specs if m not in name_map]
if name_map:
    print(f"📊 有映射的配置模块: {len(mapped)}/{len(call_specs)}")
    print(f"📊 无映射的配置模块: {len(unmapped)}/{len(call_specs)}")
    if unmapped:
        for m in unmapped:
            print(f"    - {m}")

# 4. 初始化系统获取实际模块
print("\n" + "=" * 80)
print("🧠 初始化系统检查实际模块")
print("=" * 80)

from common.L5_2_services.orchestrators.system_orchestrator import SystemOrchestrator
from common.L2_0_tools.connectors.runtime_orchestrator import RuntimeCallOrchestrator

orch = SystemOrchestrator()
phases = orch.initialize(enable_training=True)
system = orch.system

# 创建 RCO
rco = RuntimeCallOrchestrator.__new__(RuntimeCallOrchestrator)
rco._orchestrator = orch
rco._active_modules = {}
rco._module_health = {}

# 5. 检查每个配置模块的方法匹配情况
print("\n" + "=" * 80)
print("📋 方法契约匹配检查")
print("=" * 80)

issues = {
    'module_missing': [],
    'method_missing': [],
    'ok': [],
}

for mod_name, spec_list in call_specs.items():
    if not isinstance(spec_list, list):
        spec_list = [spec_list]

    # 解析模块
    mod = rco._resolve_module_raw(mod_name)

    if mod is None:
        issues['module_missing'].append((mod_name, "模块无法解析"))
        continue

    # 检查每个规格的方法
    for spec in spec_list:
        method_name = spec.get('call_method', '')
        if not method_name:
            continue

        method = getattr(mod, method_name, None)
        if method is None or not callable(method):
            issues['method_missing'].append((
                mod_name, method_name, type(mod).__name__
            ))
        else:
            issues['ok'].append((mod_name, method_name))

print(f"\n✅ 方法匹配成功: {len(issues['ok'])}")
for m, meth in issues['ok'][:20]:
    print(f"    {m:30s}.{meth}")
if len(issues['ok']) > 20:
    print(f"    ... 还有 {len(issues['ok'])-20} 个")

print(f"\n❌ 模块缺失: {len(issues['module_missing'])}")
for m, reason in issues['module_missing']:
    print(f"    - {m}: {reason}")

print(f"\n❌ 方法缺失: {len(issues['method_missing'])}")
for m, meth, cls in issues['method_missing']:
    print(f"    - {m}.{meth} (类: {cls})")

# 6. 梯度与可训练性检查
print("\n" + "=" * 80)
print("📊 可训练模块与参数统计")
print("=" * 80)

import torch
trainable_mods = []
total_params = 0

for attr_name in dir(system):
    if attr_name.startswith('_'):
        continue
    try:
        val = getattr(system, attr_name)
        if isinstance(val, torch.nn.Module):
            n_params = sum(p.numel() for p in val.parameters())
            n_trainable = sum(p.numel() for p in val.parameters() if p.requires_grad)
            trainable_mods.append((attr_name, type(val).__name__, n_params, n_trainable))
            total_params += n_trainable
    except Exception:
        continue

trainable_mods.sort(key=lambda x: -x[2])
print(f"\n📦 torch.nn.Module 组件: {len(trainable_mods)} 个")
print(f"🧮 总可训练参数: {total_params:,} ({total_params/1e6:.1f}M)")
print()
for name, cls, params, trainable in trainable_mods[:20]:
    pct = (trainable/params*100) if params > 0 else 0
    print(f"    {name:30s} {cls:30s} {params:>12,}  可训练:{trainable:>12,} ({pct:.0f}%)")
if len(trainable_mods) > 20:
    print(f"    ... 还有 {len(trainable_mods)-20} 个")

# 7. 模态链路检查
print("\n" + "=" * 80)
print("🎯 全模态链路检查")
print("=" * 80)

modalities = {
    '视觉': ['spiking_cnn', 'vision_encoder', 'generative_vision', 'occipital_visual_cortex'],
    '听觉': ['audio_encoder', 'consciousness_bridge_audio'],
    '触觉': ['touch_encoder', 'consciousness_bridge_touch'],
    '语言输入': ['self_assembling_model', 'godel_agent'],
    '语言输出': ['tts_voice_adapter', 'self_assembling_model'],
    '认知核心': ['deep_transformer', 'cognitive_matrix', 'thalamus', 'hippocampus'],
    '运动输出': ['motor_cortex', 'cerebellum', 'basal_ganglia'],
}

for mod_name, mods in modalities.items():
    present = []
    missing = []
    for m in mods:
        if hasattr(system, m):
            present.append(m)
        else:
            # 检查映射
            mapped_path = name_map.get(m)
            if mapped_path and rco._resolve_by_path(mapped_path) is not None:
                present.append(m + "(映射)")
            else:
                missing.append(m)
    status = "✅" if len(present) >= 1 else "⚠️" if len(present) > 0 else "❌"
    print(f"\n  {status} {mod_name}:")
    if present:
        for p in present:
            print(f"     ✅ {p}")
    if missing:
        for m in missing:
            print(f"     ❌ {m}")

# 8. 训练链路检查
print("\n" + "=" * 80)
print("🔥 训练链路检查")
print("=" * 80)

training_components = [
    ('优化器', 'learn_orchestrator'),
    ('学习编排', 'learn_orchestrator'),
    ('训练编排核心', 'training_orchestrator_core'),
    ('自演化编排', 'self_evol_orch'),
    ('配置训练器', 'config_stage_runner'),
]

for name, comp in training_components:
    has = hasattr(orch, comp) or hasattr(system, comp)
    status = "✅" if has else "❌"
    print(f"  {status} {name}: {comp}")

# 9. 损失来源检查
print("\n" + "=" * 80)
print("📉 损失来源检查")
print("=" * 80)

loss_sources = [
    'language_model_loss',
    'world_model_loss',
    'alignment_loss',
    'curiosity_loss',
    'dopamine_reward',
    'joint_loss',
]

# 检查 call_specs 中的 loss_compute 站点
loss_modules = []
for mod_name, spec_list in call_specs.items():
    if not isinstance(spec_list, list):
        spec_list = [spec_list]
    for spec in spec_list:
        if spec.get('call_site') == 'loss_compute':
            loss_modules.append((mod_name, spec.get('call_method')))

print(f"\n  call_specs 中 loss_compute 站点: {len(loss_modules)} 个")
for m, meth in loss_modules:
    print(f"    - {m}.{meth}")

# 10. 输出总结
print("\n" + "=" * 80)
print("📋 问题总结")
print("=" * 80)

summary = {
    '配置模块总数': len(call_specs),
    **({'有模块名映射': len(mapped), '无模块名映射': len(unmapped)} if name_map else {}),
    '方法匹配成功': len(issues['ok']),
    '模块无法解析': len(issues['module_missing']),
    '方法缺失': len(issues['method_missing']),
    '可训练nn.Module': len(trainable_mods),
    '总可训练参数(M)': round(total_params/1e6, 1),
    'loss_compute模块数': len(loss_modules),
}

for k, v in summary.items():
    print(f"  {k:20s}: {v}")

# 详细问题清单
print("\n" + "=" * 80)
print("🐛 详细问题清单")
print("=" * 80)

problem_num = 1
if issues['module_missing']:
    print(f"\n【问题{problem_num}】 {len(issues['module_missing'])} 个模块无法解析")
    problem_num += 1
    print("  根因: call_specs.yaml 中的模块名在系统中找不到对应实例")
    print("  影响: 配置驱动架构中这些模块完全不参与运行")

if issues['method_missing']:
    print(f"\n【问题{problem_num}】 {len(issues['method_missing'])} 个方法调用契约不匹配")
    problem_num += 1
    print("  根因: 配置中指定的 call_method 在实际模块类中不存在")
    print("  影响: 这些模块即使存在也无法被正确调用")

if name_map and unmapped:
    print(f"\n【问题{problem_num}】 {len(unmapped)} 个配置模块无名称映射")
    problem_num += 1
    print("  根因: module_name_map.yaml 未覆盖所有 call_specs 模块")
    print("  影响: 这些模块无法通过映射机制被解析")

print(f"\n【问题{problem_num}】 训练损失来源不足")
problem_num += 1
print(f"  根因: loss_compute 站点仅 {len(loss_modules)} 个模块贡献损失")
print("  影响: 大部分模块的参数无法通过主任务损失更新，依赖保底自监督损失")

print(f"\n【问题{problem_num}】 听觉/触觉模态链路不完整")
problem_num += 1
print("  根因: 编码器存在但未接入训练循环主输入")
print("  影响: 全模态学习名不符实，仅视觉模态真正参与")

print(f"\n【问题{problem_num}】 推理服务未集成到运行时")
problem_num += 1
print("  根因: RealtimeInferenceService 是独立类，未与系统生命周期绑定")
print("  影响: 无法实时响应用户输入")

print(f"\n【问题{problem_num}】 模块激活状态不可观测")
problem_num += 1
print("  根因: RuntimeCallOrchestrator 的 _active_modules 未对外暴露统计接口")
print("  影响: 无法知道实际有多少模块在动态激活机制下运行")

print("\n" + "=" * 80)
print("🏆 优先级排序")
print("=" * 80)
print("""
  P0 (立即修复):
    1. 补齐无映射的模块名，提升模块解析率
    2. 修复方法契约不匹配问题

  P1 (高优先级):
    3. 增加损失来源，让更多模块参与梯度更新
    4. 接入听觉/触觉模态到训练循环

  P2 (中优先级):
    5. 集成推理服务到系统生命周期
    6. 添加模块激活率监控接口

  P3 (低优先级):
    7. 优化保底损失机制，逐步减少对兜底损失的依赖
""")