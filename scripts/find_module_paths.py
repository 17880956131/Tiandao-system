"""查找模块实际注册路径"""
import sys, os, logging, warnings
warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)
sys.path.insert(0, 'src')
os.environ['TIANDAO_SKIP_CAMERA'] = '1'

from common.L5_2_services.orchestrators.system_orchestrator import SystemOrchestrator

print("=" * 70)
print("查找模块实际路径")
print("=" * 70)

orch = SystemOrchestrator()
phases = orch.initialize(enable_training=True)
system = orch.system

# 要查找的模块名列表 (来自 call_specs.yaml)
target_modules = [
    'deep_transformer', 'brain_fluid', 'hippocampus', 'dopamine', 'thalamus',
    'basal_ganglia', 'cerebellum', 'motor_cortex', 'dream_time_model',
    'universal_subspace', 'jepa_encoder', 'four_head_attention', 'align_fc',
    'multimodal_integration', 'spiking_cnn', 'knowledge_graph',
    'reflection_engine', 'emotion_modulator', 'working_memory', 'env_sensor',
]

found = {}
not_found = []

for mod_name in target_modules:
    # 1. 在 orch 上直接查找
    if hasattr(orch, mod_name):
        found[mod_name] = f"orch.{mod_name}"
        continue

    # 2. 在 system 上直接查找
    if hasattr(system, mod_name):
        found[mod_name] = f"system.{mod_name}"
        continue

    # 3. 深度搜索 system 的属性
    found_path = None
    for attr_name in dir(system):
        if attr_name.startswith('_'):
            continue
        try:
            attr_val = getattr(system, attr_name)
            if attr_val is None:
                continue

            # 3.1 直接匹配
            if hasattr(attr_val, mod_name):
                mod = getattr(attr_val, mod_name)
                if mod is not None:
                    found_path = f"system.{attr_name}.{mod_name}"
                    break

            # 3.2 检查是否是该模块类型
            if hasattr(attr_val, '__class__'):
                cls_name = type(attr_val).__name__.lower()
                if mod_name.replace('_', '') in cls_name.replace('_', '').replace('-', '').lower():
                    found_path = f"system.{attr_name}"
                    break

            # 3.3 递归搜索一层
            if hasattr(attr_val, '__dict__') and not callable(attr_val):
                for sub_attr, sub_val in vars(attr_val).items():
                    if sub_attr == mod_name and sub_val is not None:
                        found_path = f"system.{attr_name}.{sub_attr}"
                        break
                    if hasattr(sub_val, '__class__'):
                        cls_name = type(sub_val).__name__.lower()
                        if mod_name.replace('_', '') in cls_name.replace('_', '').replace('-', ''):
                            found_path = f"system.{attr_name}.{sub_attr}"
                            break
                if found_path:
                    break
        except Exception:
            continue

    if found_path:
        found[mod_name] = found_path
    else:
        not_found.append(mod_name)

print("\n找到的模块映射:")
for k, v in sorted(found.items()):
    print(f"  {k}: {v}")

print(f"\n未找到的模块: {len(not_found)}")
for m in not_found:
    print(f"  - {m}")

# 生成 YAML 映射
print("\n" + "=" * 70)
print("生成的 YAML 映射:")
print("=" * 70)
for k, v in sorted(found.items()):
    print(f"{k}: \"{v}\"")