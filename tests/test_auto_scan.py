"""验证 ConfigIntegrator 自动扫描功能和模块路径修复"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from common.L1_0_definitions.config.integrator import ConfigIntegrator

ci = ConfigIntegrator.get_instance()

test_names = [
    "ReflectionEngine",
    "reflection_engine",
    "ReflectionSignature",
    "reflection_signature",
    "SpikingRNN",
    "spiking_rnn",
    "SNNEncoder",
    "snn_encoder",
    "LiquidCoordinationEngine",
    "liquid_coordination",
    "UnifiedVLAModel",
    "unified_vla_model",
    "SelfStateFingerprinter",
    "self_state_fingerprinter",
    "state_fingerprinter",
    "RecursiveConsciousnessCore",
    "recursive_consciousness_core",
    "EnvironmentSensor",
    "env_sensor",
    "SelfOrganizingSystem",
    "self_organizing",
    "SpikingCNN",
    "spiking_cnn",
    "CognitiveMatrixCore",
    "cognitive_matrix",
]

print("=" * 70)
print("ConfigIntegrator 自动扫描验证")
print("=" * 70)

print(f"\n已注册模块数: {len(ci._modules)}")
print(f"别名映射数: {len(ci._alias_to_module)}")
print(f"空壳衍射数: {len(ci._shell_to_real)}")
print(f"自动扫描类数: {len(ci._scanned_classes)}")
print(f"逻辑名索引数: {len(ci._scanned_name_to_path)}")

print("\n" + "=" * 70)
print("模块查找测试 (get_real_module)")
print("=" * 70)

success = 0
fail = 0
results = []
for name in test_names:
    result = ci.get_real_module(name)
    status = "✅" if result else "❌"
    if result:
        success += 1
        results.append((name, result, status))
    else:
        fail += 1
        results.append((name, "未找到", status))

for name, result, status in results:
    print(f"{status} {name:<35} -> {result}")

print("\n" + "=" * 70)
print(f"结果: {success}/{len(test_names)} 个名称成功解析 ({100*success/len(test_names):.1f}%)")
print("=" * 70)

print("\n扫描到的 BaseModule 子类候选 (前25个):")
count = 0
for cls_name, path in sorted(ci._scanned_classes.items()):
    if count >= 25:
        print(f"  ... 还有 {len(ci._scanned_classes) - 25} 个")
        break
    if any(s in cls_name for s in ['Engine', 'System', 'Processor', 'Module', 'Core', 'Network']):
        print(f"  {cls_name:<45} @ {path}")
        count += 1
