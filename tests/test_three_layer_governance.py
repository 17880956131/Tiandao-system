"""验证三层治理架构：概念等价 + 变体接线 + 冲突检测"""
import sys
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from common.L1_0_definitions.config.integrator import ConfigIntegrator

ci = ConfigIntegrator.get_instance()

print("=" * 70)
print("三层治理架构验证")
print("=" * 70)

print(f"\n【基础统计】")
print(f"  已注册模块: {len(ci._modules)}")
print(f"  别名映射: {len(ci._alias_to_module)}")
print(f"  空壳衍射: {len(ci._shell_to_real)}")
print(f"  自动扫描类: {len(ci._scanned_classes)}")
print(f"  逻辑名索引: {len(ci._scanned_name_to_path)}")
print(f"  等价别名: {len(ci._equiv_alias_to_canonical)}")
print(f"  变体族: {len(ci._variant_families)}")
print(f"  冲突类: {len(ci._conflict_classes)}")

print("\n" + "=" * 70)
print("【第一层：概念等价表验证】")
print("=" * 70)

equiv_tests = [
    ("VisualEncoder", "vision_encoder"),
    ("VisionEncoder", "vision_encoder"),
    ("ConvEncoder", "vision_encoder"),
    ("AudioSemanticEncoder", "audio_encoder"),
    ("LightweightCognitiveSystem", "cognitive_system"),
    ("EmergentCognitiveSystem", "cognitive_system"),
    ("ImprovedReflectionEngine", "reflection_engine"),
    ("ActiveLearningSystem", "learning_system"),
    ("FeedbackLearningSystem", "learning_system"),
]

for alias, expected_family in equiv_tests:
    result = ci.get_real_module(alias)
    status = "✅" if result else "❌"
    print(f"{status} {alias:<35} -> {result or '未找到'}")

print("\n" + "=" * 70)
print("【第二层：变体接线组合表验证】")
print("=" * 70)

variant_tests = [
    ("four_head_attention", None, "optimized"),
    ("four_head_attention", "basic", "basic"),
    ("four_head_attention", "optimized", "optimized"),
    ("four_head_attention", "sliding_window", "sliding_window"),
    ("jepa_encoder", None, "standard"),
    ("snn_backend", "numba", "numba"),
    ("cognitive_system", "quantum", "quantum"),
    ("vision_encoder", "sensory", "sensory"),
    ("learning_system", "stdp", "stdp"),
    ("sparse_attention", None, "block"),
]

for family, variant, expected_variant in variant_tests:
    vcfg = ci.get_variant(family, variant)
    if vcfg:
        cls_name = vcfg.get('class_name', '?')
        path = vcfg.get('path', '?')
        status = "optimized" if variant is None else variant
        print(f"✅ {family:<25} [{status:<15}] -> {cls_name}")
        print(f"   path: {path}")
        wiring = vcfg.get('wiring', {})
        if wiring:
            print(f"   init_params: {wiring.get('init_params', [])}")
            print(f"   forward_params: {wiring.get('forward_params', [])}")
            print(f"   requires_modules: {wiring.get('requires_modules', [])}")
    else:
        print(f"❌ {family:<25} [{variant or 'default':<15}] -> 未找到")

print("\n" + "=" * 70)
print("【第三层：冲突检测验证】")
print("=" * 70)

if ci._conflict_classes:
    print(f"发现 {len(ci._conflict_classes)} 个同名类冲突：\n")
    for cls_name, paths in sorted(ci._conflict_classes.items())[:10]:
        print(f"  {cls_name}:")
        for p in paths:
            marker = "  ← 权威" if p == ci._scanned_classes.get(cls_name) else ""
            print(f"    - {p}{marker}")
    if len(ci._conflict_classes) > 10:
        print(f"  ... 还有 {len(ci._conflict_classes) - 10} 个")
else:
    print("无冲突（所有类名唯一）")

print("\n" + "=" * 70)
print("【综合测试：用逻辑名找模块】")
print("=" * 70)

logic_name_tests = [
    "four_head_attention",
    "vision_encoder",
    "reflection_engine",
    "cognitive_system",
    "learning_system",
    "snn_backend",
    "sparse_attention",
    "jepa_encoder",
    "snn_codec",
]

for name in logic_name_tests:
    result = ci.get_real_module(name)
    vcfg = ci.get_variant(name)
    status = "✅" if result else "❌"
    print(f"{status} 逻辑名 '{name}'")
    if result:
        print(f"   默认路径: {result}")
    if vcfg:
        print(f"   默认变体: {vcfg.get('class_name', '?')}")
        print(f"   变体数量: {len(vcfg.get('variants', {}) if isinstance(vcfg, dict) and 'variants' in vcfg else ci._variant_families.get(name, {}).get('variants', {}))}")

print("\n" + "=" * 70)
print("验证完成")
print("=" * 70)
