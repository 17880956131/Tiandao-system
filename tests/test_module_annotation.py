"""验证 @module 注释标记驱动的自动配置同步"""
import sys
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from common.L1_0_definitions.config.integrator import ConfigIntegrator

ci = ConfigIntegrator.get_instance()

print("=" * 70)
print("@module 注释标记 — 自动配置同步验证")
print("=" * 70)

print(f"\n【扫描统计】")
print(f"  候选模块类: {len(ci._scanned_classes)}")
print(f"  @module 标记类: {len(ci._scanned_moduleid_to_path)}")
print(f"  注释别名: {len(ci._scanned_alias_to_class)}")
print(f"  注释等价族 (合并后): {len(ci._equiv_alias_to_canonical)}")
print(f"  注释变体族 (合并后): {len(ci._variant_families)}")

print("\n" + "=" * 70)
print("【验证 1: module_id 解析（从注释来）】")
print("=" * 70)

module_id_tests = [
    "tiandao.annotation_demo_encoder",
    "tiandao.annotation_demo_encoder_v2",
]

for mid in module_id_tests:
    path = ci.get_real_module(mid)
    status = "✅" if path else "❌"
    print(f"{status} module_id '{mid}'")
    if path:
        print(f"   -> {path}")

print("\n" + "=" * 70)
print("【验证 2: 别名解析（从注释 aliases 来）】")
print("=" * 70)

alias_tests = [
    "DemoEncoder",
    "TestEncoder",
    "OldDemoEncoder",
    "DemoEncoderV2",
    "EnhancedDemoEncoder",
]

for alias in alias_tests:
    path = ci.get_real_module(alias)
    status = "✅" if path else "❌"
    print(f"{status} alias '{alias}'")
    if path:
        print(f"   -> {path}")

print("\n" + "=" * 70)
print("【验证 3: 概念等价（从注释 equivalence 来）】")
print("=" * 70)

equiv_tests = [
    ("demo_encoder", "AnnotationDemoEncoder"),
]

for equiv_name, expected_canonical in equiv_tests:
    path = ci.get_real_module(equiv_name)
    canonical = ci._equiv_alias_to_canonical.get(equiv_name, "NOT_FOUND")
    status = "✅" if path else "❌"
    print(f"{status} 等价族 '{equiv_name}'")
    if path:
        print(f"   canonical: {canonical}")
        print(f"   path: {path}")

print("\n" + "=" * 70)
print("【验证 4: 变体接线组合（从注释 variant_family 来）】")
print("=" * 70)

vfamily = "demo_encoder"
vcfg = ci._variant_families.get(vfamily, {})
if vcfg:
    print(f"✅ 变体族 '{vfamily}' 存在")
    print(f"   默认变体: {vcfg.get('default', '?')}")
    print(f"   变体数量: {len(vcfg.get('variants', {}))}")
    for vname, vdata in vcfg.get('variants', {}).items():
        print(f"\n   ▸ {vname} (第{vdata.get('generation', '?')}代)")
        print(f"     类名: {vdata.get('class_name', '?')}")
        print(f"     路径: {vdata.get('path', '?')}")
        wiring = vdata.get('wiring', {})
        print(f"     init_params: {wiring.get('init_params', [])}")
        print(f"     forward_params: {wiring.get('forward_params', [])}")
        print(f"     requires_modules: {wiring.get('requires_modules', [])}")
else:
    print(f"❌ 变体族 '{vfamily}' 不存在")

print("\n" + "=" * 70)
print("【验证 5: get_variant API】")
print("=" * 70)

for vname in ["standard", "enhanced"]:
    v = ci.get_variant(vfamily, vname)
    status = "✅" if v else "❌"
    print(f"{status} get_variant('{vfamily}', '{vname}')")
    if v:
        print(f"   class_name: {v.get('class_name', '?')}")
        print(f"   status: {v.get('status', '?')}")

print("\n" + "=" * 70)
print("【验证 6: 注释元信息查询】")
print("=" * 70)

for cls_name in ["AnnotationDemoEncoder", "AnnotationDemoEncoderV2"]:
    mid = ci._scanned_class_to_moduleid.get(cls_name, "?")
    mtype = ci._scanned_class_type.get(cls_name, "?")
    layer = ci._scanned_class_layer.get(cls_name, "?")
    desc = ci._scanned_class_description.get(cls_name, "?")
    print(f"\n  {cls_name}:")
    print(f"    module_id: {mid}")
    print(f"    type: {mtype}")
    print(f"    layer: {layer}")
    print(f"    description: {desc}")

print("\n" + "=" * 70)
print("验证总结")
print("=" * 70)
print("""
  源码位置                        → 自动同步到
  ─────────────────────────────   ─────────────────────
  class docstring @module         → module_id 索引
  aliases: [...]                  → 别名索引 + 等价表
  equivalence: xxx                → 概念等价注册表
  variant_family/name + wiring    → 变体接线组合表
  type/layer/description          → 元数据索引
""")
print("  效果：金字塔重构时，只需移动代码 + 更新 @module 注释，")
print("        配置自动同步，无需手动改 yaml。")
