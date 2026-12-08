"""验证概念变体作为接线组合的核心逻辑"""
import sys
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from common.L1_0_definitions.config.integrator import ConfigIntegrator

ci = ConfigIntegrator.get_instance()

print("=" * 70)
print("概念变体 = 接线组合：核心验证")
print("=" * 70)

print("\n【核心命题】")
print("  重复逻辑 → 基类下沉 + 继承（消除代码重复）")
print("  重复概念 → 概念等价表（消除命名不统一）")
print("  概念变体 → 接线组合表（同一概念，不同参数/依赖/数据流）")
print()

print("=" * 70)
print("案例：四头注意力的 4 种接线方式")
print("=" * 70)

family = "four_head_attention"
variants = ["basic", "flash", "optimized", "sliding_window"]

for vname in variants:
    vcfg = ci.get_variant(family, vname)
    if not vcfg:
        print(f"\n  [{vname}] 未找到")
        continue
    
    wiring = vcfg.get("wiring", {})
    init_p = wiring.get("init_params", [])
    fwd_p = wiring.get("forward_params", [])
    reqs = wiring.get("requires_modules", [])
    
    print(f"\n  ▸ {vname} (第{vcfg.get('generation', '?')}代)")
    print(f"    类名: {vcfg.get('class_name', '?')}")
    print(f"    init_params ({len(init_p)}个): {init_p}")
    print(f"    forward_params ({len(fwd_p)}个): {fwd_p}")
    print(f"    requires_modules ({len(reqs)}个): {reqs}")
    if vcfg.get("note"):
        print(f"    说明: {vcfg['note']}")

print(f"\n{'='*70}")
print("案例：认知系统的 7 种接线方式")
print(f"{'='*70}")

family = "cognitive_system"
vcfg_all = ci._variant_families.get(family, {})
variant_names = list(vcfg_all.get("variants", {}).keys()) if vcfg_all else []

for vname in variant_names[:4]:
    vcfg = ci.get_variant(family, vname)
    if not vcfg:
        continue
    
    wiring = vcfg.get("wiring", {})
    init_p = wiring.get("init_params", [])
    fwd_p = wiring.get("forward_params", [])
    reqs = wiring.get("requires_modules", [])
    
    print(f"\n  ▸ {vname} (第{vcfg.get('generation', '?')}代)")
    print(f"    类名: {vcfg.get('class_name', '?')}")
    print(f"    init_params ({len(init_p)}个): {init_p[:3]}...")
    print(f"    forward_params ({len(fwd_p)}个): {fwd_p[:3]}...")
    print(f"    requires_modules ({len(reqs)}个): {reqs}")

print(f"\n  ... 共 {len(variant_names)} 种变体")

print(f"\n{'='*70}")
print("三层治理总结")
print(f"{'='*70}")
print(f"""
  层次          解决的问题               工具/机制
  ─────────  ─────────────────────  ─────────────────────
  L1 重复逻辑  代码重复、补丁式堆叠    冲突检测 + 基类下沉
  L2 重复概念  命名不统一、多个名字    概念等价表 (equivalence)
  L3 概念变体  同一概念不同接线方式    变体接线表 (variants)
""")
print(f"  已识别冲突类: {len(ci._conflict_classes)} 个")
print(f"  已注册等价别名: {len(ci._equiv_alias_to_canonical)} 个")
print(f"  已注册变体族: {len(ci._variant_families)} 个")
print(f"  已扫描BaseModule子类: {len(ci._scanned_classes)} 个")
