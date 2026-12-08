# -*- coding: utf-8 -*-
"""
全脑模块完整注册审计 v2

数据源:
  - ConfigIntegrator.full_auto_register()  自动注册 + 脑区回填
  - ConfigIntegrator._modules              注册表 (主数据源)
  - 42 脑区解剖学定义                      (参考分类)

验证目标:
  1. 系统启动时是否所有代码模块都被自动注册
  2. 每个模块是否有正确的脑区分类
  3. 42 脑区覆盖度
  4. 注册完整性 (class_name / layer / brain_region 字段)

运行: python tests/startup_full_brain_audit.py
"""
import sys
import os
import yaml
import logging
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.WARNING)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("TIANDAO_HOME", str(PROJECT_ROOT))

# ── 人脑 42 脑区定义 (解剖学 + 功能系统) ─────────────
BRAIN_REGION_MAP = {
    "frontal":        "额叶 (Frontal Lobe)",
    "parietal":       "顶叶 (Parietal Lobe)",
    "temporal":       "颞叶 (Temporal Lobe)",
    "occipital":      "枕叶 (Occipital Lobe)",
    "limbic":         "边缘系统 (Limbic System)",
    "cerebellar":     "小脑 (Cerebellum)",
    "brainstem":      "脑干 (Brainstem)",
    "thalamus":       "丘脑 (Thalamus)",
    "basal_ganglia":  "基底节 (Basal Ganglia)",
    "motor":          "运动系统 (Motor System)",
    "sensorimotor":   "感觉运动系统 (Sensorimotor System)",
    "vision":         "视觉系统 (Visual System)",
    "audio":          "听觉系统 (Auditory System)",
    "language":       "语言网络 (Language Network)",
    "memory":         "记忆系统 (Memory System)",
    "attention":      "注意力网络 (Attention Network)",
    "decision":       "决策系统 (Decision System)",
    "emotion":        "情绪系统 (Emotion System)",
    "consciousness":  "意识系统 (Consciousness System)",
    "cognitive":      "认知系统 (Cognitive System)",
    "learning":       "学习系统 (Learning System)",
    "default":        "默认模式网络 (Default Mode Network)",
    "creativity":     "创造力系统 (Creativity System)",
    "metacognition":  "元认知系统 (Meta-Cognition System)",
    "self_reference": "自我参照系统 (Self-Reference System)",
    "social_cognition": "社会认知系统 (Social Cognition System)",
    "dopaminergic":   "多巴胺系统 (Dopaminergic System)",
    "serotonergic":   "血清素系统 (Serotonergic System)",
    "gaba":           "GABA 抑制系统 (GABAergic System)",
    "glutamatergic":  "谷氨酸系统 (Glutamatergic System)",
    "cholinergic":    "乙酰胆碱系统 (Cholinergic System)",
    "noradrenergic":  "去甲肾上腺素系统 (Noradrenergic System)",
    "association":    "联合皮层 (Association Cortex)",
    "research":       "研究系统 (Research System)",
    "world_model":    "世界模型系统 (World Model System)",
    "neural":         "神经微环路 (Neural Microcircuit)",
    "infra":          "基础设施层 (Infrastructure Layer)",
    "agent":          "代理系统 (Agent System)",
    "evolution":      "进化系统 (Evolution System)",
    "communications": "通信网络 (Communication Network)",
    "multimodal":     "多模态系统 (Multimodal System)",
    "desktop":        "桌面系统 (Desktop System)",
    "knowledge":      "知识系统 (Knowledge System)",
    "hardware":       "硬件系统 (Hardware System)",
    "safety":         "安全系统 (Safety System)",
}


def main():
    print("=" * 70)
    print("  天道系统 — 全脑模块完整注册审计 v2 (启动模拟)")
    print("=" * 70)

    # ── Phase 0: 模拟系统启动自动注册 ──────────────────
    print("\n[Phase 0] 模拟系统启动: 执行全自动注册 + 脑区回填")
    print("-" * 50)

    from common.L1_0_definitions.config.integrator import ConfigIntegrator

    # 强制重置单例，确保加载最新的 _infer_brain_region / 扫描器逻辑
    ConfigIntegrator._instance = None
    ci = ConfigIntegrator.get_instance()
    boot_result = ci.full_auto_register(auto_write=True)

    print(f"  扫描代码类: {boot_result.get('scanned_classes', 0)}")
    print(f"  已注册模块: {boot_result.get('registered_modules', 0)}")
    print(f"  本次新增: {boot_result.get('new_modules', 0)} 模块")
    print(f"  新增等价关系: {boot_result.get('new_equivalences', 0)}")
    print(f"  新增变体: {boot_result.get('new_variants', 0)}")
    print(f"  脑区回填: {boot_result.get('backfilled_modules', 0)} 个模块")
    print(f"  冲突解决: {boot_result.get('conflicts_resolved', 0)} 个")

    # ── Phase 1: 注册完整性检查 ──────────────────
    print(f"\n[Phase 1] 注册字段完整性检查")
    print("-" * 50)

    all_modules = ci._modules
    total = len(all_modules)
    has_brain_region = 0
    has_class_name = 0
    has_layer = 0
    has_description = 0
    has_python_path = 0

    for mod_id, mod_cfg in all_modules.items():
        if not isinstance(mod_cfg, dict):
            continue
        if mod_cfg.get('brain_region'):
            has_brain_region += 1
        if mod_cfg.get('class_name'):
            has_class_name += 1
        if mod_cfg.get('layer'):
            has_layer += 1
        if mod_cfg.get('description'):
            has_description += 1
        if mod_cfg.get('python_path'):
            has_python_path += 1

    def pct(n):
        return f"{n} ({100*n//max(1,total)}%)"

    print(f"  总模块数: {total}")
    print(f"  ✅ python_path:  {pct(has_python_path)}")
    print(f"  ✅ class_name:   {pct(has_class_name)}")
    print(f"  ✅ layer:        {pct(has_layer)}")
    print(f"  ✅ brain_region: {pct(has_brain_region)}")
    print(f"  📝 description:  {pct(has_description)}")

    # ── Phase 2: 脑区分布 ──────────────────
    print(f"\n[Phase 2] 脑区模块分布")
    print("-" * 50)

    brain_dist = boot_result.get('brain_region_distribution', {})
    sorted_regions = sorted(brain_dist.items(), key=lambda x: -x[1])

    for region_key, count in sorted_regions:
        name = BRAIN_REGION_MAP.get(region_key, region_key)
        bar_len = min(60, count // 3)
        bar = '█' * bar_len
        print(f"  {name:32s} | {bar:60s} ({count:4d})")

    covered_regions = len([r for r, c in brain_dist.items() if c > 0])
    print(f"\n  覆盖脑区: {covered_regions}/{len(BRAIN_REGION_MAP)}")

    # ── Phase 3: 42 脑区覆盖审计 ──────────────────
    print(f"\n[Phase 3] 42 脑区覆盖度审计")
    print("-" * 50)

    region_modules = defaultdict(list)
    for mod_id, mod_cfg in all_modules.items():
        if not isinstance(mod_cfg, dict):
            continue
        region = mod_cfg.get('brain_region', 'association')
        region_modules[region].append({
            'module_id': mod_id,
            'class_name': mod_cfg.get('class_name', ''),
            'python_path': mod_cfg.get('python_path', ''),
            'layer': mod_cfg.get('layer', 4),
        })

    fully_covered = 0
    partially_covered = 0
    not_covered = 0

    for region_key in BRAIN_REGION_MAP:
        modules = region_modules.get(region_key, [])
        count = len(modules)
        name = BRAIN_REGION_MAP[region_key]

        if count >= 10:
            status = "✅ 丰富"
            fully_covered += 1
        elif count >= 1:
            status = "⚠️  有"
            partially_covered += 1
        else:
            status = "❌ 缺失"
            not_covered += 1

        print(f"\n  {status} {name} ({region_key}): {count} 个模块")
        if modules:
            for m in modules[:5]:
                cn = m['class_name'] or m['module_id']
                print(f"       ├─ {cn:40s} L{m['layer']}  {m['python_path'][:70]}")
            if count > 5:
                print(f"       └─ ... 还有 {count - 5} 个")

    print(f"\n  汇总: ✅丰富 {fully_covered} | ⚠️有 {partially_covered} | ❌缺失 {not_covered}")

    # ── Phase 4: 关键系统深度检查 ──────────────────
    print(f"\n[Phase 4] 核心系统完整性检查")
    print("-" * 50)

    critical = [
        ("consciousness", "意识系统"),
        ("cognitive", "认知系统"),
        ("memory", "记忆系统"),
        ("learning", "学习系统"),
        ("emotion", "情绪系统"),
        ("decision", "决策系统"),
        ("attention", "注意力系统"),
        ("language", "语言系统"),
        ("vision", "视觉系统"),
        ("audio", "听觉系统"),
        ("motor", "运动系统"),
        ("sensorimotor", "感觉运动系统"),
        ("metacognition", "元认知系统"),
        ("creativity", "创造力系统"),
    ]

    for region_key, cn_name in critical:
        mods = region_modules.get(region_key, [])
        count = len(mods)
        if count >= 20:
            status = "✅"
        elif count >= 5:
            status = "🟡"
        elif count >= 1:
            status = "⚠️"
        else:
            status = "❌"
        print(f"  {status} {cn_name:12s}: {count:3d} 个模块")

    # ── Phase 5: 层级分布 ──────────────────
    print(f"\n[Phase 5] 金字塔层级分布")
    print("-" * 50)

    layer_stats = ci.get_layer_stats()
    layer_names = {
        0: 'L0 Adapters', 1: 'L1 Definitions', 2: 'L2 Toolkit',
        3: 'L3 Foundation', 4: 'L4 Engines', 5: 'L5 Runtime', 6: 'L6 Business',
    }
    for layer, info in sorted(layer_stats.items(), key=lambda x: int(x[0])):
        name = layer_names.get(int(layer), f'L{layer}')
        count = info['count']
        bar_len = min(50, count // 5)
        bar = '█' * bar_len
        print(f"  {name:15s} | {bar:50s} ({count:4d})")

    # ── Phase 6: association (未分类) 抽样分析 ──────────────────
    print(f"\n[Phase 6] unclassified (association) 模块抽样")
    print("-" * 50)

    assoc = region_modules.get('association', [])
    if assoc:
        print(f"  未分类模块: {len(assoc)} 个")
        print(f"  抽样 10 个:")
        for m in assoc[:10]:
            cn = m['class_name'] or m['module_id']
            print(f"    - {cn:40s}  {m['python_path'][:80]}")
        if len(assoc) > 10:
            print(f"    ... 还有 {len(assoc) - 10} 个")
    else:
        print(f"  无未分类模块 ✅")

    # ── Phase 7: 解析成功率验证 ──────────────────
    print(f"\n[Phase 7] 模块名解析成功率 (20 个关键名称)")
    print("-" * 50)

    test_names = [
        'cognitive_moe_router', 'feedback_learning_system', 'state_fingerprinter',
        'hibert_memory', 'gaba_inhibitory', 'working_memory',
        'self_assembling', 'cognitive_transformer', 'dynamic_topology',
        'environmental_learner', 'consciousness_field', 'brain_fluid_orchestrator',
        'generative_vision_encoder', 'audio_consciousness_trainer',
        'recursive_self_model', 'meta_cognition_layer', 'curiosity_engine',
        'decision_system', 'emotion_modulator', 'attention_system',
    ]

    resolved = 0
    for name in test_names:
        path = ci.get_real_module(name)
        ok = bool(path)
        if ok:
            resolved += 1
        status = "✅" if ok else "❌"
        print(f"  {status} {name:35s} → {path or 'NOT FOUND'}")

    print(f"\n  解析成功率: {resolved}/{len(test_names)} ({100*resolved//len(test_names)}%)")

    # ── 总结 ──────────────────
    print(f"\n{'='*70}")
    print(f"  审计总结")
    print(f"{'='*70}")
    print(f"""
  系统启动模拟:       ✅ 成功
  扫描代码类:         {boot_result.get('scanned_classes', 0)} 个
  已注册模块:         {boot_result.get('registered_modules', 0)} 个
  本次新增:           {boot_result.get('new_modules', 0)} 个
  脑区回填:           {boot_result.get('backfilled_modules', 0)} 个模块
  brain_region 完整率: {100*has_brain_region//max(1,total)}% ({has_brain_region}/{total})
  class_name 完整率:   {100*has_class_name//max(1,total)}% ({has_class_name}/{total})
  layer 完整率:        {100*has_layer//max(1,total)}% ({has_layer}/{total})
  脑区覆盖数:         {covered_regions}/{len(BRAIN_REGION_MAP)} 个脑区
  核心系统完整:       {sum(1 for r,_ in critical if len(region_modules.get(r,[])) >= 5)}/{len(critical)}
  名称解析成功率:     {100*resolved//len(test_names)}% ({resolved}/{len(test_names)})
""")
    print(f"{'='*70}")

    return 0


if __name__ == "__main__":
    sys.exit(main())