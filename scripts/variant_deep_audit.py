# -*- coding: utf-8 -*-
"""深度变体分析：注册状态 × 外部引用 × 接线状态"""
import os, glob, re, yaml, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
except Exception:
    _get_cfg = None


import logging
_logger = logging.getLogger(__name__)
def _cfg_path(name, fallback):
    if _get_cfg is not None:
        try:
            _routed = _get_cfg(name, required=False)
            if _routed and os.path.exists(_routed):
                return _routed
        except Exception as e:
            _logger.debug("_cfg_path 操作失败: %s", e)
    return fallback


with open(_cfg_path('cognitive_matrix_assembly', 'configs/model/cognitive/cognitive_matrix_assembly.yaml'), 'r', encoding='utf-8') as f:
    assembly = yaml.safe_load(f)
with open(_cfg_path('model_wiring_wiring_l4_functional', 'configs/model/wiring/wiring_l4_functional.yaml'), 'r', encoding='utf-8') as f:
    wiring = yaml.safe_load(f)
with open(_cfg_path('module_integration', 'configs/systems/integration/module_integration.yaml'), 'r', encoding='utf-8') as f:
    integration = yaml.safe_load(f)

# Assembly class_paths (without src. prefix)
assembly_class_paths = set()
for key, val in assembly.items():
    if key in ('matrix_core', 'brain_fluid_orchestrator', 'corpus_callosum'):
        if isinstance(val, dict) and val.get('class_path'):
            assembly_class_paths.add(val['class_path'])
    elif isinstance(val, dict) and 'components' in val:
        for comp in val.get('components', []):
            if isinstance(comp, dict) and comp.get('class_path'):
                assembly_class_paths.add(comp['class_path'])

# Wiring component_refs
wiring_refs = set()
for section in ['algorithm_groups', 'component_groups', 'business_groups']:
    for gname, gdef in wiring.get(section, {}).items():
        for ref in gdef.get('component_refs', []):
            wiring_refs.add(ref)

# Integration stages
integration_stages = set()
bindings = integration.get('pipeline_stage_bindings', {})
for pname, pdef in bindings.items():
    if isinstance(pdef, dict):
        for s in pdef.get('stages', []):
            integration_stages.add(s)

# Build external import index
all_py = glob.glob('src/**/*.py', recursive=True)
file_imports = {}
for pf in all_py:
    try:
        content = open(pf, 'r', encoding='utf-8', errors='ignore').read()
        imports = re.findall(r'(?:from|import)\s+([\w\.]+)', content)
        file_imports[pf] = set(imports)
    except Exception:
        file_imports[pf] = set()

# Scan variant files
variant_dirs = glob.glob('src/**/variants', recursive=True)
results = []

for vd in sorted(variant_dirs):
    py_files = [f for f in os.listdir(vd) if f.endswith('.py') and f != '__init__.py']
    for f in sorted(py_files):
        fp = os.path.join(vd, f)
        # module path without src. prefix
        module_path = fp.replace(os.sep, '.').replace('.py', '')
        if module_path.startswith('src.'):
            module_path = module_path[4:]
        rel = os.path.relpath(fp)
        lines = len(open(fp, 'r', encoding='utf-8', errors='ignore').readlines())

        # Check assembly registration (exact or as prefix)
        in_assembly_exact = module_path in assembly_class_paths
        in_assembly_prefix = any(module_path in cp or cp in module_path
                                   for cp in assembly_class_paths
                                   if cp != module_path)

        # Check external references (excluding self and sibling __init__)
        importer_count = 0
        for pf, imports in file_imports.items():
            if pf == fp:
                continue
            for imp in imports:
                if imp == module_path or module_path.endswith(imp) or imp.endswith(module_path):
                    importer_count += 1
                    break

        # Check if file is an _types or _utils helper
        is_helper = f.startswith('_')

        results.append({
            'file': rel, 'module': module_path, 'lines': lines,
            'in_assembly': in_assembly_exact,
            'in_assembly_prefix': in_assembly_prefix,
            'importer_count': importer_count,
            'is_helper': is_helper,
        })

# Categorize
critical = [r for r in results if r['in_assembly']]        # 16 files directly registered
important = [r for r in results if not r['in_assembly'] and r['in_assembly_prefix'] and r['importer_count'] > 0]
helpers = [r for r in results if not r['in_assembly'] and r['is_helper']]
dead_candidates = [r for r in results if not r['in_assembly'] and not r['is_helper'] and r['importer_count'] <= 1]
low_risk = [r for r in results if not r['in_assembly'] and not r['is_helper'] and r['importer_count'] > 1]

print('=' * 70)
print('VARIANT OPTIMIZATION DECISION MATRIX')
print('=' * 70)

print()
print(f'--- [CRITICAL] Directly registered in assembly ({len(critical)} files, {sum(r["lines"] for r in critical)}L) ---')
for r in critical:
    print(f'  ✅ {r["file"]}: {r["lines"]}L — class_path in assembly')

print()
print(f'--- [IMPORTANT] Registered via parent module ({len(important)} files, {sum(r["lines"] for r in important)}L) ---')
for r in important:
    print(f'  🔶 {r["file"]}: {r["lines"]}L — imported by {r["importer_count"]} files')

print()
print(f'--- [HELPER] _types/_utils files ({len(helpers)} files, {sum(r["lines"] for r in helpers)}L) ---')
for r in helpers:
    print(f'  🔧 {r["file"]}: {r["lines"]}L — helper, imported by {r["importer_count"]} files')

print()
print(f'--- [DELETE CANDIDATES] Low/no external references ({len(dead_candidates)} files, {sum(r["lines"] for r in dead_candidates)}L) ---')
for r in dead_candidates:
    print(f'  ❌ {r["file"]}: {r["lines"]}L — importers={r["importer_count"]}')

print()
print(f'--- [LOW RISK] Has 2+ importers but not registered ({len(low_risk)} files, {sum(r["lines"] for r in low_risk)}L) ---')
for r in low_risk:
    print(f'  ⚠️  {r["file"]}: {r["lines"]}L — importers={r["importer_count"]}')

print()
print('=' * 70)
total = len(results)
safe = len(critical) + len(important) + len(helpers)
delete = len(dead_candidates)
risky = len(low_risk)
print(f'Total: {total} files, {sum(r["lines"] for r in results)}L')
print(f'Safe (keep): {safe} files')
print(f'Delete candidates: {delete} files, {sum(r["lines"] for r in dead_candidates)}L')
print(f'Low risk (review): {risky} files')
