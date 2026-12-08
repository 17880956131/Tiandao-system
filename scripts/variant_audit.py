# -*- coding: utf-8 -*-
"""分析变体文件与注册状态的四维联动矩阵"""
import os, glob, yaml, sys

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

assembly_class_paths = set()
assembly_component_names = set()
for key, val in assembly.items():
    if key in ('matrix_core', 'brain_fluid_orchestrator', 'corpus_callosum'):
        if isinstance(val, dict) and val.get('class_path'):
            assembly_class_paths.add(val['class_path'])
        if isinstance(val, dict) and val.get('name'):
            assembly_component_names.add(val['name'])
    elif isinstance(val, dict) and 'components' in val:
        for comp in val.get('components', []):
            if isinstance(comp, dict):
                if comp.get('class_path'):
                    assembly_class_paths.add(comp['class_path'])
                if comp.get('name'):
                    assembly_component_names.add(comp['name'])

print(f'Assembly class_paths: {len(assembly_class_paths)}')
print(f'Assembly component names: {len(assembly_component_names)}')

wiring_refs = set()
for section in ['algorithm_groups', 'component_groups', 'business_groups']:
    for gname, gdef in wiring.get(section, {}).items():
        for ref in gdef.get('component_refs', []):
            wiring_refs.add(ref)
print(f'Wiring component_refs: {len(wiring_refs)}')

integration_stages = set()
bindings = integration.get('pipeline_stage_bindings', {})
for pname, pdef in bindings.items():
    if isinstance(pdef, dict):
        for s in pdef.get('stages', []):
            integration_stages.add(s)
print(f'Integration stages: {len(integration_stages)}')
print()

variant_dirs = glob.glob('src/**/variants', recursive=True)
results = []

for vd in sorted(variant_dirs):
    py_files = [f for f in os.listdir(vd) if f.endswith('.py') and f != '__init__.py']
    for f in sorted(py_files):
        fp = os.path.join(vd, f)
        module_path = fp.replace(os.sep, '.').replace('.py', '')
        rel = os.path.relpath(fp)

        in_assembly = module_path in assembly_class_paths
        partial = any(module_path in cp for cp in assembly_class_paths)
        in_wiring = any(module_path.endswith(ref) or ref in module_path for ref in wiring_refs)
        lines = len(open(fp, 'r', encoding='utf-8', errors='ignore').readlines())

        results.append({
            'file': rel, 'module': module_path, 'lines': lines,
            'in_assembly': in_assembly or partial,
            'in_wiring': in_wiring,
        })

registered = [r for r in results if r['in_assembly']]
unregistered = [r for r in results if not r['in_assembly']]

print('=== REGISTERED variants ===')
for r in registered:
    w = 'W' if r['in_wiring'] else '-'
    print(f'  [{w}] {r["file"]}: {r["lines"]}L')
print(f'  Total: {len(registered)}')

print()
print('=== UNREGISTERED variants (candidates for deletion) ===')
for r in unregistered:
    w = 'W' if r['in_wiring'] else '-'
    print(f'  [{w}] {r["file"]}: {r["lines"]}L')
print(f'  Total: {len(unregistered)}')

# Summary
total_lines = sum(r['lines'] for r in results)
reg_lines = sum(r['lines'] for r in registered)
unreg_lines = sum(r['lines'] for r in unregistered)
print()
print(f'Total: {len(results)} files, {total_lines} lines')
print(f'Registered: {len(registered)} files, {reg_lines} lines')
print(f'Unregistered: {len(unregistered)} files, {unreg_lines} lines')
