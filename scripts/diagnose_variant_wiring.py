# -*- coding: utf-8 -*-
"""
诊断变体硬编码接线模式
分析所有从 variants/ 子目录的硬编码 import，分类问题类型
"""
import os, glob, re, sys, yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_ROOT, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, 'src'))

all_py = glob.glob('src/**/*.py', recursive=True)

# 1. 收集所有 variants/ 下的模块
variant_modules = set()
for pf in all_py:
    if '/variants/' in pf.replace(os.sep, '/'):
        module = pf.replace(os.sep, '.').replace('.py', '')
        if module.startswith('src.'):
            module = module[4:]
        variant_modules.add(module)

# 2. 扫描所有 import 语句
hardcoded_imports = []
for pf in all_py:
    try:
        content = open(pf, 'r', encoding='utf-8', errors='ignore').read()
    except Exception:
        continue
    # 匹配 from ...variants... import ...
    pattern = r'^\s*(from\s+([\w\.]*variants[\w\.]*)\s+import\s+([^\n#]+))'
    for line in content.split('\n'):
        m = re.match(pattern, line)
        if m:
            full_import = m.group(1).strip()
            module_path = m.group(2).strip()
            imported_names = [n.strip() for n in m.group(3).split(',')]
            hardcoded_imports.append({
                'file': os.path.relpath(pf),
                'import': full_import,
                'module': module_path,
                'names': imported_names,
            })

# 3. 按 variants 类型分组
from collections import defaultdict
by_variant_type = defaultdict(list)
for item in hardcoded_imports:
    # 提取变体类别，如 transformer.variants.adaln
    parts = item['module'].split('.')
    if 'variants' in parts:
        idx = parts.index('variants')
        category = '.'.join(parts[max(0, idx-1):idx+2]) if idx+1 < len(parts) else item['module']
        by_variant_type[category].append(item)

# 4. 检查这些变体是否在 assembly 注册
# [P327/P2'] 配置驱动：优先路由查询，失败降级现路径（L8）
assembly_path = "configs/model/cognitive/cognitive_matrix_assembly.yaml"
try:
    from common.L2_0_tools.config.config_router import get_config_path as _get_config_path
    _routed = _get_config_path("cognitive_matrix_assembly", required=False)
    if _routed and os.path.exists(_routed):
        assembly_path = _routed
except Exception as e:
    _logger.debug("模块操作失败: %s", e)
with open(assembly_path, 'r', encoding='utf-8') as f:
    assembly = yaml.safe_load(f)

registered_paths = set()
for region, data in (assembly.get('cognitive_regions', {}) or {}).items():
    for comp in (data.get('components', {}) or {}).values():
        cp = comp.get('class_path', '')
        if cp:
            registered_paths.add(cp)
    for eng in (data.get('engines', {}) or {}).values():
        cp = eng.get('class_path', '')
        if cp:
            registered_paths.add(cp)

print("=" * 80)
print("变体硬编码接线诊断报告")
print("=" * 80)
print(f"\n总计硬编码变体 import: {len(hardcoded_imports)} 处")
print(f"涉及变体类别: {len(by_variant_type)} 个")

# 按问题严重性分类
unregistered_variants = []
registered_variants = []
for cat, items in sorted(by_variant_type.items(), key=lambda x: -len(x[1])):
    # 检查是否注册
    is_reg = any(cat.replace('.', '/') in p.replace('.', '/') for p in registered_paths) or \
             any(any(item['module'] in rp or rp.endswith(item['module'].split('.')[-1]) 
                     for rp in registered_paths) for item in items)
    
    if is_reg:
        registered_variants.append((cat, items))
    else:
        unregistered_variants.append((cat, items))

print(f"\n【未注册变体 — 需要配置化改造】{len(unregistered_variants)} 类")
for cat, items in unregistered_variants[:15]:
    print(f"\n  {cat} ({len(items)} 处引用)")
    for item in items[:3]:
        print(f"    ← {item['file']}: {item['import'][:80]}")
    if len(items) > 3:
        print(f"    ... 还有 {len(items)-3} 处")

print(f"\n【已注册变体 — 需要消除硬编码 import】{len(registered_variants)} 类")
for cat, items in registered_variants[:10]:
    print(f"\n  {cat} ({len(items)} 处引用)")
    for item in items[:2]:
        print(f"    ← {item['file']}: {item['import'][:80]}")
    if len(items) > 2:
        print(f"    ... 还有 {len(items)-2} 处")

# 5. 输出改造建议
print("\n" + "=" * 80)
print("改造策略")
print("=" * 80)
print("""
对未注册变体:
  1. 在 cognitive_matrix_assembly.yaml 中注册为组件
  2. 在 wiring_l4_functional.yaml 中添加 component_refs
  3. 将硬编码 from .variants.xxx import 改为 registry.get_component(name)

对已注册变体:
  1. 消除 from .variants.xxx import
  2. 改为统一工厂: from .factory import create_component
  3. 工厂内部根据配置选择具体变体实现
""")
import logging
_logger = logging.getLogger(__name__)
