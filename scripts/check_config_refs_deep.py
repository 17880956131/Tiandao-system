#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件引用有效性深度检查
"""
import os
import yaml
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
SRC_DIR = PROJECT_ROOT / "src"


import logging
_logger = logging.getLogger(__name__)
def _resolve_config(route_name, filename):
    """[P327] 优先走配置路由（配置文件可能已迁移到子目录），失败回退 configs/ 根。"""
    try:
        import sys
        if str(SRC_DIR) not in sys.path:
            sys.path.insert(0, str(SRC_DIR))
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(route_name, required=False)
        if routed:
            return Path(routed)
    except Exception as e:
        _logger.debug("_resolve_config 操作失败: %s", e)
    return CONFIGS_DIR / filename


def load_yaml(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except Exception as e:
        return None


def load_module_registry():
    """加载 module_registry（切片目录优先，单文件回退，Phase 10-补丁17）。
    返回 {"modules": [...]} 结构或 None。
    """
    registry_dir = CONFIGS_DIR / "module_registry"
    if registry_dir.is_dir():
        modules = []
        for f in sorted(registry_dir.rglob("[0-9]*.yaml")):
            data = load_yaml(f)
            if data and isinstance(data, dict):
                modules.extend(data.get("modules", []) or [])
        return {"modules": modules} if modules else None
    return load_yaml(CONFIGS_DIR / "module_registry.yaml")


def find_python_files(base_dir):
    py_files = set()
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.endswith('.py'):
                full = Path(root) / f
                rel = full.relative_to(base_dir)
                py_files.add(str(rel).replace('\\', '/'))
    return py_files


def python_path_to_filepath(py_path, search_roots):
    rel = py_path.replace('.', '/')
    candidates = []
    for root in search_roots:
        candidates.append(root / f"{rel}.py")
        candidates.append(root / rel / "__init__.py")
    return candidates


def check_module_registry():
    print("=" * 80)
    print("【检查1】module_registry.yaml 模块路径有效性")
    print("=" * 80)
    
    module_reg = load_module_registry()
    if not module_reg or "modules" not in module_reg:
        print("❌ 无法加载 module_registry")
        return
    
    modules = module_reg["modules"]
    print(f"\n📊 总模块数: {len(modules)}")
    
    search_roots = [SRC_DIR, PROJECT_ROOT]
    
    valid = 0
    invalid = 0
    invalid_details = []
    
    for m in modules:
        if not isinstance(m, dict):
            continue
        py_path = m.get("python_path", "")
        mid = m.get("module_id", "")
        
        if not py_path:
            continue
        
        candidates = python_path_to_filepath(py_path, search_roots)
        exists = any(p.exists() for p in candidates)
        
        if exists:
            valid += 1
        else:
            invalid += 1
            invalid_details.append((mid, py_path))
    
    print(f"\n✅ 有效模块: {valid}")
    print(f"❌ 无效模块: {invalid}")
    
    if invalid_details:
        print(f"\n📋 无效模块分类统计:")
        
        prefix_count = defaultdict(int)
        for mid, pypath in invalid_details:
            parts = pypath.split('.')
            if len(parts) >= 2:
                prefix = f"{parts[0]}.{parts[1]}"
            else:
                prefix = parts[0] if parts else "unknown"
            prefix_count[prefix] += 1
        
        for prefix, count in sorted(prefix_count.items(), key=lambda x: -x[1])[:15]:
            print(f"  {prefix}: {count} 个")
        
        print(f"\n🔍 前30个无效模块:")
        for i, (mid, pypath) in enumerate(invalid_details[:30]):
            print(f"  {i+1}. {mid}: {pypath}")
    
    return invalid_details


def check_path_registry():
    print("\n" + "=" * 80)
    print("【检查2】path_registry.yaml 路径有效性")
    print("=" * 80)
    
    path_reg = load_yaml(_resolve_config("path_registry", "path_registry.yaml"))
    if not path_reg or "paths" not in path_reg:
        print("❌ 无法加载 path_registry.yaml")
        return
    
    paths = path_reg["paths"]
    print(f"\n📊 总路径键: {len(paths)}")
    
    valid = 0
    invalid = 0
    invalid_details = []
    dynamic = 0
    
    for key, val in paths.items():
        if not isinstance(val, dict):
            continue
        p = val.get("path", "")
        
        if not p:
            continue
        
        if val.get("pattern") or val.get("dynamic") or val.get("auto_create"):
            dynamic += 1
            valid += 1
            continue
        
        full_path = PROJECT_ROOT / p
        if full_path.exists():
            valid += 1
        else:
            if p.endswith(('.db', '.json', '.log', '.txt')):
                valid += 1
            else:
                invalid += 1
                invalid_details.append((key, p, val.get("description", "")))
    
    print(f"\n✅ 有效路径: {valid} (含动态/自动创建: {dynamic})")
    print(f"❌ 无效路径: {invalid}")
    
    if invalid_details:
        print(f"\n📋 无效路径列表:")
        for i, (key, path, desc) in enumerate(invalid_details):
            print(f"  {i+1}. {key}: {path}")
            if desc:
                print(f"     ({desc})")
    
    return invalid_details


def check_concept_registry():
    print("\n" + "=" * 80)
    print("【检查3】concept_registry.yaml 文件路径有效性")
    print("=" * 80)
    
    concept_reg = load_yaml(CONFIGS_DIR / "concept_registry.yaml")
    if not concept_reg or "concepts" not in concept_reg:
        print("❌ 无法加载 concept_registry.yaml")
        return
    
    concepts = concept_reg["concepts"]
    print(f"\n📊 总概念数: {len(concepts)}")
    
    valid = 0
    invalid = 0
    invalid_details = []
    
    search_roots = [SRC_DIR, PROJECT_ROOT]
    
    for key, val in concepts.items():
        if not isinstance(val, dict):
            continue
        canon = val.get("canonical", {})
        if not isinstance(canon, dict):
            continue
        f = canon.get("file", "")
        
        if not f:
            continue
        
        exists = False
        for root in search_roots:
            if (root / f).exists():
                exists = True
                break
        
        if exists:
            valid += 1
        else:
            invalid += 1
            cls = canon.get("class", "")
            invalid_details.append((key, f, cls))
    
    print(f"\n✅ 有效文件: {valid}")
    print(f"❌ 无效文件: {invalid}")
    
    if invalid_details:
        print(f"\n📋 无效概念文件:")
        for i, (concept, filepath, cls) in enumerate(invalid_details):
            print(f"  {i+1}. {concept}: {filepath}")
            if cls:
                print(f"     类名: {cls}")
    
    return invalid_details


def check_systems_entry():
    print("\n" + "=" * 80)
    print("【检查4】systems 配置入口文件有效性")
    print("=" * 80)
    
    systems_dir = CONFIGS_DIR / "systems"
    if not systems_dir.exists():
        print("❌ systems/ 目录不存在")
        return
    
    system_files = list(systems_dir.glob("*/system.yaml"))
    print(f"\n📊 系统配置数: {len(system_files)}")
    
    valid = 0
    invalid = 0
    invalid_details = []
    
    for sf in sorted(system_files):
        data = load_yaml(sf)
        if not data or "system" not in data:
            continue
        
        sys_data = data["system"]
        sys_name = sys_data.get("name", sf.parent.name)
        entry_file = sys_data.get("entry_file", "")
        entry_class = sys_data.get("entry_class", "")
        
        if not entry_file:
            continue
        
        full_path = PROJECT_ROOT / entry_file
        src_path = SRC_DIR / entry_file
        
        if full_path.exists() or src_path.exists():
            valid += 1
        else:
            invalid += 1
            invalid_details.append((sys_name, entry_file, entry_class))
    
    print(f"\n✅ 有效入口: {valid}")
    print(f"❌ 无效入口: {invalid}")
    
    if invalid_details:
        print(f"\n📋 无效系统入口:")
        for i, (name, filepath, cls) in enumerate(invalid_details):
            print(f"  {i+1}. {name}: {filepath}")
            if cls:
                print(f"     类名: {cls}")
    
    return invalid_details


def check_wiring_module_refs():
    print("\n" + "=" * 80)
    print("【检查5】wiring 配置中的模块引用")
    print("=" * 80)
    
    wiring_dir = CONFIGS_DIR / "wiring"
    if not wiring_dir.exists():
        print("❌ wiring/ 目录不存在")
        return
    
    module_reg = load_module_registry()
    module_ids = set()
    module_classes = set()
    if module_reg and "modules" in module_reg:
        for m in module_reg["modules"]:
            if isinstance(m, dict):
                mid = m.get("module_id", "")
                cls = m.get("class_name", "")
                if mid:
                    module_ids.add(mid)
                if cls:
                    module_classes.add(cls)
    
    print(f"\n📊 module_registry 中有 {len(module_ids)} 个模块ID")
    
    wiring_rules_file = wiring_dir / "wiring_rules.yaml"
    if not wiring_rules_file.exists():
        print("❌ wiring_rules.yaml 不存在")
        return
    
    data = load_yaml(wiring_rules_file)
    rules = data if isinstance(data, list) else []
    
    print(f"📊 wiring_rules.yaml 有 {len(rules)} 条规则")
    
    sources = set()
    targets = set()
    for r in rules:
        if isinstance(r, dict):
            src = r.get("source", "")
            dst = r.get("target", "")
            if isinstance(src, list):
                for s in src:
                    if s:
                        sources.add(s)
            elif src:
                sources.add(src)
            if isinstance(dst, list):
                for d in dst:
                    if d:
                        targets.add(d)
            elif dst:
                targets.add(dst)
    
    all_refs = sources | targets
    print(f"📊 引用的节点数: {len(all_refs)} (source: {len(sources)}, target: {len(targets)})")
    
    in_registry = all_refs & module_ids
    not_in_registry = all_refs - module_ids
    
    print(f"\n✅ 在 module_registry 中: {len(in_registry)}")
    print(f"❌ 不在 module_registry 中: {len(not_in_registry)}")
    
    if not_in_registry:
        print(f"\n📋 未注册的节点 (前30个):")
        for i, ref in enumerate(sorted(list(not_in_registry))[:30]):
            print(f"  {i+1}. {ref}")
    
    return not_in_registry


def main():
    print("🔍 配置文件引用有效性深度检查")
    print(f"📁 项目路径: {PROJECT_ROOT}")
    
    inv_modules = check_module_registry()
    inv_paths = check_path_registry()
    inv_concepts = check_concept_registry()
    inv_systems = check_systems_entry()
    inv_wiring = check_wiring_module_refs()
    
    print("\n" + "=" * 80)
    print("📊 引用检查总结")
    print("=" * 80)
    
    total_issues = (
        len(inv_modules or []) + 
        len(inv_paths or []) + 
        len(inv_concepts or []) + 
        len(inv_systems or []) + 
        len(inv_wiring or [])
    )
    
    print(f"""
  1. module_registry 无效模块: {len(inv_modules or [])} 个
  2. path_registry 无效路径: {len(inv_paths or [])} 个
  3. concept_registry 无效文件: {len(inv_concepts or [])} 个
  4. systems 无效入口: {len(inv_systems or [])} 个
  5. wiring 未注册节点: {len(inv_wiring or [])} 个
  
  总计问题数: {total_issues}
    """)
    
    print("✅ 引用检查完成！")


if __name__ == "__main__":
    main()
