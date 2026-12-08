#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tiandao-system 配置文件一致性审计工具
"""
import os
import yaml
import json
from collections import defaultdict, Counter
from pathlib import Path
import re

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
    """安全加载 YAML 文件"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except Exception as e:
        return {"_error": str(e), "_file": str(filepath)}

def find_all_yaml_files(base_dir):
    """查找所有 yaml/yml 文件"""
    yaml_files = []
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.endswith(('.yaml', '.yml')):
                yaml_files.append(Path(root) / f)
    return sorted(yaml_files)

def audit_1_count_and_duplicates():
    """审计1: 统计 configs/ 目录下 yaml 文件，检查重复或冗余配置"""
    print("=" * 80)
    print("【审计1】configs/ 目录 YAML 文件统计与冗余检查")
    print("=" * 80)
    
    yaml_files = find_all_yaml_files(CONFIGS_DIR)
    print(f"\n📊 总 YAML 文件数: {len(yaml_files)}")
    
    # 按子目录分类
    dir_counts = defaultdict(int)
    for f in yaml_files:
        rel = f.relative_to(CONFIGS_DIR)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else "(根目录)"
        dir_counts[top_dir] += 1
    
    print("\n📁 按子目录分布:")
    for d, cnt in sorted(dir_counts.items(), key=lambda x: -x[1]):
        print(f"  {d}: {cnt} 个")
    
    # 检查文件名重复（不同目录下同文件名）
    name_map = defaultdict(list)
    for f in yaml_files:
        name_map[f.name].append(f.relative_to(CONFIGS_DIR))
    
    duplicate_names = {k: v for k, v in name_map.items() if len(v) > 1}
    print(f"\n⚠️  同名文件（不同目录）: {len(duplicate_names)} 个")
    for name, paths in sorted(duplicate_names.items()):
        print(f"  {name}:")
        for p in paths:
            print(f"    - {p}")
    
    # 检查可能冗余的配置
    print("\n🔍 潜在冗余配置检查:")
    redundant_keywords = ['backup', 'deprecated', 'legacy', 'old', 'tmp', 'temp', 'archive', 'superseded']
    redundant_files = []
    for f in yaml_files:
        name_lower = f.name.lower()
        path_lower = str(f.relative_to(CONFIGS_DIR)).lower()
        for kw in redundant_keywords:
            if kw in name_lower or kw in path_lower:
                redundant_files.append(f.relative_to(CONFIGS_DIR))
                break
    
    if redundant_files:
        print(f"  找到 {len(redundant_files)} 个可能的冗余/废弃文件:")
        for f in sorted(redundant_files):
            print(f"    - {f}")
    else:
        print("  未发现明显冗余文件")
    
    return yaml_files

def audit_2_registry_overlap():
    """审计2: 检查各 registry 文件之间的重叠和不一致"""
    print("\n" + "=" * 80)
    print("【审计2】Registry 文件间重叠与一致性检查")
    print("=" * 80)
    
    registry_files = {
        "module_registry": CONFIGS_DIR / "module_registry.yaml",
        "concept_registry": CONFIGS_DIR / "concept_registry.yaml",
        "model_registry": CONFIGS_DIR / "model_registry.yaml",
        "feature_registry": CONFIGS_DIR / "feature_registry.yaml",
        "api_registry": CONFIGS_DIR / "api_registry.yaml",
        "path_registry": _resolve_config("path_registry",
                                         "path_registry.yaml"),
        "interface_registry": _resolve_config("interface_registry",
                                              "interface_registry.yaml"),
        "dependency_registry": _resolve_config("dependency_registry",
                                               "dependency_registry.yaml"),
    }
    
    # 加载所有 registry
    registries = {}
    for name, path in registry_files.items():
        if path.exists():
            registries[name] = load_yaml(path)
            print(f"✅ 加载 {name}: {path.name}")
        else:
            print(f"❌ 缺失 {name}: {path.name}")
    
    # 提取 module_registry 中的模块 ID
    module_ids = set()
    module_paths = set()
    if "module_registry" in registries and registries["module_registry"]:
        modules = registries["module_registry"].get("modules", [])
        for m in modules:
            if isinstance(m, dict):
                mid = m.get("module_id", "")
                mpath = m.get("python_path", "")
                if mid:
                    module_ids.add(mid)
                if mpath:
                    module_paths.add(mpath)
        print(f"\n📦 module_registry: {len(module_ids)} 个模块ID, {len(module_paths)} 个python路径")
    
    # 提取 concept_registry 中的概念
    concept_names = set()
    concept_classes = set()
    concept_files = set()
    if "concept_registry" in registries and registries["concept_registry"]:
        concepts = registries["concept_registry"].get("concepts", {})
        for key, val in concepts.items():
            if isinstance(val, dict):
                concept_names.add(key)
                canon = val.get("canonical", {})
                if isinstance(canon, dict):
                    cls = canon.get("class", "")
                    f = canon.get("file", "")
                    if cls:
                        concept_classes.add(cls)
                    if f:
                        concept_files.add(f)
                for alias in val.get("aliases", []):
                    concept_classes.add(alias)
        print(f"🧠 concept_registry: {len(concept_names)} 个概念, {len(concept_classes)} 个类名")
    
    # 提取 model_registry 中的模型
    model_names = set()
    if "model_registry" in registries and registries["model_registry"]:
        models = registries["model_registry"].get("models", {})
        for key in models.keys():
            model_names.add(key)
        print(f"🤖 model_registry: {len(model_names)} 个模型")
    
    # 提取 feature_registry 中的组件和功能
    feature_components = set()
    features = set()
    if "feature_registry" in registries and registries["feature_registry"]:
        comps = registries["feature_registry"].get("components", {})
        feats = registries["feature_registry"].get("features", {})
        feature_components = set(comps.keys()) if isinstance(comps, dict) else set()
        features = set(feats.keys()) if isinstance(feats, dict) else set()
        print(f"⚡ feature_registry: {len(feature_components)} 个组件, {len(features)} 个功能包")
    
    # 提取 api_registry 中的端点
    api_endpoints = set()
    api_handlers = set()
    if "api_registry" in registries and registries["api_registry"]:
        groups = registries["api_registry"].get("groups", [])
        for group in groups:
            for ep in group.get("endpoints", []):
                path = ep.get("path", "")
                handler = ep.get("handler", "")
                if path:
                    api_endpoints.add(path)
                if handler:
                    api_handlers.add(handler)
        print(f"🌐 api_registry: {len(api_endpoints)} 个API端点, {len(api_handlers)} 个handler")
    
    # 提取 path_registry 中的路径
    path_keys = set()
    path_values = set()
    if "path_registry" in registries and registries["path_registry"]:
        paths = registries["path_registry"].get("paths", {})
        for key, val in paths.items():
            if isinstance(val, dict):
                path_keys.add(key)
                p = val.get("path", "")
                if p:
                    path_values.add(p)
        print(f"📍 path_registry: {len(path_keys)} 个路径键")
    
    # 提取 interface_registry 中的接口
    interface_names = set()
    if "interface_registry" in registries and registries["interface_registry"]:
        interfaces = registries["interface_registry"].get("interfaces", {})
        for key in interfaces.keys():
            interface_names.add(key)
        model_interfaces = registries["interface_registry"].get("model_interfaces", {})
        for key in model_interfaces.keys():
            interface_names.add(key)
        print(f"🔌 interface_registry: {len(interface_names)} 个接口")
    
    # 检查重叠 - 概念类名 vs 模块ID中的类名
    print("\n🔍 重叠检查:")
    
    # 1. 模块ID中的类名 vs 概念注册表中的类名
    module_class_names = set()
    if "module_registry" in registries and registries["module_registry"]:
        for m in registries["module_registry"].get("modules", []):
            if isinstance(m, dict):
                cn = m.get("class_name", "")
                if cn:
                    module_class_names.add(cn)
    
    class_overlap = module_class_names & concept_classes
    if class_overlap:
        print(f"  ⚠️  模块类名 vs 概念类名 重叠: {len(class_overlap)} 个")
        print(f"     示例: {list(class_overlap)[:10]}")
    else:
        print(f"  ✅ 模块类名 vs 概念类名: 无重叠（正常，因为职责不同）")
    
    # 2. path_registry 重复键检查
    if "path_registry" in registries and registries["path_registry"]:
        paths = registries["path_registry"].get("paths", {})
        # 检查路径值重复
        path_val_counter = Counter()
        for key, val in paths.items():
            if isinstance(val, dict):
                p = val.get("path", "")
                if p:
                    path_val_counter[p] += 1
        
        duplicate_paths = {p: c for p, c in path_val_counter.items() if c > 1}
        if duplicate_paths:
            print(f"  ⚠️  path_registry 路径值重复: {len(duplicate_paths)} 处")
            for p, c in sorted(duplicate_paths.items(), key=lambda x: -x[1]):
                keys_with_path = [k for k, v in paths.items() if isinstance(v, dict) and v.get("path") == p]
                print(f"     '{p}' 被 {c} 个键引用: {keys_with_path}")
        else:
            print(f"  ✅ path_registry 路径值: 无重复")
    
    return registries

def audit_3_wiring_duplicates():
    """审计3: 检查 wiring/ 目录下的配置文件是否有重复的接线规则"""
    print("\n" + "=" * 80)
    print("【审计3】wiring/ 目录接线规则重复检查")
    print("=" * 80)
    
    wiring_dir = CONFIGS_DIR / "wiring"
    if not wiring_dir.exists():
        print("❌ wiring/ 目录不存在")
        return {}
    
    wiring_files = find_all_yaml_files(wiring_dir)
    print(f"\n📋 wiring 文件总数: {len(wiring_files)}")
    
    # 按子目录分类
    wiring_subdirs = defaultdict(list)
    for f in wiring_files:
        rel = f.relative_to(wiring_dir)
        if len(rel.parts) > 1:
            wiring_subdirs[rel.parts[0]].append(f.name)
        else:
            wiring_subdirs["(根)"].append(f.name)
    
    print("\n📁 按子目录:")
    for d, files in sorted(wiring_subdirs.items()):
        print(f"  {d}: {len(files)} 个")
    
    # 检查各文件中的规则数量
    print("\n📊 各文件规则统计:")
    all_wirings = []
    for f in wiring_files:
        data = load_yaml(f)
        if data and isinstance(data, dict):
            rel_path = f.relative_to(CONFIGS_DIR)
            # 尝试统计规则数
            rule_count = 0
            for key in ["wirings", "connections", "rules", "modules", "entries"]:
                val = data.get(key)
                if isinstance(val, list):
                    rule_count += len(val)
                elif isinstance(val, dict):
                    rule_count += len(val)
            if rule_count > 0:
                print(f"  {rel_path}: ~{rule_count} 条规则")
                all_wirings.append((str(rel_path), data))
    
    # 检查可能的重复模式
    print("\n🔍 潜在重复接线检查:")
    # 检查文件名暗示的重复
    wiring_names = [f.name for f in wiring_files]
    name_patterns = defaultdict(list)
    for f in wiring_files:
        name = f.stem
        # 提取基础名（去掉数字、变体后缀）
        base = re.sub(r'_\d+$', '', name)
        base = re.sub(r'_(v\d+|variant|copy|backup)$', '', base)
        name_patterns[base].append(f.relative_to(wiring_dir))
    
    similar_names = {k: v for k, v in name_patterns.items() if len(v) > 1}
    if similar_names:
        print(f"  找到 {len(similar_names)} 组可能相关的文件:")
        for base, files in sorted(similar_names.items())[:10]:
            print(f"    {base}: {[str(f) for f in files]}")
    else:
        print("  未发现明显命名相似的文件")
    
    return {"files": wiring_files}

def audit_4_systems_format():
    """审计4: 检查 systems/ 目录下各系统配置的格式规范一致性"""
    print("\n" + "=" * 80)
    print("【审计4】systems/ 目录系统配置格式一致性检查")
    print("=" * 80)
    
    systems_dir = CONFIGS_DIR / "systems"
    if not systems_dir.exists():
        print("❌ systems/ 目录不存在")
        return {}
    
    system_files = list(systems_dir.glob("*/system.yaml"))
    print(f"\n🏛️  系统配置文件数: {len(system_files)}")
    
    # 定义期望的字段
    expected_top_keys = {"system", "capabilities", "dependencies", "init_order"}
    expected_system_keys = {"name", "chinese_name", "version", "description", "layer", "type", 
                           "base_class", "entry_class", "entry_file", "active", "components"}
    
    results = []
    for sf in sorted(system_files):
        data = load_yaml(sf)
        sys_name = sf.parent.name
        if not data or "_error" in data:
            print(f"  ❌ {sys_name}: 加载失败 - {data.get('_error', 'unknown') if data else 'empty'}")
            continue
        
        # 检查顶层键
        top_keys = set(data.keys())
        missing_top = expected_top_keys - top_keys
        extra_top = top_keys - expected_top_keys - {"components", "architecture"}
        
        # 检查 system 子键
        sys_data = data.get("system", {})
        sys_keys = set(sys_data.keys()) if isinstance(sys_data, dict) else set()
        missing_sys = expected_system_keys - sys_keys
        extra_sys = sys_keys - expected_system_keys - {"is_core"}
        
        results.append({
            "name": sys_name,
            "missing_top": missing_top,
            "extra_top": extra_top,
            "missing_sys": missing_sys,
            "extra_sys": extra_sys,
            "has_components": "components" in data or "components" in sys_keys,
        })
    
    # 输出结果
    print("\n📋 格式一致性分析:")
    all_missing_top = Counter()
    all_missing_sys = Counter()
    
    for r in results:
        status = "✅" if not r["missing_top"] and not r["missing_sys"] else "⚠️"
        print(f"\n  {status} {r['name']}:")
        if r["missing_top"]:
            print(f"     缺失顶层键: {r['missing_top']}")
            for k in r["missing_top"]:
                all_missing_top[k] += 1
        if r["missing_sys"]:
            print(f"     缺失system子键: {r['missing_sys']}")
            for k in r["missing_sys"]:
                all_missing_sys[k] += 1
        if r["extra_top"]:
            print(f"     额外顶层键: {r['extra_top']}")
        if not r["has_components"]:
            print(f"     ℹ️  无 components 详细列表")
    
    # 统计最常缺失的字段
    if all_missing_top:
        print(f"\n📊 最常缺失的顶层字段:")
        for k, c in all_missing_top.most_common():
            print(f"  {k}: 缺失 {c}/{len(results)} 个系统")
    
    if all_missing_sys:
        print(f"\n📊 最常缺失的system字段:")
        for k, c in all_missing_sys.most_common():
            print(f"  {k}: 缺失 {c}/{len(results)} 个系统")
    
    # 检查 init_order 连续性
    init_orders = []
    for r in results:
        # 需要重新读取获取 init_order
        sf = systems_dir / r["name"] / "system.yaml"
        data = load_yaml(sf)
        if data and isinstance(data, dict) and "init_order" in data:
            init_orders.append((r["name"], data["init_order"]))
    
    if init_orders:
        print(f"\n🔢 初始化顺序 (共 {len(init_orders)} 个):")
        for name, order in sorted(init_orders, key=lambda x: x[1]):
            print(f"  {order}. {name}")
    
    return results

def audit_5_environment_consistency():
    """审计5: 检查 environment/ 目录下配置的一致性"""
    print("\n" + "=" * 80)
    print("【审计5】environment/ 目录配置一致性检查")
    print("=" * 80)
    
    env_dir = CONFIGS_DIR / "environment"
    if not env_dir.exists():
        print("❌ environment/ 目录不存在")
        return {}
    
    env_files = list(env_dir.glob("*.yaml"))
    print(f"\n🌍 环境配置文件: {len(env_files)} 个")
    for f in sorted(env_files):
        print(f"  - {f.name}")
    
    # 加载所有环境配置
    env_configs = {}
    for f in env_files:
        env_configs[f.stem] = load_yaml(f)
    
    # 分析 base.yaml 结构
    base = env_configs.get("base", {})
    if not base:
        print("❌ 缺少 base.yaml")
        return {}
    
    base_top_keys = set(base.keys())
    print(f"\n📋 base.yaml 顶层键: {base_top_keys}")
    
    # 检查各环境配置是否只覆盖差异（最佳实践）
    print("\n🔍 环境配置覆盖分析:")
    for env_name, config in sorted(env_configs.items()):
        if env_name == "base" or not config:
            continue
        
        env_keys = set(config.keys())
        # 检查是否有 base 中不存在的键
        extra_keys = env_keys - base_top_keys
        print(f"\n  {env_name}:")
        print(f"    顶层键数: {len(env_keys)}")
        if extra_keys:
            print(f"    ⚠️  base 中不存在的键: {extra_keys}")
        
        # 检查各节的覆盖情况
        for section in base_top_keys:
            if section.startswith("_"):
                continue
            base_section = base.get(section, {})
            env_section = config.get(section, {})
            if isinstance(base_section, dict) and isinstance(env_section, dict):
                base_keys = set(base_section.keys())
                env_keys_sec = set(env_section.keys())
                covered = base_keys & env_keys_sec
                if covered:
                    print(f"    {section}: 覆盖 {len(covered)}/{len(base_keys)} 个字段")
    
    return env_configs

def audit_6_invalid_references():
    """审计6: 检查配置文件是否引用了不存在的模块或路径"""
    print("\n" + "=" * 80)
    print("【审计6】配置文件引用有效性检查")
    print("=" * 80)
    
    issues = []
    
    # 1. 检查 module_registry 中的 python_path
    print("\n📦 检查 module_registry 模块路径有效性...")
    module_reg = load_yaml(CONFIGS_DIR / "module_registry.yaml")
    if module_reg and "modules" in module_reg:
        valid_count = 0
        invalid_count = 0
        invalid_modules = []
        
        for m in module_reg.get("modules", []):
            if not isinstance(m, dict):
                continue
            py_path = m.get("python_path", "")
            mid = m.get("module_id", "")
            
            if py_path:
                # 转换为文件路径
                rel_path = py_path.replace('.', '/')
                # 检查是否为目录（包）或文件
                possible_paths = [
                    SRC_DIR / f"{rel_path}.py",
                    SRC_DIR / rel_path / "__init__.py",
                ]
                # 也检查 src/systems 下
                possible_paths.append(PROJECT_ROOT / f"{rel_path}.py")
                possible_paths.append(PROJECT_ROOT / rel_path / "__init__.py")
                
                exists = any(p.exists() for p in possible_paths)
                if exists:
                    valid_count += 1
                else:
                    invalid_count += 1
                    invalid_modules.append((mid, py_path))
        
        print(f"  有效模块路径: {valid_count}")
        print(f"  无效模块路径: {invalid_count}")
        if invalid_modules:
            print(f"\n  ⚠️  无效路径示例 (前20个):")
            for mid, path in invalid_modules[:20]:
                print(f"    - {mid}: {path}")
            issues.append(("module_registry", f"{invalid_count} 个模块路径无效"))
    
    # 2. 检查 path_registry 中的路径
    print("\n📍 检查 path_registry 路径有效性...")
    path_reg = load_yaml(_resolve_config("path_registry", "path_registry.yaml"))
    if path_reg and "paths" in path_reg:
        valid_paths = 0
        invalid_paths = 0
        invalid_path_list = []
        
        for key, val in path_reg.get("paths", {}).items():
            if not isinstance(val, dict):
                continue
            p = val.get("path", "")
            if p:
                full_path = PROJECT_ROOT / p
                # 目录或文件都算
                if full_path.exists() or p.endswith('.db') or p.endswith('.json'):
                    valid_paths += 1
                else:
                    # 检查是否是动态创建的路径（带 pattern 标记）
                    if val.get("pattern") or val.get("protected"):
                        valid_paths += 1  # 模式路径不算无效
                    else:
                        invalid_paths += 1
                        invalid_path_list.append((key, p))
        
        print(f"  有效路径: {valid_paths}")
        print(f"  无效路径: {invalid_paths}")
        if invalid_path_list:
            print(f"\n  ⚠️  无效路径示例 (前20个):")
            for key, p in invalid_path_list[:20]:
                print(f"    - {key}: {p}")
            issues.append(("path_registry", f"{invalid_paths} 个路径不存在"))
    
    # 3. 检查 concept_registry 中的文件路径
    print("\n🧠 检查 concept_registry 文件路径有效性...")
    concept_reg = load_yaml(CONFIGS_DIR / "concept_registry.yaml")
    if concept_reg and "concepts" in concept_reg:
        valid_files = 0
        invalid_files = 0
        invalid_concepts = []
        
        for key, val in concept_reg.get("concepts", {}).items():
            if not isinstance(val, dict):
                continue
            canon = val.get("canonical", {})
            if isinstance(canon, dict):
                f = canon.get("file", "")
                if f:
                    full_path = SRC_DIR / f
                    # 也检查 src 下直接
                    alt_path = PROJECT_ROOT / f
                    if full_path.exists() or alt_path.exists():
                        valid_files += 1
                    else:
                        invalid_files += 1
                        invalid_concepts.append((key, f))
        
        print(f"  有效文件: {valid_files}")
        print(f"  无效文件: {invalid_files}")
        if invalid_concepts:
            print(f"\n  ⚠️  无效概念路径示例 (前20个):")
            for c, f in invalid_concepts[:20]:
                print(f"    - {c}: {f}")
            issues.append(("concept_registry", f"{invalid_files} 个概念文件路径不存在"))
    
    # 4. 检查 systems 配置中的 entry_file
    print("\n🏛️  检查 systems 配置入口文件有效性...")
    systems_dir = CONFIGS_DIR / "systems"
    system_files = list(systems_dir.glob("*/system.yaml"))
    valid_entries = 0
    invalid_entries = 0
    invalid_systems = []
    
    for sf in sorted(system_files):
        data = load_yaml(sf)
        if not data or "system" not in data:
            continue
        sys_data = data["system"]
        entry_file = sys_data.get("entry_file", "")
        sys_name = sys_data.get("name", sf.parent.name)
        
        if entry_file:
            full_path = PROJECT_ROOT / entry_file
            alt_path = SRC_DIR / entry_file
            if full_path.exists() or alt_path.exists():
                valid_entries += 1
            else:
                invalid_entries += 1
                invalid_systems.append((sys_name, entry_file))
    
    print(f"  有效入口文件: {valid_entries}")
    print(f"  无效入口文件: {invalid_entries}")
    if invalid_systems:
        print(f"\n  ⚠️  无效系统入口:")
        for name, f in invalid_systems:
            print(f"    - {name}: {f}")
        issues.append(("systems", f"{invalid_entries} 个系统入口文件不存在"))
    
    if issues:
        print(f"\n❗ 引用问题汇总: {len(issues)} 项")
        for category, desc in issues:
            print(f"  - {category}: {desc}")
    else:
        print("\n✅ 所有引用检查通过")
    
    return issues

def main():
    print("🔍 Tiandao-system 配置文件一致性审计")
    print(f"📁 项目路径: {PROJECT_ROOT}")
    print()
    
    yaml_files = audit_1_count_and_duplicates()
    registries = audit_2_registry_overlap()
    wiring = audit_3_wiring_duplicates()
    systems = audit_4_systems_format()
    envs = audit_5_environment_consistency()
    refs = audit_6_invalid_references()
    
    print("\n" + "=" * 80)
    print("📊 审计总结")
    print("=" * 80)
    print(f"""
  1. YAML文件统计: {len(yaml_files)} 个配置文件
  2. Registry文件: 8个核心注册表
  3. Wiring文件: 多个接线配置文件
  4. 系统配置: 多个天字级系统
  5. 环境配置: 多环境配置体系
  6. 引用问题: {len(refs)} 项需要关注
    """)
    
    print("✅ 审计完成！详细报告见上方输出。")

if __name__ == "__main__":
    main()
