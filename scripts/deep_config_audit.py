#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tiandao-system 深度配置一致性审计工具
"""
import os
import yaml
import json
from collections import defaultdict, Counter
from pathlib import Path
import hashlib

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
        return {"_error": str(e), "_file": str(filepath)}


def extract_rules(data, rel_path):
    rules = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and ('source' in item or 'id' in item):
                rules.append(item)
    elif isinstance(data, dict):
        for key in ["wirings", "wiring_rules", "rules", "connections"]:
            val = data.get(key, [])
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        rules.append(item)
    return rules


def deep_audit_wiring_duplicates():
    print("=" * 80)
    print("【深度审计】wiring 规则重复检查")
    print("=" * 80)
    
    wiring_dir = CONFIGS_DIR / "wiring"
    
    all_rules = []
    rule_sources = defaultdict(list)
    file_rule_counts = {}
    
    yaml_files = []
    for root, dirs, files in os.walk(wiring_dir):
        for f in files:
            if f.endswith(('.yaml', '.yml')):
                yaml_files.append(Path(root) / f)
    
    print(f"\n📁 检查 wiring 文件: {len(yaml_files)} 个")
    
    for f in sorted(yaml_files):
        data = load_yaml(f)
        if not data:
            continue
        
        rel_path = str(f.relative_to(CONFIGS_DIR))
        rules = extract_rules(data, rel_path)
        file_rule_counts[rel_path] = len(rules)
        
        for rule in rules:
            if isinstance(rule, dict):
                rule_signature = json.dumps(rule, sort_keys=True, default=str)
                rule_hash = hashlib.md5(rule_signature.encode()).hexdigest()
                all_rules.append((rule_hash, rule, rel_path))
                rule_sources[rule_hash].append(rel_path)
    
    print(f"\n📊 各文件规则数:")
    for path, count in sorted(file_rule_counts.items(), key=lambda x: -x[1])[:15]:
        print(f"  {path}: {count} 条")
    
    print(f"\n📊 总接线规则数: {len(all_rules)}")
    
    duplicate_rules = {h: sources for h, sources in rule_sources.items() if len(sources) > 1}
    print(f"⚠️  完全重复规则: {len(duplicate_rules)} 条")
    
    if duplicate_rules:
        print("\n🔍 重复规则详情 (前10组):")
        for i, (h, sources) in enumerate(list(duplicate_rules.items())[:10]):
            sample_rule = next(r for hh, r, _ in all_rules if hh == h)
            src = sample_rule.get('source', '?')
            dst = sample_rule.get('target', sample_rule.get('destination', '?'))
            rid = sample_rule.get('id', '?')
            print(f"\n  重复组 #{i+1} (出现在 {len(sources)} 个文件):")
            for s in sources:
                print(f"    - {s}")
            print(f"    规则ID: {rid}")
            print(f"    规则: {src} -> {dst}")
    
    wiring_rules_file = wiring_dir / "wiring_rules.yaml"
    if wiring_rules_file.exists():
        data = load_yaml(wiring_rules_file)
        rules = data if isinstance(data, list) else data.get("wirings", data.get("wiring_rules", []))
        print(f"\n📋 wiring_rules.yaml 规则数: {len(rules)}")
        
        source_target_pairs = []
        id_set = set()
        dup_ids = []
        for r in rules:
            if isinstance(r, dict):
                src = r.get('source', '')
                dst = r.get('target', r.get('destination', ''))
                rid = r.get('id', '')
                src_str = json.dumps(src, sort_keys=True, default=str) if not isinstance(src, str) else src
                dst_str = json.dumps(dst, sort_keys=True, default=str) if not isinstance(dst, str) else dst
                source_target_pairs.append((src_str, dst_str))
                if rid and rid in id_set:
                    dup_ids.append(rid)
                if rid:
                    id_set.add(rid)
        
        pair_counter = Counter(source_target_pairs)
        dup_pairs = {p: c for p, c in pair_counter.items() if c > 1}
        print(f"⚠️  同文件内重复ID: {len(dup_ids)} 个")
        print(f"⚠️  同文件内重复(source->target)对: {len(dup_pairs)} 对")
        if dup_pairs:
            print("  前10个重复对:")
            for (src, dst), cnt in list(dup_pairs.items())[:10]:
                print(f"    {src} -> {dst}: {cnt} 次")
    
    return len(duplicate_rules)


def deep_audit_registry_consistency():
    print("\n" + "=" * 80)
    print("【深度审计】Registry 间一致性深度检查")
    print("=" * 80)
    
    module_reg = load_yaml(CONFIGS_DIR / "module_registry.yaml")
    concept_reg = load_yaml(CONFIGS_DIR / "concept_registry.yaml")
    model_reg = load_yaml(CONFIGS_DIR / "model_registry.yaml")
    path_reg = load_yaml(_resolve_config("path_registry", "path_registry.yaml"))
    interface_reg = load_yaml(_resolve_config("interface_registry",
                                              "interface_registry.yaml"))
    dependency_reg = load_yaml(_resolve_config("dependency_registry",
                                               "dependency_registry.yaml"))
    feature_reg = load_yaml(CONFIGS_DIR / "feature_registry.yaml")
    api_reg = load_yaml(CONFIGS_DIR / "api_registry.yaml")
    alias_reg = load_yaml(CONFIGS_DIR / "alias_registry.yaml")
    
    module_paths = set()
    module_classes = set()
    if module_reg and "modules" in module_reg:
        for m in module_reg["modules"]:
            if isinstance(m, dict):
                p = m.get("python_path", "")
                c = m.get("class_name", "")
                if p:
                    module_paths.add(p)
                if c:
                    module_classes.add(c)
    
    concept_classes = set()
    concept_files = set()
    if concept_reg and "concepts" in concept_reg:
        for key, val in concept_reg["concepts"].items():
            if isinstance(val, dict):
                canon = val.get("canonical", {})
                if isinstance(canon, dict):
                    cls = canon.get("class", "")
                    f = canon.get("file", "")
                    if cls:
                        concept_classes.add(cls)
                    if f:
                        concept_files.add(f)
                for alias in val.get("aliases", []):
                    if isinstance(alias, str):
                        concept_classes.add(alias)
    
    print(f"\n📦 module_registry: {len(module_paths)} 个路径, {len(module_classes)} 个类名")
    print(f"🧠 concept_registry: {len(concept_classes)} 个类名, {len(concept_files)} 个文件")
    
    overlap_classes = module_classes & concept_classes
    print(f"\n🔍 模块类名 ∩ 概念类名 = {len(overlap_classes)} 个")
    if overlap_classes:
        print("  重叠类名列表:")
        for cls in sorted(overlap_classes):
            print(f"    - {cls}")
    
    model_names = set()
    if model_reg and "models" in model_reg:
        model_names = set(model_reg["models"].keys())
    print(f"\n🤖 model_registry: {len(model_names)} 个模型")
    
    feature_components = set()
    if feature_reg and "components" in feature_reg:
        feature_components = set(feature_reg["components"].keys())
    print(f"⚡ feature_registry 组件: {len(feature_components)} 个")
    
    feat_in_module = feature_components & module_classes
    print(f"  feature组件在module_registry中: {len(feat_in_module)}/{len(feature_components)}")
    
    interface_names = set()
    if interface_reg:
        for key in ["interfaces", "model_interfaces", "service_interfaces"]:
            if key in interface_reg and isinstance(interface_reg[key], dict):
                interface_names.update(interface_reg[key].keys())
    print(f"\n🔌 interface_registry: {len(interface_names)} 个接口")
    
    if dependency_reg:
        dep_keys = set(dependency_reg.keys())
        print(f"📎 dependency_registry: {len(dep_keys)} 个顶层键")
    
    print(f"\n📝 alias_registry: ", end="")
    if alias_reg:
        alias_count = len(alias_reg) if isinstance(alias_reg, dict) else 0
        print(f"{alias_count} 个别名条目")
    
    print(f"\n🌐 api_registry: ", end="")
    if api_reg and "groups" in api_reg:
        total_eps = sum(len(g.get("endpoints", [])) for g in api_reg["groups"])
        print(f"{len(api_reg['groups'])} 个分组, {total_eps} 个端点")
    
    path_keys = set()
    if path_reg and "paths" in path_reg:
        path_keys = set(path_reg["paths"].keys())
    print(f"\n📍 path_registry: {len(path_keys)} 个路径键")
    
    print("\n" + "-" * 60)
    print("📊 跨 registry 引用完整性检查")
    print("-" * 60)
    
    issues = []
    
    concept_file_mod_paths = set()
    for f in concept_files:
        if f.endswith('.py'):
            mod_path = f.replace('/', '.').replace('\\', '.')[:-3]
            concept_file_mod_paths.add(mod_path)
    
    concept_mod_in_module = concept_file_mod_paths & module_paths
    print(f"\n  concept文件路径 -> 模块路径匹配: {len(concept_mod_in_module)}/{len(concept_file_mod_paths)}")
    missing_concept_mods = concept_file_mod_paths - module_paths
    if missing_concept_mods:
        print(f"  ⚠️  concept文件未在module_registry注册: {len(missing_concept_mods)} 个")
        for m in sorted(list(missing_concept_mods))[:10]:
            print(f"    - {m}")
        issues.append(f"concept_registry中有{len(missing_concept_mods)}个文件路径未在module_registry注册")
    
    return issues


def audit_layer_config_consistency():
    print("\n" + "=" * 80)
    print("【深度审计】layers 配置一致性检查")
    print("=" * 80)
    
    layers_dir = CONFIGS_DIR / "layers"
    if not layers_dir.exists():
        print("❌ layers/ 目录不存在")
        return []
    
    main_layers = load_yaml(layers_dir / "layers.yaml")
    print(f"\n📋 layers.yaml 顶层键: {list(main_layers.keys()) if main_layers else 'empty'}")
    
    layer_files = list(layers_dir.glob("layer*.yaml"))
    print(f"\n📁 层级配置文件: {len(layer_files)} 个")
    for f in sorted(layer_files):
        print(f"  - {f.name}")
    
    subdirs = [d for d in layers_dir.iterdir() if d.is_dir() and d.name.startswith("layer")]
    print(f"\n📂 层级子目录: {len(subdirs)} 个")
    for d in sorted(subdirs):
        files = list(d.glob("*.yaml"))
        print(f"  {d.name}/: {len(files)} 个文件")
        for f in sorted(files):
            print(f"    - {f.name}")
    
    issues = []
    for subdir in subdirs:
        parent_file = layers_dir / f"{subdir.name}.yaml"
        if not parent_file.exists():
            print(f"\n  ⚠️  {subdir.name}/ 子目录存在但无对应 {subdir.name}.yaml 父配置")
            issues.append(f"{subdir.name}有子目录但无父配置文件")
    
    return issues


def audit_duplicate_yaml_content():
    print("\n" + "=" * 80)
    print("【深度审计】YAML 文件内容重复检查")
    print("=" * 80)
    
    yaml_files = []
    for root, dirs, files in os.walk(CONFIGS_DIR):
        for f in files:
            if f.endswith(('.yaml', '.yml')):
                yaml_files.append(Path(root) / f)
    
    print(f"\n📊 检查 {len(yaml_files)} 个 YAML 文件内容相似度...")
    
    file_hashes = {}
    for f in yaml_files:
        try:
            content = f.read_text(encoding='utf-8')
            content_hash = hashlib.md5(content.encode()).hexdigest()
            rel = str(f.relative_to(CONFIGS_DIR))
            if content_hash not in file_hashes:
                file_hashes[content_hash] = []
            file_hashes[content_hash].append(rel)
        except Exception as e:
            _logger.debug("audit_duplicate_yaml_content 操作失败: %s", e)
    
    exact_duplicates = {h: files for h, files in file_hashes.items() if len(files) > 1}
    print(f"\n⚠️  完全相同内容的文件: {len(exact_duplicates)} 组")
    if exact_duplicates:
        for h, files in exact_duplicates.items():
            print(f"\n  完全相同的文件组:")
            for f in files:
                print(f"    - {f}")
    
    return len(exact_duplicates)


def audit_path_duplicates_detail():
    print("\n" + "=" * 80)
    print("【深度审计】path_registry 重复路径详细分析")
    print("=" * 80)
    
    path_reg = load_yaml(_resolve_config("path_registry", "path_registry.yaml"))
    if not path_reg or "paths" not in path_reg:
        print("❌ path_registry 加载失败")
        return []
    
    paths = path_reg["paths"]
    
    path_val_map = defaultdict(list)
    for key, val in paths.items():
        if isinstance(val, dict):
            p = val.get("path", "")
            if p:
                path_val_map[p].append(key)
    
    duplicate_paths = {p: keys for p, keys in path_val_map.items() if len(keys) > 1}
    print(f"\n📊 路径值重复: {len(duplicate_paths)} 处")
    
    for p, keys in sorted(duplicate_paths.items()):
        print(f"\n  路径: {p}")
        print(f"  被以下键引用:")
        for k in keys:
            val = paths[k]
            desc = val.get("description", "") if isinstance(val, dict) else ""
            print(f"    - {k}: {desc}")
    
    print("\n" + "-" * 60)
    print("🔍 命名模式分析:")
    
    data_prefixed = [k for k in paths.keys() if k.startswith("data_")]
    print(f"\n  data_ 前缀的键: {len(data_prefixed)} 个")
    
    dir_suffixed = [k for k in paths.keys() if k.endswith("_dir")]
    print(f"  _dir 后缀的键: {len(dir_suffixed)} 个")
    
    both_pattern = [k for k in paths.keys() if k.startswith("data_") and k.endswith("_dir")]
    print(f"  data_*_dir 模式: {len(both_pattern)} 个")
    
    simple_dir = [k for k in paths.keys() if k.endswith("_dir") and not k.startswith("data_")]
    print(f"  *_dir (无data_前缀): {len(simple_dir)} 个")
    
    print(f"\n  推测冗余模式: data_*_dir 和 *_dir 可能指向同一路径")
    for p, keys in duplicate_paths.items():
        data_keys = [k for k in keys if k.startswith("data_")]
        non_data_keys = [k for k in keys if not k.startswith("data_")]
        if data_keys and non_data_keys:
            print(f"    - {p}: {non_data_keys} vs {data_keys}")
    
    return list(duplicate_paths.keys())


def main():
    print("🔍 Tiandao-system 深度配置一致性审计")
    print(f"📁 项目路径: {PROJECT_ROOT}")
    
    dup_wiring = deep_audit_wiring_duplicates()
    reg_issues = deep_audit_registry_consistency()
    layer_issues = audit_layer_config_consistency()
    dup_content = audit_duplicate_yaml_content()
    dup_paths = audit_path_duplicates_detail()
    
    print("\n" + "=" * 80)
    print("📊 深度审计总结")
    print("=" * 80)
    print(f"""
  1. Wiring规则重复: {dup_wiring} 条完全重复规则
  2. Registry一致性: {len(reg_issues)} 项问题
  3. Layers配置: {len(layer_issues)} 项问题
  4. 文件内容重复: {dup_content} 组完全相同文件
  5. 路径重复: {len(dup_paths)} 处路径值重复
    """)
    
    print("✅ 深度审计完成！")


if __name__ == "__main__":
    main()
