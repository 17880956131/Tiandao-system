# -*- coding: utf-8 -*-
"""孤立组件审计 v5 — 归因分析 + 去伪复核（scripts 目录纳入）

在 v4（确凿孤立 144）基础上修复扫描范围盲区：
  v4 的 SCAN_DIRS 只有 src/systems/tiandao，不含 scripts/——
  只被 scripts/_tmp_*.py 验证脚本引用的组件（如 AutonomousLoop/
  ImaginationGateway/LanguageHallucinationEvaluator）被误判"全库零引用"
  而落入确凿孤立。

v5 修正：
  1. 扫描纳入 scripts/ 目录，引用按"生产文件 / 脚本文件 / 定义文件"区分
  2. 确凿孤立 = 生产零引用 + 脚本零引用 + 无配置 + 无字符串引用
  3. 新增分类"仅脚本验证（待接线）"：生产零引用但脚本在用（已交付未接线）
  4. 保留"内部实现模块"（仅定义文件内自引用）与"动态加载疑似"（字符串引用）
  5. 归因：按功能域统计孤立分布

输出：确凿孤立 / 仅脚本验证 / 内部实现模块 / 动态加载疑似 + 各域统计
"""
import ast
import os
import sys
import json
import time
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# [2026-08-21 更新] 扫描范围对齐当前 src 结构（common/systems/tiandao/whole_brain 全在 src 下）
SCAN_DIRS = [os.path.join(ROOT, "src")]
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
CONFIG_DIR = os.path.join(ROOT, "configs")
SKIP_DIRS = {"__pycache__", ".git", "node_modules"}

BASE_PREFIX = ("Base", "Abstract", "Protocol", "ABC")
SKIP_KEYWORDS = ("Types", "Type", "Protocol", "Config", "Registry", "RegistryKey",
                 "Enum", "Mixin", "Context", "Result", "Info", "Meta", "Stat",
                 "Struct", "Schema", "Legacy", "Deprecated", "Hist", "Old",
                 "Compat", "Alias", "Payload", "Params", "Param", "Args", "Event")
SKIP_SUFFIX = ("Types", "Config", "Context", "Result", "Info", "Meta", "Stats",
               "Enum", "Protocol", "Schema", "Legacy", "Params", "Payload")

# [2026-08-21] 孤岛归档登记排除集（configs/systems/isolated_archive.yaml）
_ARCHIVE_PATH = os.path.join(CONFIG_DIR, "systems", "isolated_archive.yaml")


def _load_archive_set():
    """读取孤岛归档登记：{(class, rel_file)}，归档项不计入'待整改孤立'"""
    try:
        import yaml
    except Exception:
        return set()
    if not os.path.isfile(_ARCHIVE_PATH):
        return set()
    try:
        with open(_ARCHIVE_PATH, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        s = set()
        for g in data.get("groups") or []:
            for it in g.get("items") or []:
                s.add((it.get("class"), str(it.get("file", "")).replace("\\", "/")))
        return s
    except Exception:
        return set()


ARCHIVED_SET = _load_archive_set()


def iter_py_files():
    for base in SCAN_DIRS + [SCRIPTS_DIR]:
        if not os.path.isdir(base):
            continue
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for f in fn:
                if f.endswith(".py"):
                    yield os.path.join(dp, f)


def is_reasonable_isolated(name, has_subclass, class_body_lines):
    if name.startswith(BASE_PREFIX):
        return True
    if any(k in name for k in SKIP_KEYWORDS):
        return True
    if name.endswith(SKIP_SUFFIX):
        return True
    if has_subclass:
        return True
    has_method = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     for n in class_body_lines)
    has_assign = any(isinstance(n, ast.Assign) for n in class_body_lines)
    if not has_method and not has_assign:
        return True
    return False


def func_domain(path):
    """功能域归因：从路径提取（如 L4_0_engines/cognitive → cognitive）"""
    rel = path.replace(ROOT + os.sep, "").replace("/", os.sep)
    parts = rel.split(os.sep)
    for i, p in enumerate(parts):
        if p.startswith("L") and i + 1 < len(parts):
            return f"{p}/{parts[i + 1]}"
    return "/".join(parts[:3])


def main():
    t0 = time.time()
    class_defs = {}
    ref_counter = Counter()      # (name, path) -> count，区分定义文件内外
    subclass_map = defaultdict(set)
    class_bodies = {}
    n_files = 0
    all_file_texts = {}   # path -> raw text（供字符串引用检索）

    for path in iter_py_files():
        n_files += 1
        is_script = path.startswith(SCRIPTS_DIR + os.sep)
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                src = fh.read()
            all_file_texts[path] = src
            tree = ast.parse(src)
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                class_defs.setdefault(node.name, set()).add(path)
                class_bodies[node.name] = list(node.body)
                for b in node.bases:
                    bname = b.id if isinstance(b, ast.Name) else \
                        (b.attr if isinstance(b, ast.Attribute) else None)
                    if bname:
                        subclass_map[bname].add(node.name)
            elif isinstance(node, ast.Name):
                ref_counter[(node.id, path, "script" if is_script else "prod")] += 1
            elif isinstance(node, ast.Attribute):
                ref_counter[(node.attr, path, "script" if is_script else "prod")] += 1
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    ref_counter[(a.asname or a.name, path,
                                 "script" if is_script else "prod")] += 1
            elif isinstance(node, ast.Import):
                for a in node.names:
                    ref_counter[(a.asname or a.name.split(".")[0], path,
                                 "script" if is_script else "prod")] += 1

    # 配置注册名：class_name + class_path 双抓（[2026-08-27] 递归扫描 configs/ 全部子目录，
    # 覆盖 module_registry/wiring 等，避免 auto_registered 组件因扫描盲区被误判为孤立）
    config_names = set()
    if os.path.isdir(CONFIG_DIR):
        for dp, _dn, fn in os.walk(CONFIG_DIR):
            for f in fn:
                if not f.endswith((".yaml", ".yml")):
                    continue
                try:
                    with open(os.path.join(dp, f), "r", encoding="utf-8",
                              errors="ignore") as fh:
                        txt = fh.read()
                    for m in re.finditer(r"class_(?:name|path)\s*:\s*([\w.]+)", txt):
                        config_names.add(m.group(1).split(".")[-1])
                except Exception:
                    continue

    # 候选判定（v5 口径：生产 / 脚本 / 定义文件 三类引用区分）
    confirmed = []       # 确凿孤立：生产 0 + 脚本 0 + 无配置 + 无字符串
    archived = []        # [2026-08-21] 已登记归档（configs/systems/isolated_archive.yaml）不计入待整改
    script_only = []     # 仅脚本验证（待接线）：生产 0 但脚本在用
    internal_only = []   # 内部实现模块：仅定义文件内自引用
    dynamic_load = []    # 动态加载疑似：生产 0 但有字符串引用
    for cls, files in class_defs.items():
        is_src = any(f.startswith(os.path.join(ROOT, "src")) for f in files)
        if not is_src:
            continue
        has_sub = bool(subclass_map.get(cls))
        if is_reasonable_isolated(cls, has_sub, class_bodies.get(cls, [])):
            continue
        if cls in config_names:
            continue
        # 三类引用计数
        def_refs = sum(c for (n, p, _k), c in ref_counter.items()
                       if n == cls and p in files)
        prod_refs = sum(c for (n, _p, k), c in ref_counter.items()
                        if n == cls and k == "prod") - def_refs
        script_refs = sum(c for (n, _p, k), c in ref_counter.items()
                          if n == cls and k == "script")
        if prod_refs > 0:
            continue  # 生产在用
        # 字符串引用检查（跳过定义文件自身）
        sref = 0
        for path, txt in all_file_texts.items():
            if path in class_defs[cls]:
                continue
            sref += len(re.findall(r"[\"']%s[\"']" % re.escape(cls), txt))
        def_path = sorted(files)[0]
        if def_refs > 0:
            internal_only.append((cls, def_path))
        elif script_refs > 0:
            script_only.append((cls, def_path))
        elif sref > 0:
            dynamic_load.append((cls, def_path))
        else:
            rel = def_path.replace(ROOT + os.sep, "").replace("\\", "/")
            # [2026-08-27] 归档匹配：优先 (class, rel)；archive 里旧路径漂移时按 class 名兜底，
            # 避免已登记归档组件因路径不匹配被误判为确凿孤立
            archived_by_class = any(c == cls for (c, _) in ARCHIVED_SET)
            if (cls, rel) in ARCHIVED_SET or archived_by_class:
                archived.append((cls, def_path))
            else:
                confirmed.append((cls, def_path))

    # 功能域归因统计（确凿孤立）
    domain_stat = Counter(func_domain(p) for _, p in confirmed)
    scr_domain_stat = Counter(func_domain(p) for _, p in script_only)
    int_domain_stat = Counter(func_domain(p) for _, p in internal_only)
    print(f"\n## 📦 已登记归档（isolated_archive.yaml，不计入待整改）: {len(archived)}")
    print(f"\n## 🔴 确凿孤立（生产 0 引用 + 脚本 0 引用 + 无配置 + 无字符串）: {len(confirmed)}")
    print(f"\n### 按功能域分布（top 25）:")
    for dom, n in domain_stat.most_common(25):
        print(f"  {dom}: {n}")

    print(f"\n## 🟠 仅脚本验证（待接线，生产 0 引用但脚本在用）: {len(script_only)}")
    print(f"\n### 按功能域分布（top 15）:")
    for dom, n in scr_domain_stat.most_common(15):
        print(f"  {dom}: {n}")

    print(f"\n## 🟢 内部实现模块（仅定义文件内自引用，内部在用）: {len(internal_only)}")
    print(f"\n### 按功能域分布（top 15）:")
    for dom, n in int_domain_stat.most_common(15):
        print(f"  {dom}: {n}")

    print(f"\n## 🟡 动态加载疑似（有字符串引用）: {len(dynamic_load)}")
    print("\n### 确凿孤立清单（按域）:")
    by_dom = defaultdict(list)
    for cls, p in confirmed:
        by_dom[func_domain(p)].append((cls, p.replace(ROOT + os.sep, "")))
    for dom in sorted(by_dom, key=lambda d: -len(by_dom[d]))[:12]:
        print(f"\n  [{dom}] {len(by_dom[dom])} 个:")
        for cls, f in sorted(by_dom[dom])[:12]:
            print(f"    {cls} | {f}")
        if len(by_dom[dom]) > 12:
            print(f"    ... 另 {len(by_dom[dom]) - 12} 个")

    report = {
        "module": "孤立组件审计 v5（归因+去伪+scripts 目录纳入）",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scanned_files": n_files,
        "top_level_classes": len(class_defs),
        "confirmed_isolated": len(confirmed),
        "archived_isolated": len(archived),
        "script_only_excluded": len(script_only),
        "internal_module_excluded": len(internal_only),
        "dynamic_load_excluded": len(dynamic_load),
        "domain_stats": dict(domain_stat.most_common()),
        "script_only_domain_stats": dict(scr_domain_stat.most_common()),
        "internal_module_domain_stats": dict(int_domain_stat.most_common()),
        "confirmed_isolated_list": [{"class": c, "file": p.replace(ROOT + os.sep, ""),
                                     "domain": func_domain(p)} for c, p in confirmed],
        "script_only_list": [{"class": c, "file": p.replace(ROOT + os.sep, ""),
                              "domain": func_domain(p)} for c, p in script_only],
        "internal_module_list": [{"class": c, "file": p.replace(ROOT + os.sep, ""),
                                  "domain": func_domain(p)} for c, p in internal_only],
        "dynamic_load_list": [{"class": c, "file": p.replace(ROOT + os.sep, "")}
                              for c, p in dynamic_load],
    }
    out = os.path.join(ROOT, "data", "training_cache", "isolated_components_report.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\n📄 报告落盘: {out}")
    print(f"\nSummary: 确凿孤立={len(confirmed)} "
          f"(仅脚本验证剔除 {len(script_only)}，内部实现模块剔除 {len(internal_only)}，"
          f"动态加载疑似剔除 {len(dynamic_load)}) 耗时={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
