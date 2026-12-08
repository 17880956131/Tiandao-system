#!/usr/bin/env python3
"""金字塔沉积架构 — 命名规范检查脚本

检查项：
1. 3+ 词文件名（下划线分隔）
2. 文件名重复目录前缀
3. bridge 文件未用 with_ 前缀
4. 单目录文件数 > 30（扁平目录）
5. 缺少 base.py 的模块（子目录 ≥ 3 个 .py 文件）
6. core_modules/ 或 thin_modules/ 目录（禁止命名）
7. _impl / _manager / _core 后缀泛滥

用法：
  python check_flat_structure.py [--dir PATH] [--verbose] [--fix-suggestions]
"""

import os
import re
import sys
from pathlib import Path
from collections import defaultdict

# ── 配置 ──
ROOT = Path(__file__).parent.parent / "src"
MAX_WORDS_IN_FILENAME = 2      # 文件名最多 2 词
MAX_FILES_PER_DIR = 30         # 单目录最多 30 个 .py 文件
MIN_FILES_FOR_BASE = 3         # ≥3 个 .py 文件的子目录应有 base.py

# 禁止的目录名模式
BANNED_DIR_NAMES = {
    "core_modules", "thin_modules", "inner_modules", "main_modules",
    "xxx_modules",  # 泛指 *_modules
}

# 禁止的文件名后缀模式
BANNED_SUFFIXES = ["_impl", "_manager", "_core", "_service", "_handler"]
# 例外：这些后缀在特定上下文是合理的
ALLOWED_SUFFIX_CONTEXTS = {
    "_manager": ["memory", "resource", "task", "process"],  # 管理器在资源/任务场景合理
    "_service": ["api", "deploy"],                          # 服务在 API/部署场景合理
}


def count_words_in_filename(filename: str) -> int:
    """计算文件名中的词数（下划线分隔）"""
    name = filename.replace(".py", "").replace(".json", "").replace(".yaml", "")
    # 跳过 __init__, __pycache__ 等特殊文件
    if name.startswith("__") or name.startswith("."):
        return 0
    return len(name.split("_"))


def is_bridge_file(filename: str) -> bool:
    """判断是否是 bridge 文件"""
    name = filename.replace(".py", "")
    return name.endswith("_bridge") or "bridge" in name.split("_")


def has_directory_prefix_dup(filename: str, dir_parts: list) -> bool:
    """判断文件名是否重复了目录前缀"""
    name = filename.replace(".py", "")
    name_words = name.split("_")
    # 检查文件名的前几个词是否和目录名完全匹配
    for i in range(1, min(len(name_words), len(dir_parts) + 1)):
        if name_words[:i] == dir_parts[-i:]:
            return True
    return False


def check_project(root: Path, verbose: bool = False, fix_suggestions: bool = False) -> dict:
    """扫描项目，返回违规报告"""
    report = {
        "total_py_files": 0,
        "word_count_violations": [],    # 3+ 词文件名
        "prefix_dup_violations": [],    # 文件名重复目录前缀
        "bridge_violations": [],        # bridge 文件未用 with_ 前缀
        "flat_dir_violations": [],      # 扁平目录 (>30 文件)
        "missing_base_violations": [],  # 缺少 base.py 的模块
        "banned_dir_violations": [],    # 禁止的目录名
        "suffix_violations": [],        # 禁止的后缀
        "layer_stats": {},              # 各层文件/目录统计
    }

    # ── 层级定义 ──
    layers = {
        "L0": root / "adapters",
        "L1": root / "definitions",
        "L2": root / "toolkit",
        "L3": root / "foundation",
        "L4": root / "engines",
        "L5a": root / "core",
        "L5b": root / "runtime",
    }

    # ── 统计各层 ──
    for layer_name, layer_path in layers.items():
        if not layer_path.exists():
            continue
        py_count = sum(1 for f in layer_path.rglob("*.py")
                       if "__pycache__" not in str(f) and "__init__.py" not in f.name)
        dir_count = sum(1 for d in layer_path.rglob("*")
                       if d.is_dir() and "__pycache__" not in str(d))
        report["layer_stats"][layer_name] = {
            "files": py_count,
            "dirs": dir_count,
            "path": str(layer_path),
        }

    # ── 遍历所有 .py 文件 ──
    all_py_files = []
    for f in root.rglob("*.py"):
        if "__pycache__" in str(f):
            continue
        all_py_files.append(f)
        report["total_py_files"] += 1

        filename = f.name
        rel_path = f.relative_to(root)

        # 1. 词数检查
        words = count_words_in_filename(filename)
        if words > MAX_WORDS_IN_FILENAME:
            severity = "🔴" if words >= 4 else "⚠️"
            suggestion = ""
            if fix_suggestions and words >= 3:
                name_no_ext = filename.replace(".py", "")
                parts = name_no_ext.split("_")
                # 建议拆分方案：前1-2词→目录名，剩余→文件名
                if words == 3:
                    suggestion = f"  → {parts[0]}/{parts[1]}_{parts[2]}.py 或 {parts[0]}_{parts[1]}/{parts[2]}.py"
                elif words == 4:
                    suggestion = f"  → {parts[0]}_{parts[1]}/{parts[2]}/{parts[3]}.py 或 {parts[0]}/{parts[1]}_{parts[2]}_{parts[3]}.py"
                else:
                    suggestion = f"  → {parts[0]}/{parts[1]}/{('_'.join(parts[2:-1]))}/{parts[-1]}.py"

            report["word_count_violations"].append({
                "file": str(rel_path),
                "words": words,
                "severity": severity,
                "suggestion": suggestion,
            })

        # 2. 目录前缀重复检查
        dir_parts = [p.name for p in f.parent.relative_to(root).parents
                     if p != root]
        dir_parts.reverse()
        if dir_parts and has_directory_prefix_dup(filename, dir_parts):
            report["prefix_dup_violations"].append({
                "file": str(rel_path),
                "dir_path": '/'.join(dir_parts),
            })

        # 3. bridge 文件检查（按规则 J：仅当目录中 ≥ 3 个 bridge 文件时才需沉积到 integrations/）
        if is_bridge_file(filename):
            # 检查是否在 integrations/ 目录且用 with_ 前缀
            parent_name = f.parent.name
            is_in_integrations = parent_name == "integrations"
            uses_with_prefix = filename.replace(".py", "").startswith("with_")
            if not (is_in_integrations and uses_with_prefix):
                # 记录所有 bridge 文件，后续按目录分组判断是否 ≥ 3 个
                report["bridge_violations"].append({
                    "file": str(rel_path),
                    "dir": str(f.parent.relative_to(ROOT)),
                    "suggestion": "",
                })

        # 4. 禁止后缀检查
        name_no_ext = filename.replace(".py", "")
        for suffix in BANNED_SUFFIXES:
            if name_no_ext.endswith(suffix):
                # 检查是否有合理的上下文
                context_allowed = False
                for ctx in ALLOWED_SUFFIX_CONTEXTS.get(suffix, []):
                    if ctx in name_no_ext:
                        context_allowed = True
                        break
                if not context_allowed:
                    better_name = name_no_ext.replace(suffix, "")
                    report["suffix_violations"].append({
                        "file": str(rel_path),
                        "suffix": suffix,
                        "suggestion": f"  → {better_name}.py" if fix_suggestions else "",
                    })

    # ── 目录级检查 ──
    for d in root.rglob("*"):
        if not d.is_dir() or "__pycache__" in str(d):
            continue

        # 5. 扁平目录检查
        py_files_in_dir = [f for f in d.glob("*.py")
                          if f.name != "__init__.py" and "__pycache__" not in str(f)]
        if len(py_files_in_dir) > MAX_FILES_PER_DIR:
            report["flat_dir_violations"].append({
                "dir": str(d.relative_to(root)),
                "count": len(py_files_in_dir),
                "files": [f.name for f in sorted(py_files_in_dir)],
            })

        # 6. 缺少 base.py 检查
        py_count = len([f for f in d.glob("*.py")
                       if f.name != "__init__.py" and "__pycache__" not in str(f)])
        if py_count >= MIN_FILES_FOR_BASE and not (d / "base.py").exists():
            # 检查是否有 base_*.py（也算有基类，但命名不规范）
            base_files = [f for f in d.glob("base_*.py")]
            report["missing_base_violations"].append({
                "dir": str(d.relative_to(root)),
                "py_count": py_count,
                "has_base_prefix": bool(base_files),
                "base_files": [f.name for f in base_files],
            })

        # 7. 禁止目录名检查
        dirname = d.name
        if dirname in BANNED_DIR_NAMES or dirname.endswith("_modules"):
            report["banned_dir_violations"].append({
                "dir": str(d.relative_to(root)),
                "name": dirname,
                "suggestion": f"  → 按功能重命名或取消此层级" if fix_suggestions else "",
            })

    return report


def print_report(report: dict, verbose: bool = False):
    """打印违规报告"""
    print("=" * 60)
    print("金字塔沉积架构 — 命名规范检查报告")
    print("=" * 60)

    # ── 层级统计 ──
    print("\n📊 层级分布:")
    print(f"{'层级':<8} {'文件数':>8} {'目录数':>8} {'文件占比':>10}")
    total_files = sum(s["files"] for s in report["layer_stats"].values())
    for layer, stats in sorted(report["layer_stats"].items()):
        pct = stats["files"] / total_files * 100 if total_files > 0 else 0
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"{layer:<8} {stats['files']:>8} {stats['dirs']:>8} {pct:>8.1f}%  {bar}")

    # 判断是否是金字塔形
    l1_files = report["layer_stats"].get("L1", {}).get("files", 0)
    l4_files = report["layer_stats"].get("L4", {}).get("files", 0)
    if l4_files > l1_files * 5:
        print("\n🔴 中间膨胀！L4 比 L1 大 {:.0f}倍 — 不是金字塔，是直筒".format(l4_files / l1_files if l1_files else 0))
    else:
        print("\n✅ 层级分布合理（金字塔形）")

    # ── 违规汇总 ──
    # 按规则 J：仅当目录中 ≥ 3 个 bridge 文件时才报告违规
    bridge_by_dir = defaultdict(list)
    for v in report["bridge_violations"]:
        bridge_by_dir[v["dir"]].append(v)
    real_bridge_violations = []
    for dir_path, bridges in bridge_by_dir.items():
        if len(bridges) >= 3:  # ≥ 3 个才需要沉积到 integrations/
            real_bridge_violations.extend(bridges)
    report["bridge_violations"] = real_bridge_violations

    violations = [
        ("3+ 词文件名", len(report["word_count_violations"]), "🔴"),
        ("目录前缀重复", len(report["prefix_dup_violations"]), "⚠️"),
        ("bridge 文件违规", len(report["bridge_violations"]), "⚠️"),
        ("扁平目录 (>30文件)", len(report["flat_dir_violations"]), "🔴"),
        ("缺少 base.py", len(report["missing_base_violations"]), "⚠️"),
        ("禁止目录名", len(report["banned_dir_violations"]), "🔴"),
        ("禁止后缀", len(report["suffix_violations"]), "⚠️"),
    ]

    print("\n📋 违规汇总:")
    total_violations = sum(v[1] for v in violations)
    for name, count, icon in violations:
        print(f"  {icon} {name}: {count}")

    print(f"\n  总违规数: {total_violations}")
    print(f"  总 .py 文件: {report['total_py_files']}")
    if report["total_py_files"] > 0:
        violation_rate = total_violations / report["total_py_files"] * 100
        print(f"  违规率: {violation_rate:.1f}%")

    # ── 详细列表 ──
    if verbose or report["word_count_violations"]:
        print("\n📝 3+ 词文件名违规:")
        # 按词数排序（最严重的先）
        sorted_violations = sorted(report["word_count_violations"],
                                  key=lambda x: x["words"], reverse=True)
        # 按词数分组
        by_word_count = defaultdict(list)
        for v in sorted_violations:
            by_word_count[v["words"]].append(v)

        for words in sorted(by_word_count.keys(), reverse=True):
            items = by_word_count[words]
            icon = "🔴" if words >= 4 else "⚠️"
            print(f"\n  {icon} {words}词 ({len(items)}个):")
            for v in items[:10 if not verbose else 100]:
                print(f"    {v['severity']} {v['file']}")
                if v.get("suggestion"):
                    print(f"       {v['suggestion']}")
            if len(items) > 10 and not verbose:
                print(f"    ... 还有 {len(items) - 10} 个")

    if verbose or report["bridge_violations"]:
        print("\n🌉 bridge 文件违规:")
        for v in report["bridge_violations"][:20]:
            print(f"  ⚠️ {v['file']}")
            if v.get("suggestion"):
                print(f"     {v['suggestion']}")

    if verbose or report["flat_dir_violations"]:
        print("\n📁 扁平目录 (>30 文件):")
        for v in report["flat_dir_violations"]:
            print(f"  🔴 {v['dir']} ({v['count']} 文件)")

    if verbose or report["missing_base_violations"]:
        print("\n🏗️ 缺少 base.py 的模块:")
        for v in report["missing_base_violations"][:20]:
            status = "⚠️ 有 base_*.py（命名不规范）" if v["has_base_prefix"] else "🔴 完全没有基类文件"
            print(f"  {status} {v['dir']} ({v['py_count']} 个.py文件)")
            if v["base_files"]:
                print(f"     当前: {', '.join(v['base_files'])}")

    if report["banned_dir_violations"]:
        print("\n🚫 禁止目录名:")
        for v in report["banned_dir_violations"]:
            print(f"  🔴 {v['dir']} — {v['name']}")
            if v.get("suggestion"):
                print(f"     {v['suggestion']}")

    # ── 目标对比 ──
    print("\n🎯 目标对比:")
    word_violations = report["word_count_violations"]
    three_plus = sum(1 for v in word_violations if v["words"] >= 3)
    four_plus = sum(1 for v in word_violations if v["words"] >= 4)
    total = report["total_py_files"]
    current_3plus_pct = three_plus / total * 100 if total else 0
    current_4plus_pct = four_plus / total * 100 if total else 0

    print(f"  3+ 词命名: {current_3plus_pct:.1f}% (目标 ≤ 20%)")
    print(f"  4+ 词命名: {current_4plus_pct:.1f}% (目标 ≤ 2%)")
    print(f"  最大单目录文件数: {max((v['count'] for v in report['flat_dir_violations']), default=0)} (目标 ≤ 30)")
    print(f"  bridge 文件违规: {len(report['bridge_violations'])} (目标 0)")

    return total_violations


def main():
    import argparse
    parser = argparse.ArgumentParser(description="金字塔沉积架构命名规范检查")
    parser.add_argument("--dir", type=str, default=None, help="项目根目录（默认 src/）")
    parser.add_argument("--verbose", action="store_true", help="显示详细违规列表")
    parser.add_argument("--fix-suggestions", action="store_true", help="生成修复建议")
    args = parser.parse_args()

    root = Path(args.dir) if args.dir else ROOT
    if not root.exists():
        print(f"❌ 目录不存在: {root}")
        sys.exit(1)

    print(f"扫描目录: {root}")
    report = check_project(root, verbose=args.verbose, fix_suggestions=args.fix_suggestions)
    total = print_report(report, verbose=args.verbose)

    if total > 0:
        print(f"\n⚠️ 发现 {total} 个违规项，建议按金字塔沉积架构文档逐步修复。")
    else:
        print("\n✅ 所有文件符合金字塔沉积命名规范！")

    return total


if __name__ == "__main__":
    sys.exit(main())
