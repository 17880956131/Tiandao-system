#!/usr/bin/env python3
"""
文件名重复目录前缀检测脚本

检测 src/ 下文件名重复父目录名作为前缀的违规情况。
例如：cognitive/cognitive_matrix.py 中文件名重复了目录名 cognitive。

用法：
    python scripts/check_filename_prefix.py
    python scripts/check_filename_prefix.py --json
    python scripts/check_filename_prefix.py --fix-suggestion
"""

import os
import re
import argparse
import json
from collections import defaultdict
from pathlib import Path


# ============================================================
# 常量
# ============================================================

# 项目根目录（脚本所在目录的上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 扫描目标目录
SCAN_DIR = PROJECT_ROOT / "src"

# 豁免文件名集合（不检测前缀违规）
EXEMPT_FILES = {
    "base.py",
    "__init__.py",
    "types.py",
    "registry.py",
    "setup.py",
    "conftest.py",
}

# 豁免文件名前缀（以这些开头的也豁免）
EXEMPT_PREFIXES = ("__",)


# ============================================================
# 核心检测逻辑
# ============================================================

def is_exempt(stem: str) -> bool:
    """判断文件名是否豁免检测"""
    filename = stem + ".py"
    if filename in EXEMPT_FILES:
        return True
    for prefix in EXEMPT_PREFIXES:
        if stem.startswith(prefix):
            return True
    return False


def check_prefix_violation(stem: str, dir_name: str) -> bool:
    """
    检测文件名是否重复了目录名作为前缀。

    违规条件：文件名以目录名开头且紧接下划线。
    例如：cognitive_matrix 重复了 cognitive 目录前缀。
    """
    if is_exempt(stem):
        return False
    # 文件名以目录名 + "_" 开头即为违规
    return stem.startswith(dir_name + "_")


def suggest_new_name(stem: str, dir_name: str) -> str:
    """去掉冗余的目录前缀，生成建议新文件名"""
    if stem.startswith(dir_name + "_"):
        return stem[len(dir_name) + 1:]
    return stem


def count_name_words(stem: str) -> int:
    """
    计算文件名中下划线连接的词数。
    例如：cognitive_matrix_feature → 3 个词
    """
    if not stem:
        return 0
    return len(stem.split("_"))


def scan_directory(scan_dir: Path) -> dict:
    """
    扫描目录，收集所有 Python 文件信息。

    返回结构：
    {
        "all_files": [(relative_path, stem, dir_name), ...],
        "violations": [violation_dict, ...],
        "total_count": int,
        "violation_count": int,
        "multi_word_files": [...],   # 2+词组合
        "long_word_files": [...],    # 3+词组合
    }
    """
    all_files = []
    violations = []
    multi_word_files = []  # 2+词组合
    long_word_files = []   # 3+词组合

    if not scan_dir.exists():
        return {
            "all_files": [],
            "violations": [],
            "total_count": 0,
            "violation_count": 0,
            "multi_word_files": [],
            "long_word_files": [],
        }

    # 收集所有 Python 文件
    for root, _dirs, files in os.walk(scan_dir):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            filepath = Path(root) / fname
            rel_path = filepath.relative_to(PROJECT_ROOT)
            stem = fname[:-3]  # 去掉 .py
            dir_name = filepath.parent.name
            all_files.append((str(rel_path), stem, dir_name))

            # 统计多词组合命名
            word_count = count_name_words(stem)
            if word_count >= 2:
                multi_word_files.append({
                    "path": str(rel_path),
                    "stem": stem,
                    "word_count": word_count,
                })
            if word_count >= 3:
                long_word_files.append({
                    "path": str(rel_path),
                    "stem": stem,
                    "word_count": word_count,
                })

            # 检测前缀违规
            if check_prefix_violation(stem, dir_name):
                new_stem = suggest_new_name(stem, dir_name)
                violations.append({
                    "path": str(rel_path),
                    "dir_name": dir_name,
                    "redundant_prefix": dir_name,
                    "original_stem": stem,
                    "suggested_stem": new_stem,
                    "suggested_filename": new_stem + ".py",
                })

    return {
        "all_files": all_files,
        "violations": violations,
        "total_count": len(all_files),
        "violation_count": len(violations),
        "multi_word_files": multi_word_files,
        "long_word_files": long_word_files,
    }


def check_name_conflicts(violations: list) -> dict:
    """
    检测建议新文件名是否在目录内存在冲突。

    返回：{路径: "需手动确认"} 的映射
    """
    # 按目录分组
    dir_files = defaultdict(list)
    for v in violations:
        dir_path = str(Path(v["path"]).parent)
        dir_files[dir_path].append(v)

    # 同时收集每个目录下所有已有文件名
    existing_names = defaultdict(set)
    for v in violations:
        dir_path = str(Path(v["path"]).parent)
        actual_dir = PROJECT_ROOT / dir_path
        if actual_dir.exists():
            for f in actual_dir.iterdir():
                if f.is_file() and f.suffix == ".py":
                    existing_names[dir_path].add(f.name)

    conflicts = {}
    for dir_path, viol_list in dir_files.items():
        # 收集本目录所有建议名
        suggested_names = [v["suggested_filename"] for v in viol_list]
        # 建议名之间互相冲突
        name_count = defaultdict(int)
        for name in suggested_names:
            name_count[name] += 1
        for name, cnt in name_count.items():
            if cnt > 1:
                for v in viol_list:
                    if v["suggested_filename"] == name:
                        conflicts[v["path"]] = "建议名与同目录其他违规文件冲突，需手动确认"

        # 建议名与已有文件冲突
        for v in viol_list:
            suggested = v["suggested_filename"]
            if suggested in existing_names.get(dir_path, set()):
                # 排除自身（原文件改名后不会冲突）
                original = Path(v["path"]).name
                # 如果已有文件恰好是自身，不算冲突
                if suggested != original:
                    conflicts[v["path"]] = f"建议名 {suggested} 与目录内已有文件冲突，需手动确认"

    return conflicts


# ============================================================
# 输出格式化
# ============================================================

def format_text_report(scan_result: dict, show_fix: bool) -> str:
    """格式化文本报告"""
    lines = []
    violations = scan_result["violations"]
    total = scan_result["total_count"]
    vcount = scan_result["violation_count"]
    multi_word = scan_result["multi_word_files"]
    long_word = scan_result["long_word_files"]

    # 冲突检测
    conflicts = check_name_conflicts(violations)

    # 标题
    lines.append("=" * 60)
    lines.append("文件名重复目录前缀检测报告")
    lines.append("=" * 60)

    # 统计摘要
    rate = (vcount / total * 100) if total > 0 else 0
    lines.append("")
    lines.append(f"扫描目录：src/")
    lines.append(f"总文件数：{total}")
    lines.append(f"违规文件数：{vcount}")
    lines.append(f"违规率：{rate:.1f}%")

    # 多词组合命名统计
    multi_count = len(multi_word)
    long_count = len(long_word)
    multi_rate = (multi_count / total * 100) if total > 0 else 0
    long_rate = (long_count / total * 100) if total > 0 else 0
    lines.append("")
    lines.append(f"2+词组合命名：{multi_count} 个（占比 {multi_rate:.1f}%）")
    lines.append(f"3+词组合命名：{long_count} 个（占比 {long_rate:.1f}%）")

    # 违规列表
    if violations:
        lines.append("")
        lines.append("-" * 60)
        lines.append("违规文件列表：")
        lines.append("-" * 60)
        for v in violations:
            conflict_note = ""
            if v["path"] in conflicts:
                conflict_note = f" ⚠ {conflicts[v['path']]}"
            lines.append(f"  文件：{v['path']}")
            lines.append(f"    目录名：{v['dir_name']}")
            lines.append(f"    冗余前缀：{v['redundant_prefix']}")
            lines.append(f"    建议新名：{v['suggested_filename']}{conflict_note}")
            lines.append("")
    else:
        lines.append("")
        lines.append("✅ 未发现文件名重复目录前缀的违规。")

    # 多词组合命名详情（仅显示3+词的）
    if long_word:
        lines.append("-" * 60)
        lines.append("3+词组合命名文件（建议缩短）：")
        lines.append("-" * 60)
        # 按词数降序排列
        sorted_long = sorted(long_word, key=lambda x: x["word_count"], reverse=True)
        for item in sorted_long:
            lines.append(f"  {item['path']}  ({item['word_count']}词)")

    # 详细修复建议
    if show_fix and violations:
        lines.append("")
        lines.append("=" * 60)
        lines.append("详细修复建议（目录重组方案）：")
        lines.append("=" * 60)

        # 按目录分组
        dir_violations = defaultdict(list)
        for v in violations:
            dir_path = str(Path(v["path"]).parent)
            dir_violations[dir_path].append(v)

        for dir_path, viols in sorted(dir_violations.items()):
            lines.append("")
            lines.append(f"📁 {dir_path}/")
            lines.append(f"   违规文件数：{len(viols)}")
            lines.append(f"   建议操作：")

            # 检查是否需要创建子目录（沉积式结构）
            has_many = len(viols) >= 3
            if has_many:
                lines.append(f"   → 违规文件≥3，建议采用金字塔沉积结构：")
                lines.append(f"     {dir_path}/")
                lines.append(f"     ├── base.py        ← 基类在上")
                lines.append(f"     └── variants/")
                for v in viols:
                    lines.append(f"         └── {v['suggested_filename']}")
            else:
                lines.append(f"   → 直接重命名：")
                for v in viols:
                    conflict_note = ""
                    if v["path"] in conflicts:
                        conflict_note = " [需手动确认]"
                    old_name = Path(v["path"]).name
                    lines.append(
                        f"     {old_name} → {v['suggested_filename']}{conflict_note}"
                    )

    return "\n".join(lines)


def format_json_report(scan_result: dict) -> str:
    """格式化 JSON 报告"""
    violations = scan_result["violations"]
    total = scan_result["total_count"]
    vcount = scan_result["violation_count"]
    multi_word = scan_result["multi_word_files"]
    long_word = scan_result["long_word_files"]

    conflicts = check_name_conflicts(violations)

    # 标注冲突
    for v in violations:
        if v["path"] in conflicts:
            v["conflict"] = conflicts[v["path"]]

    rate = (vcount / total * 100) if total > 0 else 0
    multi_rate = (len(multi_word) / total * 100) if total > 0 else 0
    long_rate = (len(long_word) / total * 100) if total > 0 else 0

    report = {
        "scan_directory": "src/",
        "summary": {
            "total_files": total,
            "violation_count": vcount,
            "violation_rate_percent": round(rate, 1),
            "multi_word_count": len(multi_word),
            "multi_word_rate_percent": round(multi_rate, 1),
            "long_word_count": len(long_word),
            "long_word_rate_percent": round(long_rate, 1),
        },
        "violations": violations,
        "multi_word_files": multi_word,
        "long_word_files": long_word,
    }

    return json.dumps(report, ensure_ascii=False, indent=2)


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="检测文件名重复目录前缀的违规情况"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="以 JSON 格式输出结果",
    )
    parser.add_argument(
        "--fix-suggestion",
        action="store_true",
        dest="fix_suggestion",
        help="输出详细修复建议（包含目录重组方案）",
    )
    args = parser.parse_args()

    # 扫描
    scan_result = scan_directory(SCAN_DIR)

    # 输出
    if args.json_output:
        print(format_json_report(scan_result))
    else:
        print(format_text_report(scan_result, show_fix=args.fix_suggestion))


if __name__ == "__main__":
    main()
