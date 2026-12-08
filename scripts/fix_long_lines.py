# -*- coding: utf-8 -*-
"""
代码长度自动修复工具 — 安全模式

只修复简单、安全的超长行情况：
1. 长导入语句（from ... import ...）→ 使用括号换行
2. 长字符串字面量 → 使用括号连接
3. 长函数调用/定义 → 使用括号换行

不修改代码逻辑，不处理复杂情况。

用法：
    python scripts/fix_long_lines.py --preview    # 预览修改
    python scripts/fix_long_lines.py --apply      # 应用修改
    python scripts/fix_long_lines.py --apply --backup  # 应用修改并备份
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from typing import List, Tuple

# 项目根目录
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

MAX_LINE_LENGTH = 100


def fix_import_line(line: str, indent: str) -> List[str]:
    """修复长导入语句：from x import a, b, c → from x import (a, b, c)"""
    # 匹配 from ... import ...
    match = re.match(r'^(\s*)from\s+([\w.]+)\s+import\s+(.+)$', line)
    if not match:
        return [line]

    indent_str = match.group(1)
    module = match.group(2)
    imports = match.group(3).strip()

    # 移除尾部注释
    comment = ""
    if " #" in imports:
        idx = imports.index(" #")
        comment = imports[idx:]
        imports = imports[:idx].strip()

    # 拆分导入项
    items = [item.strip() for item in imports.split(",") if item.strip()]

    if len(items) <= 1:
        return [line]

    # 生成换行后的导入
    result = [f"{indent_str}from {module} import ("]
    for i, item in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        result.append(f"{indent_str}    {item}{comma}")
    result.append(f"{indent_str}){comment}")

    return result


def fix_string_line(line: str, indent: str) -> List[str]:
    """修复长字符串字面量：使用括号连接"""
    # 简单匹配：包含长字符串的行
    # 只处理简单的赋值语句：x = "very long string..."
    match = re.match(r'^(\s*)([\w\[\].]+)\s*=\s*(["\'])(.+?)\3\s*$', line)
    if not match:
        return [line]

    indent_str = match.group(1)
    var_name = match.group(2)
    quote = match.group(3)
    string_content = match.group(4)

    # 如果字符串不是特别长，不处理
    if len(string_content) < 60:
        return [line]

    # 按句子或逗号拆分
    parts = re.split(r'(?<=[，。！？；,.;!?])\s*', string_content)
    if len(parts) <= 1:
        # 按固定长度拆分
        chunk_size = 70
        parts = [string_content[i:i+chunk_size]
                 for i in range(0, len(string_content), chunk_size)]

    result = [f"{indent_str}{var_name} = ("]
    for i, part in enumerate(parts):
        if part:
            result.append(f"{indent_str}    {quote}{part}{quote}")
    result.append(f"{indent_str})")

    return result


def fix_function_call_line(line: str, indent: str) -> List[str]:
    """修复长函数调用/定义：使用括号换行"""
    # 匹配函数调用：func(arg1, arg2, arg3, ...)
    # 只处理简单的单行调用
    match = re.match(r'^(\s*)([\w.]+)\((.+)\)\s*$', line)
    if not match:
        return [line]

    indent_str = match.group(1)
    func_name = match.group(2)
    args_str = match.group(3)

    # 简单拆分参数（不处理嵌套括号）
    if "(" in args_str or "[" in args_str or "{" in args_str:
        return [line]  # 复杂情况不处理

    args = [arg.strip() for arg in args_str.split(",") if arg.strip()]
    if len(args) <= 2:
        return [line]

    result = [f"{indent_str}{func_name}("]
    for i, arg in enumerate(args):
        comma = "," if i < len(args) - 1 else ""
        result.append(f"{indent_str}    {arg}{comma}")
    result.append(f"{indent_str})")

    return result


def process_file(filepath: str, apply: bool = False,
                 backup: bool = False) -> Tuple[int, int]:
    """处理单个文件，返回(修改行数, 总超长行数)"""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return 0, 0

    new_lines = []
    modified_count = 0
    long_line_count = 0

    i = 0
    while i < len(lines):
        line = lines[i]
        line_content = line.rstrip("\n")

        # 跳过已经在多行结构中的行
        if line_content.strip().startswith(("#", "'''", '"""')):
            new_lines.append(line)
            i += 1
            continue

        # 检查是否超长
        if len(line_content) > MAX_LINE_LENGTH:
            long_line_count += 1
            indent = len(line) - len(line.lstrip())

            # 尝试修复
            fixed = None

            # 1. 只修复导入语句（最安全）
            if "import" in line_content and ("from " in line_content or
                                               "import " in line_content):
                # 跳过__init__.py中的复杂导入
                if not filepath.endswith("__init__.py"):
                    fixed = fix_import_line(line_content, " " * indent)

            # 注意：字符串和函数调用修复暂时禁用，因为容易引入语法错误
            # 未来可以添加更智能的修复逻辑

            if fixed and len(fixed) > 1:
                # 验证修复后的行都不超长
                all_short = all(len(l) <= MAX_LINE_LENGTH for l in fixed)
                if all_short:
                    for fl in fixed:
                        new_lines.append(fl + "\n")
                    modified_count += 1
                    i += 1
                    continue

        new_lines.append(line)
        i += 1

    if apply and modified_count > 0:
        if backup:
            backup_path = filepath + ".bak"
            shutil.copy2(filepath, backup_path)

        with open(filepath, "w", encoding="utf-8") as f:
            f.writelines(new_lines)

    return modified_count, long_line_count


def main():
    parser = argparse.ArgumentParser(description="代码长度自动修复工具")
    parser.add_argument("--preview", action="store_true",
                        help="预览修改（不实际修改文件）")
    parser.add_argument("--apply", action="store_true",
                        help="应用修改")
    parser.add_argument("--backup", action="store_true",
                        help="应用修改时备份原文件")
    parser.add_argument("--dir", default=SRC_DIR,
                        help="要处理的目录（默认src目录）")
    args = parser.parse_args()

    if not args.preview and not args.apply:
        args.preview = True  # 默认预览模式

    print("=" * 70)
    print("  代码长度自动修复工具")
    print("=" * 70)
    print(f"  模式: {'应用修改' if args.apply else '预览'}")
    print(f"  目录: {args.dir}")
    print(f"  最大行长度: {MAX_LINE_LENGTH}")
    print()

    total_files = 0
    total_modified = 0
    total_long_lines = 0
    modified_files = []

    for root, dirs, files in os.walk(args.dir):
        # 跳过__pycache__和备份目录
        dirs[:] = [d for d in dirs if d != "__pycache__" and "_backup" not in d]
        for f in files:
            if f.endswith(".py") and not f.endswith(".bak"):
                filepath = os.path.join(root, f)
                total_files += 1

                modified, long_lines = process_file(
                    filepath, apply=args.apply, backup=args.backup
                )
                total_long_lines += long_lines

                if modified > 0:
                    total_modified += modified
                    modified_files.append((filepath, modified, long_lines))

    print(f"  处理文件数: {total_files}")
    print(f"  超长行总数: {total_long_lines}")
    print(f"  可修复行数: {total_modified}")
    print(f"  涉及文件数: {len(modified_files)}")
    print()

    if modified_files:
        print("  可修复的文件（前20个）:")
        for filepath, modified, long_lines in modified_files[:20]:
            rel_path = os.path.relpath(filepath, PROJECT_ROOT)
            print(f"    {rel_path}: {modified}/{long_lines} 行可修复")
        if len(modified_files) > 20:
            print(f"    ... 还有 {len(modified_files) - 20} 个文件")
        print()

    if args.preview:
        print("  提示: 使用 --apply 应用修改")
        print("  提示: 使用 --apply --backup 应用修改并备份")
    else:
        print("  ✅ 修改已应用")

    print("=" * 70)


if __name__ == "__main__":
    main()
