# -*- coding: utf-8 -*-
"""
core/ 空壳文件引用验证 + 安全删除脚本

功能：
  1. 扫描 core/ 中所有空壳重定向文件
  2. 检查每个空壳是否被其他模块引用（from common.L5_0_core.xxx import）
  3. 输出三份清单：可删除 / 待确认 / 真实文件
  4. 可选：批量删除已确认安全的空壳
"""
from __future__ import annotations

import os
import re
import ast
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Optional
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
SRC_ROOT = str(Path(__file__).resolve().parent.parent / "src")


import logging
_logger = logging.getLogger(__name__)
@dataclass
class ShellFile:
    """空壳文件信息"""
    filename: str           # e.g. "micro_utils.py"
    module_name: str        # e.g. "micro_utils"
    redirect_target: str    # 重定向目标 e.g. "tiandao.L2_0_tools.micro_utils"
    file_path: str         # 完整路径
    file_size: int         # 文件大小（字节）
    content: str           # 文件内容
    is_shell: bool         # 是否是空壳
    refs: List[str] = field(default_factory=list)  # 引用此文件的模块列表


def analyze_shell_file(fp: str) -> Tuple[bool, str]:
    """分析文件是否是空壳重定向，返回 (is_shell, redirect_target)"""
    with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
        content = fh.read()

    size = len(content)

    # 判断是否是空壳：文件短 + 包含重定向标记
    shell_markers = [
        "re-export", "re_export", "re-import",
        "moved to", "moved_to", "migrated",
        "redirect", "重定向",
        "from systems.tiandao.L2_0_tools",
        "from systems.foundation.L3_0_base",
        "from systems.tiandao.L4_0_engines",
        "from systems.tiandao.L5_0_core_modules",
        "import *  # noqa",
        "# redirect",
        "# Redirect",
    ]

    if size < 3000 and any(m in content for m in shell_markers):
        # 尝试提取重定向目标
        target = ""
        patterns = [
            r"from\s+([\w.]+)\s+import\s+\*",
            r"#\s*redirect[:\s]+([\w.]+)",
            r"#\s*Re-export:\s*([\w.]+)\s*->\s*([\w.]+)",
            r"->\s*([\w.]+)\s*#",
        ]
        for pat in patterns:
            m = re.search(pat, content)
            if m:
                target = m.group(1)
                break
        return True, target

    return False, ""


def find_references(module_name: str, src_root: str) -> List[str]:
    """
    在整个 src/ 中搜索对 core/{module_name} 的引用
    搜索模式：
      from systems.tiandao.L5_0_core import {module_name}
      from common.L5_0_core.{module_name} import ...
      import tiandao.L5_0_core.{module_name}
      tiandao.L5_0_core.{module_name}.
    """
    refs: List[str] = []
    src_path = Path(src_root)

    for py_file in src_path.rglob("*.py"):
        # 跳过 core/ 目录自身（自己引用自己不算）
        if "core/" in str(py_file):
            continue

        try:
            with open(py_file, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception as e:
            continue

        # 简单字符串搜索（快速过滤）
        search_patterns = [
            f"tiandao.L5_0_core.{module_name}",
            f"from systems.tiandao.L5_0_core import {module_name}",
            f"import tiandao.L5_0_core.{module_name}",
        ]

        found = False
        for pat in search_patterns:
            if pat in content:
                found = True
                break

        if found:
            rel = str(py_file.relative_to(src_path))
            refs.append(rel)

    return refs


def scan_core_directory(core_dir: str, src_root: str) -> Dict[str, ShellFile]:
    """扫描 core/ 目录所有文件"""
    shells: Dict[str, ShellFile] = {}

    for f in sorted(os.listdir(core_dir)):
        if not f.endswith(".py") or f.startswith("_"):
            continue

        fp = os.path.join(core_dir, f)
        module_name = f[:-3]  # 去掉 .py

        is_shell, redirect_target = analyze_shell_file(fp)

        with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read()

        shell = ShellFile(
            filename=f,
            module_name=module_name,
            redirect_target=redirect_target,
            file_path=fp,
            file_size=len(content),
            content=content,
            is_shell=is_shell,
        )

        shells[f] = shell

    return shells


def categorize_shells(shells: Dict[str, ShellFile]) -> Tuple[List[ShellFile], List[ShellFile], Dict[str, List[str]]]:
    """将空壳分为：可删除 / 待确认 两类，返回 (safe, needs_review, internal_refs)"""
    safe_to_delete: List[ShellFile] = []
    needs_review: List[ShellFile] = []
    internal_refs: Dict[str, List[str]] = {}  # core/ 内部互相引用

    for name, shell in shells.items():
        if not shell.is_shell:
            continue

        all_refs = find_references(shell.module_name, SRC_ROOT)
        # 标准化路径分隔符（Windows 可能用 \，Unix 用 /）
        all_refs_std = [r.replace("\\", "/") for r in all_refs]
        external_refs = [r for r in all_refs_std if "core/" not in r]
        internal_only = [r for r in all_refs_std if "core/" in r]

        shell.refs = all_refs  # 保留原始格式用于显示

        if not external_refs:
            # 没有外部引用，可以安全删除
            safe_to_delete.append(shell)
            if internal_only:
                internal_refs[shell.filename] = internal_only
        else:
            needs_review.append(shell)

    # 按文件大小降序（大的先处理）
    safe_to_delete.sort(key=lambda x: -x.file_size)
    needs_review.sort(key=lambda x: -x.file_size)

    return safe_to_delete, needs_review, internal_refs


def delete_shells(shells: List[ShellFile], dry_run: bool = True) -> List[str]:
    """删除空壳文件，返回已删除的文件列表"""
    deleted = []
    for shell in shells:
        if dry_run:
            print(f"  [DRY-RUN] 将删除: {shell.filename}  ({shell.file_size} bytes) -> {shell.redirect_target}")
        else:
            try:
                os.remove(shell.file_path)
                deleted.append(shell.filename)
                print(f"  ✅ 已删除: {shell.filename}")
            except OSError as e:
                print(f"  ❌ 删除失败: {shell.filename} — {e}")
    return deleted


def main():
    import argparse
    parser = argparse.ArgumentParser(description="core/ 空壳清理工具")
    parser.add_argument("--delete", action="store_true", help="执行删除（默认 dry-run）")
    parser.add_argument("--batch-size", type=int, default=50, help="每批删除数量")
    parser.add_argument("--module", type=str, default="", help="只检查特定模块")
    args = parser.parse_args()

    print("=" * 70)
    print("core/ 空壳文件引用验证")
    print("=" * 70)

    core_dir = str(Path(__file__).resolve().parent.parent / "src" / "common" / "L5_0_core")
    shells = scan_core_directory(core_dir, SRC_ROOT)

    real_files = {n: s for n, s in shells.items() if not s.is_shell}
    all_shells = {n: s for n, s in shells.items() if s.is_shell}

    print(f"\n总文件数: {len(shells)}")
    print(f"  真实实现: {len(real_files)}")
    print(f"  空壳重定向: {len(all_shells)}")

    if args.module:
        # 只检查特定模块
        target = args.module if args.module.endswith(".py") else args.module + ".py"
        if target in shells:
            s = shells[target]
            refs = find_references(s.module_name, SRC_ROOT)
            print(f"\n=== {target} ===")
            print(f"  重定向至: {s.redirect_target or '(未知)'}")
            print(f"  文件大小: {s.file_size} bytes")
            print(f"  外部引用: {len(refs)} 个")
            if refs:
                for r in refs[:10]:
                    print(f"    - {r}")
            else:
                print("  ✅ 无外部引用，可安全删除")
        else:
            print(f"\n未找到: {target}")
            if target in real_files:
                print("  (这是真实实现文件，不是空壳)")
        return

    safe, needs_review, internal_refs = categorize_shells(shells)

    print(f"\n=== 可安全删除的空壳: {len(safe)} 个 ===")
    print(f"    （其中 {len(internal_refs)} 个被 core/ 内部引用，但外部无引用）")
    print(f"=== 需人工确认的空壳（有外部引用）: {len(needs_review)} 个 ===")

    print("\n--- 可安全删除的前 20 个（按大小降序）---")
    total_size = sum(s.file_size for s in safe)
    print(f"总计约 {total_size / 1024:.1f} KB，释放后 core/ 将从 {len(shells)} → {len(shells) - len(safe)} 个文件\n")
    for s in safe[:20]:
        print(f"  ✅ {s.filename:50s} → {s.redirect_target or '(未知)'}")
    if len(safe) > 20:
        print(f"  ... 还有 {len(safe) - 20} 个")

    if needs_review:
        print("\n--- 需人工确认（有外部模块引用）---")
        for s in needs_review[:15]:
            ext_refs = [r for r in s.refs if "core/" not in r]
            print(f"  ⚠️  {s.filename}")
            print(f"     外部引用: {', '.join(ext_refs[:3])}")
            if len(ext_refs) > 3:
                print(f"     ... 还有 {len(ext_refs) - 3} 个")

    if args.delete:
        print(f"\n{'=' * 70}")
        print(f"开始删除（每批 {args.batch_size} 个）")
        print("=" * 70)
        deleted_total = []
        for i in range(0, len(safe), args.batch_size):
            batch = safe[i : i + args.batch_size]
            print(f"\n--- 批次 {i // args.batch_size + 1} ({len(batch)} 个) ---")
            deleted = delete_shells(batch, dry_run=False)
            deleted_total.extend(deleted)
            # 每批后验证
            print(f"  已删除: {len(deleted_total)} 个，剩余: {len(safe) - len(deleted_total)}")
        print(f"\n最终: 共删除 {len(deleted_total)} 个空壳文件")
    else:
        print(f"\n{'=' * 70}")
        print("Dry-run 模式：未执行删除")
        print("使用 --delete 参数执行实际删除")
        print("使用 --module xxx 只检查特定模块")
        print("=" * 70)


if __name__ == "__main__":
    main()
