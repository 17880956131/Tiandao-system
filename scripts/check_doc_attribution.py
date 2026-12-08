# -*- coding: utf-8 -*-
r"""天道系统 · 文档溯源标注覆盖率检查（规则U / §11.1，只读统计工具）

用途：
    扫描 docs/ 全部 .md 文件，检查每个文件头部（前 HEAD_LINES 行）是否含有任一
    溯源标记行（> **作者** / > **生成方式** / > **生成模型** / > **复核** /
    > **生成日期** / > **工具来源** / > **溯源**），统计标注覆盖率并列出缺失文件。

设计约束（规则U 配套工具，2026-10-12）：
    - 纯标准库实现（os / re / argparse / sys），不依赖第三方包；Windows 兼容
    - **只读**：不修改任何文件；不进 pre-commit、不做门禁——仅人工/专项自查用
    - **幂等确定性**：无状态、不输出时间戳、文件清单排序后输出，
      连续两次运行 stdout 逐字节一致
    - 退出码恒为 0（缺失多不算失败；argparse 用法错误除外）

用法：
    python scripts/check_doc_attribution.py                # 报告输出到 stdout
    python scripts/check_doc_attribution.py --out tmp\missing.txt   # 缺失清单另写文件
    python scripts/check_doc_attribution.py --root D:\path\to\project
"""
from __future__ import annotations

import argparse
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIRNAME = "docs"
HEAD_LINES = 12  # 只检查文件前 12 行（规则U：溯源标记写在文档头部引用块）

# 任一溯源标记行即视为已标注（对齐 §11.1 头部引用块格式 "> **字段**：值"）
MARKER_RE = re.compile(
    r">\s*\*\*(作者|生成方式|生成模型|复核|生成日期|工具来源|溯源)\*\*"
)


import logging
_logger = logging.getLogger(__name__)
def iter_md_files(docs_dir: str) -> list[str]:
    """递归收集 docs/ 下全部 .md 文件，返回相对 docs_dir 的正斜杠路径（已排序，确定性）。"""
    rel_paths: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(docs_dir):
        for name in filenames:
            if name.lower().endswith(".md"):
                abs_path = os.path.join(dirpath, name)
                rel = os.path.relpath(abs_path, docs_dir)
                rel_paths.append(rel.replace(os.sep, "/"))
    rel_paths.sort()
    return rel_paths


def has_attribution_marker(path: str) -> bool:
    """读取文件前 HEAD_LINES 行，判断是否含任一溯源标记行。"""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i >= HEAD_LINES:
                    break
                if MARKER_RE.search(line):
                    return True
    except OSError:
        return False
    return False


def build_report(docs_dir: str, rel_paths: list[str]) -> tuple[list[str], list[str]]:
    """返回 (报告行列表, 缺失相对路径列表)；缺失路径已排序。"""
    missing: list[str] = []
    for rel in rel_paths:
        abs_path = os.path.join(docs_dir, rel.replace("/", os.sep))
        if not has_attribution_marker(abs_path):
            missing.append(rel)

    total = len(rel_paths)
    annotated = total - len(missing)
    lines = [
        "文档溯源标注覆盖率检查（规则U / §11.1，只读统计，不修改任何文件）",
        f"扫描目录: {DOCS_DIRNAME}/（检查头部前 {HEAD_LINES} 行）",
        f"Markdown 文件总数: {total}",
        f"已标注溯源: {annotated}",
        f"缺失溯源: {len(missing)}",
    ]
    if missing:
        lines.append("缺失清单:")
        lines.extend(f"  docs/{rel}" for rel in missing)
    else:
        lines.append("缺失清单: （无）")
    return lines, missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="检查 docs/ 下 .md 文件头部溯源标注覆盖率（只读、幂等、退出码恒 0）"
    )
    parser.add_argument("--out", default="", help="缺失文件清单另写入该文件（每文件一行，相对 docs/ 路径）")
    parser.add_argument("--root", default=PROJECT_ROOT, help="项目根目录（默认脚本所在项目根）")
    args = parser.parse_args()

    # 强制 UTF-8 输出，避免 Windows 控制台/重定向中文乱码
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError) as e:
        _logger.debug("main 操作失败: %s", e)

    docs_dir = os.path.join(args.root, DOCS_DIRNAME)
    if not os.path.isdir(docs_dir):
        print(f"文档溯源标注覆盖率检查（规则U / §11.1，只读统计）")
        print(f"警告: 目录不存在 {DOCS_DIRNAME}/")
        print("Markdown 文件总数: 0")
        print("已标注溯源: 0")
        print("缺失溯源: 0")
        return 0

    rel_paths = iter_md_files(docs_dir)
    report_lines, missing = build_report(docs_dir, rel_paths)
    print("\n".join(report_lines))

    if args.out:
        out_path = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(missing))
            if missing:
                f.write("\n")
        print(f"\n缺失清单已写入: {os.path.relpath(out_path, args.root)}")

    return 0  # 缺失多不算失败（规则U：统计工具，非门禁）


if __name__ == "__main__":
    sys.exit(main())
