#!/usr/bin/env python
"""天道架构强制检查：函数签名级重复实现检测

用法:
  python scripts/check_duplicate_signatures.py              # 全量报告
  python scripts/check_duplicate_signatures.py --min-files 3 # 至少3个文件重复
  python scripts/check_duplicate_signatures.py --strict     # CI模式

检测规则:
  1. 相同函数名 + 相同参数签名 + 分散在 >=N 个不同文件 = 重复实现嫌疑
  2. 排除 __init__ / __str__ / __repr__ 等 magic 方法
  3. 排除 forward() 方法（每个 nn.Module 都有一个，不算重复）
  4. 排除单文件内的同名私有函数
"""
from __future__ import annotations

import ast
import os
import sys
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"
TARGETS = ("tiandao", "tianwang", "tianshu", "tianbing", "tianlao", "tiandun",
           "tianmao", "tiangui", "tianjie", "tiangong", "tianyan")

MAGIC_METHODS = {
    "__init__", "__new__", "__call__", "__str__", "__repr__", "__len__",
    "__iter__", "__next__", "__getitem__", "__setitem__", "__delitem__",
    "__enter__", "__exit__", "__hash__", "__eq__", "__ne__", "__lt__",
    "__le__", "__gt__", "__ge__", "__add__", "__sub__", "__mul__",
    "__del__", "__contains__", "__bool__", "__getattr__", "__setattr__",
    "__delattr__", "__post_init__",
    "forward", "to_dict", "from_dict", "to_json", "from_json",
    "step", "wire", "shutdown", "initialize", "setup",
}


def get_signature(node: ast.FunctionDef) -> tuple:
    params = []
    for arg in node.args.args:
        params.append(arg.arg)
    if node.args.vararg:
        params.append(f"*{node.args.vararg.arg}")
    if node.args.kwarg:
        params.append(f"**{node.args.kwarg.arg}")
    return (node.name, tuple(params))


def scan(min_files: int = 3) -> dict[str, list[str]]:
    sig_map: dict[tuple, list[str]] = defaultdict(list)

    for root, dirs, files in os.walk(str(SRC)):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fname in files:
            if not fname.endswith(".py") or fname.startswith("__"):
                continue
            fp = os.path.join(root, fname)
            rel = os.path.relpath(fp, str(SRC))
            top = rel.split(os.sep)[0]
            if top not in TARGETS:
                continue
            try:
                with open(fp, encoding="utf-8", errors="ignore") as fh:
                    tree = ast.parse(fh.read())
            except Exception:
                continue

            seen_in_file: set[tuple] = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if node.name in MAGIC_METHODS:
                    continue
                if len(node.body) < 2:
                    continue
                sig = get_signature(node)
                if sig not in seen_in_file:
                    sig_map[sig].append(rel)
                    seen_in_file.add(sig)

    duplicates: dict[str, list[str]] = {}
    for (fn_name, params), paths in sig_map.items():
        uniq = sorted(set(paths))
        if len(uniq) >= min_files:
            key = f"{fn_name}({', '.join(params[:5])})"
            if len(params) > 5:
                key += f"... ({len(params)} params)"
            duplicates[key] = uniq

    return dict(sorted(duplicates.items(), key=lambda x: -len(x[1])))


def main() -> None:
    parser = ArgumentParser(description="天道架构强制检查：函数签名级重复实现")
    parser.add_argument("--min-files", type=int, default=3, help="最少跨多少个文件才算重复（默认3）")
    parser.add_argument("--strict", action="store_true", help="CI模式")
    parser.add_argument("--top", type=int, default=30, help="显示Top N（默认30）")
    args = parser.parse_args()

    dups = scan(min_files=args.min_files)
    total = len(dups)
    total_files = sum(len(v) for v in dups.values())

    print(f"\n{'='*70}")
    print(f"  函数签名重复检测 — 同名+同参数 ≥ {args.min_files} 个文件")
    print(f"{'='*70}")
    print(f"\n  重复函数数: {total}")
    print(f"  涉及文件次: {total_files}")
    print(f"  平均重复度: {total_files / max(1, total):.1f} 文件/函数")
    print()

    shown = 0
    for sig, paths in dups.items():
        if shown >= args.top:
            break
        print(f"  ★ {sig} → {len(paths)} 个文件")
        for p in paths[:4]:
            print(f"      - {p}")
        if len(paths) > 4:
            print(f"      ... 还有 {len(paths)-4} 个")
        print()
        shown += 1

    if total > args.top:
        print(f"  ... 还有 {total - args.top} 个未显示，用 --top 调整")

    print(f"\n  状态: {'✅ 良好' if total < 200 else '⚠️ 偏高' if total < 500 else '❌ 严重重复'}")
    if args.strict and total > 300:
        sys.exit(1)
    print()


if __name__ == "__main__":
    main()
