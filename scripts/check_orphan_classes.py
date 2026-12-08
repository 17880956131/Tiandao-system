#!/usr/bin/env python
"""天道架构强制检查：孤儿类扫描 + 基类继承合规报告

用法:
  python scripts/check_orphan_classes.py            # 全量报告
  python scripts/check_orphan_classes.py --layer 4  # 只看 L4
  python scripts/check_orphan_classes.py --strict   # 非零退出（CI模式）
  python scripts/check_orphan_classes.py --json     # JSON输出

规则:
  1. 任何类在 tiandao/L4_0_engines/ 下 → 必须继承 foundation 基类（推荐 BaseModule）
  2. 任何类在 tianX/ 下 → 必须继承 BaseBusinessSystem 或 BaseSecurityModule
  3. dataclass / Enum / Exception 作为纯类型，允许不继承（豁免）
  4. 自引用内部类允许不继承（已定义在父类中）
"""
from __future__ import annotations

import ast
import json
import os
import sys
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"
FOUNDATION_DIR = SRC / "common" / "L3_0_base"

LAYER_MAP = {
    "L0_0_adapters": 0, "L1_0_definitions": 1, "L2_0_tools": 2,
    "L3_0_base": 3, "L4_0_engines": 4, "L4_1_models": 4,
    "L5_0_core": 5, "L5_1_system": 5, "L5_2_services": 5,
}
TIAN_SYSTEMS = {
    "tianwang", "tianshu", "tianbing", "tianlao", "tiandun",
    "tianmao", "tiangui", "tianjie", "tiangong", "tianyan",
}
LAYER_NAMES = {
    0: "L0适配层", 1: "L1定义层", 2: "L2工具层",
    3: "L3基类层", 4: "L4模块层", 5: "L5应用层", 6: "L6业务层",
}


import logging
_logger = logging.getLogger(__name__)
def collect_foundation_classes() -> set[str]:
    bases: set[str] = set()
    for fp in FOUNDATION_DIR.rglob("*.py"):
        if fp.name.startswith("__"):
            continue
        try:
            with open(fp, encoding="utf-8", errors="ignore") as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    bases.add(node.name)
        except Exception as e:
            _logger.debug("collect_foundation_classes 操作失败: %s", e)
    return bases


def classify_class(node: ast.ClassDef) -> str:
    """返回类型标签: BASE / TYPES / EXCEPTION / ENUM / DATACLASS / ORPHAN"""
    bases_ids = []
    is_abc = False
    has_abstract = False
    is_dataclass = False

    for b in node.bases:
        if isinstance(b, ast.Name):
            bases_ids.append(b.id)
            if b.id in ("ABC", "ABCMeta"):
                is_abc = True
        elif isinstance(b, ast.Attribute):
            bases_ids.append(ast.unparse(b))

    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "dataclass":
            is_dataclass = True
        elif isinstance(dec, ast.Call):
            if isinstance(dec.func, ast.Name) and dec.func.id == "dataclass":
                is_dataclass = True

    for child in ast.walk(node):
        if isinstance(child, ast.FunctionDef):
            for dec in child.decorator_list:
                if isinstance(dec, ast.Name) and dec.id == "abstractmethod":
                    has_abstract = True
                elif isinstance(dec, ast.Attribute) and dec.attr == "abstractmethod":
                    has_abstract = True

    # 纯类型豁免
    if any(b in ("Enum", "IntEnum", "StrEnum", "Flag", "IntFlag") for b in bases_ids):
        return "ENUM"
    if any(b in ("Exception", "BaseException", "Warning", "Error") for b in bases_ids):
        return "EXCEPTION"
    if "TypedDict" in bases_ids or "NamedTuple" in bases_ids:
        return "TYPES"
    if is_dataclass:
        return "DATACLASS"

    # 基类
    if is_abc or has_abstract:
        return "BASE"

    has_any_base = len(bases_ids) > 1 or (len(bases_ids) == 1 and bases_ids[0] != "" and bases_ids[0] != "object")
    if has_any_base:
        return "INHERITED"
    return "ORPHAN"


def get_layer(rel_path: str) -> int:
    parts = rel_path.replace("\\", "/").split("/")
    top = parts[0]
    if top == "common" and len(parts) >= 2:
        return LAYER_MAP.get(parts[1], -1)
    if top in TIAN_SYSTEMS:
        return 6
    return -1


def scan() -> dict:
    foundation_classes = collect_foundation_classes()

    results: dict[str, list[dict]] = defaultdict(list)
    stats: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    for root, dirs, files in os.walk(str(SRC)):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fname in files:
            if not fname.endswith(".py") or fname.startswith("__"):
                continue
            fp = os.path.join(root, fname)
            rel = os.path.relpath(fp, str(SRC))
            layer = get_layer(rel)
            if layer < 0:
                continue

            try:
                with open(fp, encoding="utf-8", errors="ignore") as fh:
                    source = fh.read()
                tree = ast.parse(source)
            except Exception:
                continue

            # 检测顶层是否已有重导出标记
            first_stmt = ""
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                    first_stmt = str(node.value.value)[:60]
                break
            is_reexport = "re-export" in first_stmt.lower() or "重导出" in first_stmt

            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                if node.name.startswith("_"):
                    continue

                category = classify_class(node)
                bases = []
                for b in node.bases:
                    if isinstance(b, ast.Name):
                        bases.append(b.id)
                    elif isinstance(b, ast.Attribute):
                        bases.append(ast.unparse(b))

                inherited_foundation = any(b in foundation_classes for b in bases)

                stats[category][layer] += 1

                # L3 foundation 内部的基类不报孤儿（它们本身就是基类）
                in_foundation = "/foundation/" in rel or "\\foundation\\" in rel

                if category == "ORPHAN" and not is_reexport and not in_foundation:
                    results["orphans"].append({
                        "class": node.name,
                        "file": rel,
                        "layer": layer,
                        "bases": bases,
                    })

                if category == "INHERITED" and not inherited_foundation and layer >= 3:
                    results["inherited_non_foundation"].append({
                        "class": node.name,
                        "file": rel,
                        "layer": layer,
                        "bases": bases,
                    })

    return {
        "orphans": results["orphans"],
        "inherited_non_foundation": results["inherited_non_foundation"],
        "stats": {cat: {str(k): v for k, v in lv.items()} for cat, lv in stats.items()},
    }


def main() -> None:
    parser = ArgumentParser(description="天道架构强制检查：孤儿类扫描")
    parser.add_argument("--layer", type=int, default=None, help="只看指定层")
    parser.add_argument("--strict", action="store_true", help="CI模式：孤儿类>阈值则非零退出")
    parser.add_argument("--json", action="store_true", help="JSON输出")
    parser.add_argument("--threshold", type=int, default=500, help="孤儿类阈值（默认500）")
    args = parser.parse_args()

    data = scan()
    orphans = data["orphans"]
    non_found = data["inherited_non_foundation"]

    if args.json:
        print(json.dumps({
            "orphan_count": len(orphans),
            "inherited_non_foundation_count": len(non_found),
            "orphans_by_layer": {
                str(lv): len([o for o in orphans if o["layer"] == lv])
                for lv in range(7)
            },
        }, ensure_ascii=False, indent=2))
        sys.exit(0)

    # 按层分组
    orphan_by_layer: dict[int, list[dict]] = defaultdict(list)
    for o in orphans:
        orphan_by_layer[o["layer"]].append(o)

    total = len(orphans)
    print(f"\n{'='*70}")
    print(f"  孤儿类扫描报告 — 未继承任何 foundation 基类的独立类")
    print(f"{'='*70}")
    print(f"\n  总孤儿类: {total}")
    print(f"  继承非foundation基类（需审计）: {len(non_found)}")
    print()

    for lv in range(7):
        items = orphan_by_layer[lv]
        if args.layer is not None and lv != args.layer:
            continue
        if not items:
            continue
        print(f"  {LAYER_NAMES[lv]}: {len(items)} 个")
        for o in items[:8]:
            bases_str = f"({', '.join(o['bases'])})" if o['bases'] else "(object)"
            print(f"    - {o['class']:35s} {bases_str:25s} {o['file']}")
        if len(items) > 8:
            print(f"    ... 还有 {len(items) - 8} 个")
        print()

    print(f"{'─'*50}")
    print(f"  统计：")
    for cat, lv_data in data["stats"].items():
        cat_total = sum(int(v) for v in lv_data.values())
        if cat_total > 20:
            print(f"    {cat:20s} {cat_total:>5}")

    inheritance_rate = 0
    total_classes_for_rate = sum(int(v) for v in data["stats"].get("ORPHAN", {}).values()) + \
                              sum(int(v) for v in data["stats"].get("INHERITED", {}).values()) + \
                              sum(int(v) for v in data["stats"].get("BASE", {}).values())
    if total_classes_for_rate > 0:
        inherited = sum(int(v) for v in data["stats"].get("INHERITED", {}).values())
        base_count = sum(int(v) for v in data["stats"].get("BASE", {}).values())
        inheritance_rate = (inherited + base_count) * 100 // total_classes_for_rate

    print(f"\n  基类继承率: {inheritance_rate}%")
    print(f"  状态: {'✅ 良好' if inheritance_rate >= 25 else '⚠️ 偏低' if inheritance_rate >= 10 else '❌ 严重偏离'}")

    if args.strict and total > args.threshold:
        print(f"\n  ❌ 孤儿类({total})超过阈值({args.threshold})，退出码1")
        sys.exit(1)

    print()


if __name__ == "__main__":
    main()
