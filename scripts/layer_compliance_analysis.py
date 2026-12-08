import ast
import os
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src" / "tiandao"

LAYER_MAP = {
    "L1": {
        "dirs": [
            SRC / "definitions",
            SRC / "adapters" / "external",
        ],
        "label": "L1 基础层 (definitions + adapters/external)",
        "import_paths": ["tiandao.L1_0_definitions", "tiandao.L0_0_adapters.external"],
    },
    "L2": {
        "dirs": [
            SRC / "toolkit",
        ],
        "label": "L2 工具层 (toolkit)",
        "import_paths": ["tiandao.L2_0_tools"],
    },
    "L3": {
        "dirs": [
            SRC / "foundation",
        ],
        "label": "L3 基类层 (foundation)",
        "import_paths": ["common.L3_0_base"],
    },
    "L4": {
        "dirs": [
            SRC / "engines",
        ],
        "label": "L4 模块层 (engines)",
        "import_paths": ["tiandao.L4_0_engines"],
    },
    "L5": {
        "dirs": [
            SRC / "core",
            SRC / "runtime",
        ],
        "label": "L5 应用层 (core + runtime)",
        "import_paths": ["tiandao.L5_0_core", "tiandao.runtime"],
    },
}

VIOLATION_CHECKS = [
    {
        "name": "L2(toolkit) → L4(engines)",
        "source_layer": "L2",
        "target_import": "tiandao.L4_0_engines",
        "severity": "HIGH",
        "reason": "工具层不应依赖模块层，违反单向依赖原则",
    },
    {
        "name": "L3(foundation) → L4(engines)",
        "source_layer": "L3",
        "target_import": "tiandao.L4_0_engines",
        "severity": "HIGH",
        "reason": "基类层不应依赖模块层，违反单向依赖原则",
    },
    {
        "name": "L1(definitions) → L3(foundation)",
        "source_layer": "L1",
        "target_import": "common.L3_0_base",
        "severity": "HIGH",
        "reason": "基础层不应依赖基类层",
    },
    {
        "name": "L1(definitions) → L4(engines)",
        "source_layer": "L1",
        "target_import": "tiandao.L4_0_engines",
        "severity": "HIGH",
        "reason": "基础层不应依赖模块层",
    },
    {
        "name": "L1(definitions) → L5/core",
        "source_layer": "L1",
        "target_import": "tiandao.L5_0_core",
        "severity": "HIGH",
        "reason": "基础层不应依赖应用层",
    },
    {
        "name": "L2(toolkit) → L5/core",
        "source_layer": "L2",
        "target_import": "tiandao.L5_0_core",
        "severity": "MEDIUM",
        "reason": "工具层依赖应用层，通常应走 foundation",
    },
    {
        "name": "L3(foundation) → L5/core",
        "source_layer": "L3",
        "target_import": "tiandao.L5_0_core",
        "severity": "MEDIUM",
        "reason": "基类层依赖应用层，通常应反向",
    },
]


def get_py_files(dirs):
    """递归获取所有 .py 文件（排除 __pycache__）"""
    files = []
    for d in dirs:
        if not d.exists():
            continue
        for root, dirnames, filenames in os.walk(d):
            dirnames[:] = [dn for dn in dirnames if dn != "__pycache__"]
            for fn in filenames:
                if fn.endswith(".py"):
                    files.append(Path(root) / fn)
    return files


def analyze_file(filepath):
    """返回 (line_count, class_count, import_set)"""
    try:
        with open(filepath, encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception:
        return 0, 0, set()

    line_count = len(content.splitlines())
    class_count = 0
    imports = set()

    try:
        tree = ast.parse(content)
    except SyntaxError:
        return line_count, 0, set()

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_count += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)

    return line_count, class_count, imports


def main():
    print("=" * 70)
    print("天道系统 — 分层合规分析报告")
    print("=" * 70)

    # ========== 1. 层级映射统计 ==========
    print("\n## 1. 层级映射统计\n")
    layer_stats = {}

    for layer_name, layer_info in LAYER_MAP.items():
        files = get_py_files(layer_info["dirs"])
        total_lines = 0
        total_classes = 0
        all_imports = set()

        for fp in files:
            lc, cc, imps = analyze_file(fp)
            total_lines += lc
            total_classes += cc
            all_imports.update(imps)

        layer_stats[layer_name] = {
            "file_count": len(files),
            "total_lines": total_lines,
            "total_classes": total_classes,
            "all_imports": all_imports,
        }
        print(
            f"  {layer_info['label']}: "
            f"{len(files):>4} files, "
            f"{total_lines:>7} lines, "
            f"{total_classes:>5} classes"
        )

    total_files = sum(s["file_count"] for s in layer_stats.values())
    total_lines_all = sum(s["total_lines"] for s in layer_stats.values())
    total_classes_all = sum(s["total_classes"] for s in layer_stats.values())
    print(f"\n  {'总计':>38}: {total_files:>4} files, {total_lines_all:>7} lines, {total_classes_all:>5} classes")

    # ========== 2. 层级违规检测 ==========
    print("\n## 2. 层级违规检测\n")

    total_violations = 0
    violation_details = []

    for check in VIOLATION_CHECKS:
        source_layer = check["source_layer"]
        target_import = check["target_import"]
        layer_info = LAYER_MAP[source_layer]
        source_files = get_py_files(layer_info["dirs"])

        violating_files = []
        for fp in source_files:
            lc, cc, imports = analyze_file(fp)
            for imp in imports:
                if imp == target_import or imp.startswith(target_import + "."):
                    violating_files.append(str(fp.relative_to(PROJECT_ROOT)))
                    break

        count = len(violating_files)
        total_violations += count
        violation_details.append({
            "check": check,
            "count": count,
            "files": violating_files,
        })

        status = "⚠️ " if count > 0 else "✅ "
        print(f"  {status}{check['name']}: {count} files [{check['severity']}]")
        print(f"     {check['reason']}")

        if violating_files and count <= 20:
            for vf in violating_files[:20]:
                print(f"       → {vf}")
        elif count > 20:
            for vf in violating_files[:20]:
                print(f"       → {vf}")
            print(f"       ... 还有 {count - 20} 个文件")

        print()

    # ========== 3. 循环导入风险 ==========
    print("## 3. 循环导入风险检测（foundation ↔ engines）\n")

    foundation_files = get_py_files(LAYER_MAP["L3"]["dirs"])
    engines_files = get_py_files(LAYER_MAP["L4"]["dirs"])

    foundation_imports_engines = set()
    for fp in foundation_files:
        _, _, imports = analyze_file(fp)
        for imp in imports:
            if imp == "tiandao.L4_0_engines" or imp.startswith("tiandao.L4_0_engines."):
                foundation_imports_engines.add(str(fp.relative_to(PROJECT_ROOT)))

    engines_imports_foundation = set()
    for fp in engines_files:
        _, _, imports = analyze_file(fp)
        for imp in imports:
            if imp == "common.L3_0_base" or imp.startswith("common.L3_0_base."):
                engines_imports_foundation.add(str(fp.relative_to(PROJECT_ROOT)))

    print(f"  foundation → engines: {len(foundation_imports_engines)} files")
    for f in sorted(foundation_imports_engines)[:15]:
        print(f"    → {f}")

    print(f"\n  engines → foundation: {len(engines_imports_foundation)} files")
    for f in sorted(engines_imports_foundation)[:15]:
        print(f"    → {f}")

    if foundation_imports_engines and engines_imports_foundation:
        print("\n  ⚠️ 存在双向导入链：foundation ←→ engines")
        print("     这不一定等于循环导入（可能不同子模块），但需要检查")
    elif foundation_imports_engines:
        print("\n  ⚠️ foundation 导入 engines — 违反单向依赖原则")
    else:
        print("\n  ✅ 无严重循环导入风险")

    # ========== 4. 大文件清单 ==========
    print("\n## 4. L4/engines/ 大文件清单\n")
    print("  (阈值: ≥800行 或 ≥8个类/函数)\n")

    engines_py_files = get_py_files(LAYER_MAP["L4"]["dirs"])
    large_files = []

    for fp in engines_py_files:
        lc, cc, _ = analyze_file(fp)
        # 也统计顶层函数数
        try:
            with open(fp, encoding="utf-8", errors="ignore") as f:
                content = f.read()
            tree = ast.parse(content)
            func_count = sum(1 for node in ast.iter_child_nodes(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
        except Exception:
            func_count = 0

        total_items = cc + func_count
        if lc >= 800 or total_items >= 8:
            large_files.append((fp, lc, cc, func_count, total_items))

    large_files.sort(key=lambda x: -x[4])

    if not large_files:
        print("  ✅ 没有超过阈值的大文件")
    else:
        print(f"  {'文件':<70} {'行数':>6} {'类':>4} {'函数':>5} {'合计':>5}")
        print(f"  {'-'*70} {'------':>6} {'----':>4} {'-----':>5} {'-----':>5}")
        for fp, lc, cc, fc, total in large_files[:20]:
            rel_path = str(fp.relative_to(PROJECT_ROOT))
            print(f"  {rel_path:<70} {lc:>6} {cc:>4} {fc:>5} {total:>5}")

    # ========== 5. 汇总结论 ==========
    print("\n" + "=" * 70)
    print("## 5. 汇总结论")
    print("=" * 70)

    high_violations = [v for v in violation_details if v["check"]["severity"] == "HIGH" and v["count"] > 0]
    medium_violations = [v for v in violation_details if v["check"]["severity"] == "MEDIUM" and v["count"] > 0]

    print(f"\n  🔴 HIGH 级违规: {sum(v['count'] for v in high_violations)} files ({len(high_violations)} 类违规)")
    for v in high_violations:
        print(f"     └─ {v['check']['name']}: {v['count']} files — {v['check']['reason']}")

    print(f"\n  🟡 MEDIUM 级违规: {sum(v['count'] for v in medium_violations)} files ({len(medium_violations)} 类违规)")
    for v in medium_violations:
        print(f"     └─ {v['check']['name']}: {v['count']} files — {v['check']['reason']}")

    if total_violations == 0:
        print("\n  ✅ 未发现分层违规")
    else:
        print(f"\n  📊 总违规文件数: {total_violations}")
        print()
        print("  🔧 修复建议:")
        if any(v["check"]["name"] == "L2(toolkit) → L4(engines)" and v["count"] > 0 for v in violation_details):
            print("     1. L2→L4: 将共享逻辑提取到 foundation 或 toolkit 自身")
        if any(v["check"]["name"] == "L3(foundation) → L4(engines)" and v["count"] > 0 for v in violation_details):
            print("     2. L3→L4: foundation 不应依赖 engines，提取共享到更底层")
        if any(v["check"]["name"].startswith("L1") and v["count"] > 0 for v in violation_details):
            print("     3. L1→上层: definitions 应为纯数据定义，不应依赖任何业务模块")

    print(f"\n  📏 L4 engines 大文件: {len(large_files)} 个超过阈值（阈值: ≥800行 或 ≥8类+函数）")
    if large_files:
        oversized_lines = [f for f in large_files if f[1] >= 1000]
        print(f"    其中 ≥1000行: {len(oversized_lines)} 个")
        for fp, lc, cc, fc, _ in oversized_lines[:5]:
            print(f"      → {fp.relative_to(PROJECT_ROOT)} ({lc}行, {cc}类)")

    print("\n" + "=" * 70)
    print("分析完成。")
    print("=" * 70)


if __name__ == "__main__":
    main()
