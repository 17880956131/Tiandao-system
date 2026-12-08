# -*- coding: utf-8 -*-
"""
变体硬编码接线检查器 (Linter)

用途:
    - CI 集成: 检测代码提交中是否引入新的硬编码变体 import
    - 本地检查: python scripts/lint_variant_wiring.py
    - 预提交钩子: 阻止包含 from .variants.xxx import 的提交

规则:
    ERROR: from.*variants.*import  — 严格禁止的硬编码变体接线
    WARN:  import.*variants        — 可能的问题，需人工复核

退出码:
    0 — 通过
    1 — 发现违规
"""
import os, glob, re, sys

# 允许列表: 这些文件可以包含 variants import（工厂/注册文件自身）
ALLOWLIST = {
    # 工厂基类允许扫描 variants
    "src/common/L3_0_base/base/variant_factory.py",
    # 模块工厂允许自动发现
    "src/common/L4_1_models/transformer/factory.py",
    # variants/__init__.py 允许聚合导出（但应逐步淘汰）
    "__init__.py",
}

# Re-export 入口文件允许存在（向后兼容）
# 这些文件作为包的公共 API 入口，重导出 variants 类
REEXPORT_ALLOWLIST = [
    r"engine\.py$",           # evolution/engine.py, memetics/engine.py 等
    r"algorithms\.py$",       # implementations/algorithms.py
    r"extended\.py$",         # implementations/extended.py
    r"bridge\.py$",           # predictor/bridge.py 等
]

# 变体目录自身的文件允许互相 import
VARIANTS_INIT = "variants/__init__.py"


def is_allowed(filepath: str) -> bool:
    rel = os.path.relpath(filepath).replace(os.sep, "/")
    # 工厂基类和自动发现模块允许
    if rel in ALLOWLIST:
        return True
    # variants/ 自身允许互相 import
    if VARIANTS_INIT in rel:
        return True
    # 任何 __init__.py 允许（包级重导出入口）
    if os.path.basename(filepath) == "__init__.py":
        return True
    # Re-export 入口文件允许存在（向后兼容）
    import re as _re
    basename = os.path.basename(filepath)
    if any(_re.match(p, basename) for p in REEXPORT_ALLOWLIST):
        return True
    return False


def lint_file(filepath: str) -> list:
    """检查单个文件，返回违规列表"""
    violations = []
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return violations

    in_multiline_string = False
    string_delimiter = None
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        # 跳过单行注释
        if stripped.startswith("#"):
            continue
        # 跟踪多行字符串状态（docstring / 多行字符串字面量）
        if not in_multiline_string:
            if stripped.startswith('"""') or stripped.startswith("'''"):
                delim = stripped[:3]
                # 检查同一行是否闭合
                if stripped.count(delim) >= 2 or (len(stripped) > 3 and stripped.endswith(delim)):
                    pass  # 单行 docstring，跳过此行后续处理即可
                else:
                    in_multiline_string = True
                    string_delimiter = delim
                continue
        else:
            if string_delimiter in stripped:
                in_multiline_string = False
                string_delimiter = None
            continue

        # ERROR: from ...variants... import ...
        m = re.match(r'^\s*from\s+([\w\.]*variants[\w\.]*)\s+import\s+(.+)', stripped)
        if m:
            module = m.group(1)
            names = m.group(2)
            violations.append({
                "level": "ERROR",
                "line": lineno,
                "text": stripped,
                "module": module,
                "names": names,
                "message": f"硬编码变体接线: from {module} import {names}",
            })
            continue

        # WARN: import ...variants...
        m = re.match(r'^\s*import\s+([\w\.]*variants[\w\.]*)', stripped)
        if m:
            module = m.group(1)
            violations.append({
                "level": "WARN",
                "line": lineno,
                "text": stripped,
                "module": module,
                "message": f"可疑变体导入: import {module}",
            })

    return violations


def main():
    all_py = glob.glob("src/**/*.py", recursive=True)
    total_errors = 0
    total_warns = 0
    files_with_issues = 0

    print("=" * 80)
    print("变体硬编码接线检查器")
    print("=" * 80)

    for pf in sorted(all_py):
        if is_allowed(pf):
            continue

        violations = lint_file(pf)
        errors = [v for v in violations if v["level"] == "ERROR"]
        warns = [v for v in violations if v["level"] == "WARN"]

        if not violations:
            continue

        files_with_issues += 1
        total_errors += len(errors)
        total_warns += len(warns)

        print(f"\n{os.path.relpath(pf)}")
        for v in violations:
            marker = "❌" if v["level"] == "ERROR" else "⚠️"
            print(f"  {marker} 第{v['line']}行: {v['message'][:100]}")

    print("\n" + "=" * 80)
    print(f"检查完成: {len(all_py)} 个文件")
    print(f"问题文件: {files_with_issues}")
    print(f"ERROR (硬编码): {total_errors}")
    print(f"WARN  (可疑): {total_warns}")

    if total_errors > 0:
        print("\n❌ 检查未通过 — 发现硬编码变体接线")
        print("\n修复指南:")
        print("  1. 确定变体所属模块（如 transformer, attention, consciousness）")
        print("  2. 改用工厂: from common.L4_1_models.<module> import create_<module>")
        print("  3. 实例化: obj = create_<module>('<variant_name>', ...)")
        print("\n参考: docs/design/VARIANT_CODING_STANDARD.md")
        sys.exit(1)
    else:
        print("\n✅ 检查通过 — 未发现硬编码变体接线")
        sys.exit(0)


if __name__ == "__main__":
    main()
