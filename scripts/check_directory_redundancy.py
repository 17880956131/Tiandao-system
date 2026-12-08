#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
目录层级冗余扫描脚本 — 规则 L / 规则 30.11 / P516 专项

七类违规检测：
  R1 双层重复        a/a/           (如 embodied/embodied/)
  R2 父子概念重叠     a/a_b/         (如 world/world_model/)
  R3 多词压扁        a_b_c/         (如 unified_world_model_pkg/)
  R4 深层嵌套(>6层)  a/b/c/d/e/f/g/  (超过 6 层硬约束)
  R5 位置词目录名     core/, top/, modules/, simple/  (层级词非功能词)
  R6 隔层重复嵌套     a/b/a/b/       (路径段隔层重复)
  R7 同概念重复      knowledge/ vs knowledge_graph/ (同层同概念多目录)

基线冻结机制（防复发门禁）：
  --freeze             生成基线文件（当前违规快照）
  --check              对比基线，仅对新增违规退出 1
  --strict             无基线模式，发现任何违规退出 1

用法：
  python scripts/check_directory_redundancy.py                  # 全量扫描（报告）
  python scripts/check_directory_redundancy.py --type R4        # 仅深层嵌套
  python scripts/check_directory_redundancy.py --freeze          # 冻结基线
  python scripts/check_directory_redundancy.py --check          # 对比基线（CI 用）
  python scripts/check_directory_redundancy.py --check --verbose # 显示新增详情

退出码：
  0 — 无违规 / 无新增违规
  1 — 发现违规 / 发现新增违规（--strict 或 --check 模式）
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

# ── 配置 ────────────────────────────────────────────────────────────────

# P516: 扫描范围覆盖 src/ 下三个顶层目录
SCAN_ROOTS = ["src/common", "src/systems", "src/whole_brain"]

# R2 父子概念重叠：子目录名以这些父目录名为前缀时算违规
R2_MIN_PARENT_LEN = 3

# R3 多词压扁：目录名按 _ 分割后词数 ≥3 算违规
R3_MIN_WORDS = 3

# R4 深层嵌套：从扫描根算起，路径段数 >6 算违规（规则7: 源码 ≤6 层）
R4_MAX_DEPTH = 6

# R5 位置词/层级词目录名（作为独立目录名时违规）
# 这些词描述的是"位置/层级/策略"，不是功能概念
R5_POSITION_WORDS = {
    "core", "top", "modules", "module", "simple", "other",
    "base_layer", "inner", "outer", "extra", "misc",
    "common_modules", "shared_core",
}

# R5 白名单：以下目录名虽然是位置词，但属于规范命名，不算违规
# key = 目录名, value = 豁免理由
R5_EXEMPT = {
    "common": "分层分类法规范命名（金字塔沉积顶层共享根）",
    "core": "L5_0_core 的子目录 core/ 是认知核心区规范名",
    "base": "L3_0_base 的 base/ 是基类规范名",
}

# R5 魂层重导出薄壳豁免（P516 Phase 1 发现）
# 品牌层 whole_brain/systems 下的 core/ 是"魂层重导出聚合点"——
# 架构设计模式，非 R5 违规。判定条件：
#   1. 父目录是 whole_brain 或 systems
#   2. __init__.py 仅含 from import 重导出（无业务实现代码）
R5_SOUL_REEXPORT_PARENTS = {"whole_brain", "systems"}


def is_soul_reexport_shell(init_path: Path) -> bool:
    """判定 __init__.py 是否仅含 from import 重导出（魂层薄壳）

    豁免条件：
      - 文件可解析为有效 Python 模块
      - 顶层节点只允许：ImportFrom / Import / Expr(docstring) / Assign(__all__)
      - 无 class / def / 异步 / 装饰器 / 控制流等业务实现
    """
    if not init_path.exists():
        return False
    try:
        content = init_path.read_text(encoding="utf-8")
        import ast
        tree = ast.parse(content)
    except Exception:
        return False
    for node in tree.body:
        # 模块 docstring
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                continue
        # from X import Y
        if isinstance(node, ast.ImportFrom):
            continue
        # import X
        if isinstance(node, ast.Import):
            continue
        # __all__ = [...]
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__all__":
                    break
            else:
                return False  # 其他赋值——业务实现
            continue
        # 其他 ast 节点——业务实现
        return False
    return True

# 例外白名单（约定俗成的完整术语，不拆分）
WHITELIST = {
    "L0_0", "L1_0", "L2_0", "L3_0", "L4_0", "L4_1", "L5_0", "L5_1", "L5_2", "L6_0",
}

# 整体白名单目录名（完全匹配，不扫描不检查）
WHITELIST_EXACT = {
    "__pycache__", "__init__", "__pypackages__",
    ".git", ".idea", ".vscode", ".trae",
    "node_modules", "venv", "env",
}

# R2 例外：父目录是这些时，子目录即使包含父概念词也不算违规
R2_PARENT_EXEMPT = {
    "src", "tiandao", "types", "definitions", "tools", "foundation",
    "engines", "models", "core", "system", "services",
    "configs", "docs", "scripts", "tests", "data", "logs",
    "base", "variants", "integrations", "utils", "internal",
}

# 基线文件路径
BASELINE_FILE = Path(__file__).parent / "baselines" / "directory_redundancy_baseline.json"


def is_layer_dir(name: str) -> bool:
    """判断是否为 L{x}_{y}_{name} 层级目录"""
    return bool(re.match(r"^L\d+_\d+_", name))


def is_whitelisted(name: str) -> bool:
    """判断是否在白名单中"""
    if name in WHITELIST_EXACT:
        return True
    for prefix in WHITELIST:
        if name.startswith(prefix):
            return True
    return False


def get_depth_from_root(path: Path, root: Path) -> int:
    """计算路径相对于扫描根的深度（路径段数）"""
    try:
        rel = path.relative_to(root)
        return len(rel.parts)
    except ValueError:
        return 0


def scan_r1_double_layer(root: Path) -> list:
    """R1 双层重复：a/a/ 模式"""
    violations = []
    for dirpath, dirs, _ in os.walk(root):
        parent_name = Path(dirpath).name
        if not parent_name:
            continue
        for d in dirs:
            if d == parent_name and not is_whitelisted(d):
                full = (Path(dirpath) / d).as_posix()
                violations.append({
                    "type": "R1",
                    "path": full,
                    "desc": f"双层重复：{parent_name}/{d}/",
                    "fix": f"合并为 {Path(dirpath).as_posix()}/（直接展开子目录内容）",
                })
    return violations


def scan_r2_parent_child_overlap(root: Path) -> list:
    """R2 父子概念重叠：a/a_b/ 模式"""
    violations = []
    for dirpath, dirs, _ in os.walk(root):
        parent_name = Path(dirpath).name.lower()
        if not parent_name or len(parent_name) < R2_MIN_PARENT_LEN:
            continue
        if parent_name in R2_PARENT_EXEMPT:
            continue
        if is_layer_dir(parent_name):
            continue
        for d in dirs:
            if is_whitelisted(d) or is_layer_dir(d):
                continue
            dl = d.lower()
            if dl.startswith(parent_name + "_"):
                full = (Path(dirpath) / d).as_posix()
                new_name = dl[len(parent_name) + 1:]
                violations.append({
                    "type": "R2",
                    "path": full,
                    "desc": f"父子概念重叠：{parent_name}/{d}/",
                    "fix": f"子目录去掉父前缀：{Path(dirpath).as_posix()}/{new_name}/",
                })
            elif parent_name in dl and dl != parent_name and not dl.startswith(parent_name):
                if f"_{parent_name}" in dl or f"{parent_name}_" in dl:
                    full = (Path(dirpath) / d).as_posix()
                    violations.append({
                        "type": "R2",
                        "path": full,
                        "desc": f"父子概念重叠（内含）：{parent_name}/{d}/",
                        "fix": "子目录去掉父概念词：见 PYRAMID_DEPOSITION_ARCHITECTURE.md 2.7 节",
                    })
    return violations


def scan_r3_multiword_flat(root: Path) -> list:
    """R3 多词压扁：a_b_c/ 模式 (≥3 词)"""
    violations = []
    for dirpath, dirs, _ in os.walk(root):
        for d in dirs:
            if is_whitelisted(d) or is_layer_dir(d):
                continue
            tokens = d.split("_")
            if len(tokens) >= R3_MIN_WORDS:
                alpha_tokens = [t for t in tokens if re.match(r"^[a-zA-Z][a-zA-Z]*$", t)]
                if len(alpha_tokens) >= 2:
                    full = (Path(dirpath) / d).as_posix()
                    if len(tokens) == 3:
                        suggestion = f"{tokens[0]}/{tokens[1]}_{tokens[2]}/ 或 {tokens[0]}_{tokens[1]}/{tokens[2]}/"
                    else:
                        suggestion = f"{tokens[0]}/{'_'.join(tokens[1:])}/"
                    violations.append({
                        "type": "R3",
                        "path": full,
                        "desc": f"多词压扁（{len(tokens)} 词）：{d}/",
                        "fix": f"拆成目录路径：{suggestion}",
                    })
    return violations


def scan_r4_deep_nesting(root: Path) -> list:
    """R4 深层嵌套：从扫描根算起路径段数 >6（规则7: 源码 ≤6 层）"""
    violations = []
    for dirpath, dirs, _ in os.walk(root):
        # 跳过 __pycache__ 等缓存目录
        if Path(dirpath).name in WHITELIST_EXACT:
            dirs[:] = []  # 不再深入子目录
            continue
        depth = get_depth_from_root(Path(dirpath), root)
        if depth > R4_MAX_DEPTH:
            full = dirpath.replace("\\", "/")
            violations.append({
                "type": "R4",
                "path": full,
                "desc": f"深层嵌套：{depth} 层（超 {R4_MAX_DEPTH} 层上限）",
                "fix": f"扁平化：将部分层级合并为下划线命名",
            })
    return violations


def scan_r5_position_words(root: Path) -> list:
    """R5 位置词/层级词目录名：core/, top/, modules/ 等"""
    violations = []
    for dirpath, dirs, _ in os.walk(root):
        parent_name = Path(dirpath).name.lower()
        for d in dirs:
            if is_whitelisted(d) or is_layer_dir(d):
                continue
            dl = d.lower()
            if dl in R5_POSITION_WORDS:
                # 检查白名单豁免
                if dl in R5_EXEMPT:
                    # 只在父目录不是规范层级目录时才豁免
                    # L5_0_core/core/ 豁免，但 L4_0_engines/api/core/ 不豁免
                    if is_layer_dir(parent_name) or parent_name in ("l5_0_core", "l3_0_base"):
                        continue
                    # 如果父目录是规范名（如 base/）也豁免
                    if parent_name in ("base", "common"):
                        continue
                # [P516 Phase 1] 魂层重导出薄壳豁免：
                # whole_brain/core/ 这类"魂层重导出聚合点"是架构设计模式，非 R5 违规
                if parent_name in R5_SOUL_REEXPORT_PARENTS:
                    init_path = Path(dirpath) / d / "__init__.py"
                    if is_soul_reexport_shell(init_path):
                        continue
                full = (Path(dirpath) / d).as_posix()
                violations.append({
                    "type": "R5",
                    "path": full,
                    "desc": f"位置词/层级词目录名：{d}/（非功能概念）",
                    "fix": f"改为功能概念名，或合并到父目录",
                })
    return violations


def scan_r6_cross_level_duplicate(root: Path) -> list:
    """R6 隔层重复嵌套：路径段隔层重复（a/b/a/b 模式）"""
    violations = []
    for dirpath, dirs, _ in os.walk(root):
        # 跳过 __pycache__ 等缓存目录
        if Path(dirpath).name in WHITELIST_EXACT:
            dirs[:] = []
            continue
        rel = Path(dirpath).relative_to(root) if Path(dirpath) != root else Path(".")
        parts = [p.lower() for p in rel.parts]
        # 跳过路径中含 __pycache__ 的目录
        if "__pycache__" in parts:
            continue
        # 检查是否有段名在路径中出现 2 次以上（非紧邻，即隔层重复）
        seen_segments = defaultdict(list)
        for i, p in enumerate(parts):
            if not p or is_whitelisted(p) or is_layer_dir(p):
                continue
            seen_segments[p].append(i)
        for seg, positions in seen_segments.items():
            if len(positions) >= 2:
                # 紧邻重复（R1 已覆盖）跳过；这里只报隔层重复
                non_adjacent = [positions[i+1] - positions[i] > 1
                               for i in range(len(positions)-1)]
                if any(non_adjacent):
                    full = dirpath.replace("\\", "/")
                    violations.append({
                        "type": "R6",
                        "path": full,
                        "desc": f"隔层重复嵌套：'{seg}' 在路径中出现 {len(positions)} 次",
                        "fix": "去重：合并重复层级，或用更精确的功能名替换",
                    })
    return violations


def scan_r7_same_concept_duplicate(root: Path) -> list:
    """R7 同概念重复：同层存在概念重叠的目录（knowledge/ vs knowledge_graph/）"""
    violations = []
    for dirpath, dirs, _ in os.walk(root):
        # 只检查非白名单功能目录
        candidates = [d for d in dirs if not is_whitelisted(d) and not is_layer_dir(d)]
        if len(candidates) < 2:
            continue
        # 按概念前缀分组
        checked = set()
        for i, d1 in enumerate(candidates):
            if d1 in checked:
                continue
            d1l = d1.lower()
            for d2 in candidates[i+1:]:
                if d2 in checked:
                    continue
                d2l = d2.lower()
                # 情况1：一个名字是另一个的前缀（knowledge vs knowledge_graph）
                if d2l.startswith(d1l + "_") or d1l.startswith(d2l + "_"):
                    full = (Path(dirpath) / d2).as_posix()
                    violations.append({
                        "type": "R7",
                        "path": full,
                        "desc": f"同概念重复：{d1}/ vs {d2}/（同层共存）",
                        "fix": f"功能查重：确认是否可合并，或用更精确名区分",
                    })
                    checked.add(d2)
                # 情况2：共享概念词（vision_core vs vision_utils）
                elif d1l != d2l:
                    tokens1 = set(d1l.split("_"))
                    tokens2 = set(d2l.split("_"))
                    shared = tokens1 & tokens2
                    # 共享 2 词以上且非通用词
                    shared_meaningful = shared - {"core", "base", "utils", "tools", "common", "shared"}
                    if len(shared_meaningful) >= 2:
                        full = (Path(dirpath) / d2).as_posix()
                        violations.append({
                            "type": "R7",
                            "path": full,
                            "desc": f"同概念重复：{d1}/ vs {d2}/（共享概念词 {shared_meaningful}）",
                            "fix": f"功能查重：确认是否可合并",
                        })
                        checked.add(d2)
    return violations


def run_all_scans(scan_type: str = None) -> list:
    """运行所有扫描，返回违规列表"""
    all_violations = []
    for root in SCAN_ROOTS:
        root_path = Path(root)
        if not root_path.exists():
            continue
        if scan_type in (None, "R1"):
            all_violations.extend(scan_r1_double_layer(root_path))
        if scan_type in (None, "R2"):
            all_violations.extend(scan_r2_parent_child_overlap(root_path))
        if scan_type in (None, "R3"):
            all_violations.extend(scan_r3_multiword_flat(root_path))
        if scan_type in (None, "R4"):
            all_violations.extend(scan_r4_deep_nesting(root_path))
        if scan_type in (None, "R5"):
            all_violations.extend(scan_r5_position_words(root_path))
        if scan_type in (None, "R6"):
            all_violations.extend(scan_r6_cross_level_duplicate(root_path))
        if scan_type in (None, "R7"):
            all_violations.extend(scan_r7_same_concept_duplicate(root_path))

    # 去重（按 type + path）
    seen = set()
    unique = []
    for v in all_violations:
        key = (v["type"], v["path"])
        if key not in seen:
            seen.add(key)
            unique.append(v)

    unique.sort(key=lambda x: (x["type"], x["path"]))
    return unique


def freeze_baseline() -> int:
    """冻结当前违规清单为基线文件"""
    violations = run_all_scans()
    baseline = {
        "total": len(violations),
        "by_type": {},
        "violations": [],
    }
    for v in violations:
        t = v["type"]
        baseline["by_type"][t] = baseline["by_type"].get(t, 0) + 1
        baseline["violations"].append({
            "type": v["type"],
            "path": v["path"],
            "desc": v["desc"],
        })

    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_FILE.write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"✅ 基线已冻结：{len(violations)} 处违规 → {BASELINE_FILE}")
    for t, count in sorted(baseline["by_type"].items()):
        print(f"   {t}: {count} 处")
    return 0


def check_against_baseline(verbose: bool = False) -> int:
    """对比基线，仅对新增违规退出 1"""
    if not BASELINE_FILE.exists():
        print(f"⚠ 基线文件不存在：{BASELINE_FILE}")
        print("  请先运行：python scripts/check_directory_redundancy.py --freeze")
        return 0

    baseline = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    baseline_keys = {(v["type"], v["path"]) for v in baseline["violations"]}

    current = run_all_scans()
    current_keys = {(v["type"], v["path"]) for v in current}

    new_violations = [v for v in current if (v["type"], v["path"]) not in baseline_keys]
    fixed_violations = [v for v in baseline["violations"]
                        if (v["type"], v["path"]) not in current_keys]

    print(f"基线违规：{baseline['total']} 处 | 当前违规：{len(current)} 处")
    print(f"新增违规：{len(new_violations)} 处 | 已修复：{len(fixed_violations)} 处")

    if new_violations:
        print(f"\n❌ 发现 {len(new_violations)} 处新增违规：")
        for v in new_violations:
            print(f"  [{v['type']}] {v['path']}")
            print(f"         {v['desc']}")
            print(f"         修复: {v.get('fix', '—')}")
            print()
        print("防止新增：请将新目录命名对齐规则7（金字塔沉积）和规则36（目录分类法冻结）")
        return 1
    else:
        print("✅ 无新增违规")
        if verbose and fixed_violations:
            print(f"\n已修复（{len(fixed_violations)} 处）：")
            for v in fixed_violations:
                print(f"  [{v['type']}] {v['path']}")
        return 0


def main():
    parser = argparse.ArgumentParser(
        description="目录层级冗余扫描（R1-R7 + 基线冻结）— P516 专项"
    )
    parser.add_argument("--type", choices=["R1", "R2", "R3", "R4", "R5", "R6", "R7"],
                        help="仅扫描指定类型")
    parser.add_argument("--strict", action="store_true",
                        help="无基线模式，发现任何违规退出 1")
    parser.add_argument("--freeze", action="store_true",
                        help="冻结当前违规为基线文件")
    parser.add_argument("--check", action="store_true",
                        help="对比基线，仅对新增违规退出 1（CI 用）")
    parser.add_argument("--verbose", action="store_true",
                        help="显示详情")
    args = parser.parse_args()

    if args.freeze:
        return freeze_baseline()

    if args.check:
        return check_against_baseline(verbose=args.verbose)

    # 默认：全量扫描报告
    unique = run_all_scans(args.type)

    if not unique:
        print("✅ 目录层级冗余检查通过：0 处违规")
        return 0

    # 按类型统计
    by_type = defaultdict(list)
    for v in unique:
        by_type[v["type"]].append(v)

    type_names = {
        "R1": "双层重复",
        "R2": "父子概念重叠",
        "R3": "多词压扁",
        "R4": "深层嵌套(>6层)",
        "R5": "位置词目录名",
        "R6": "隔层重复嵌套",
        "R7": "同概念重复",
    }

    print(f"❌ 目录层级冗余违规：{len(unique)} 处")
    for t in ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]:
        if t in by_type:
            print(f"   {t} {type_names.get(t, '')}:  {len(by_type[t])} 处")
    print()

    if args.verbose or not args.strict:
        for v in unique:
            print(f"  [{v['type']}] {v['path']}")
            print(f"         {v['desc']}")
            print(f"         修复: {v['fix']}")
            print()

    print("详见：")
    print("  - P516_src目录金字塔沉积违规诊断专项.md")
    print("  - PYRAMID_DEPOSITION_ARCHITECTURE.md 第 2.7 节")
    print("  - 规则 7（金字塔沉积原则）+ 规则 36（目录分类法冻结）")
    print()
    print("防复发门禁：")
    print("  python scripts/check_directory_redundancy.py --freeze   # 冻结基线")
    print("  python scripts/check_directory_redundancy.py --check    # CI 门禁")

    if args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
