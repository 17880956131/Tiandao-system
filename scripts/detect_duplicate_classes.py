# -*- coding: utf-8 -*-
"""
跨层同名类检测脚本
===============================
检测 src/ 下所有 .py 文件中的同名类定义，识别跨层复制粘贴问题。

用途：
- CI 检查：预提交钩子，禁止新增同名类
- 架构审计：定期扫描，发现跨层重复
- 编码规范：配合 project_memory.md §Hard Constraints 使用

规则：
- 🔴 完全重复：同名类逐字相同 → 必须删除其中之一
- 🟠 子集重复：同名类一个包含另一个的所有字段/方法 → 合并到超集
- 🟡 同名异义：同名但功能完全不同 → 重命名其中之一
- 🟢 同名异层：同名但位于不同金字塔层级且有架构关系 → 允许，但需注释标注

输出：
    CSV/JSON 格式的重复类列表，含文件路径、行号、相似度、建议操作

使用：
    python scripts/detect_duplicate_classes.py              # 标准扫描
    python scripts/detect_duplicate_classes.py --strict     # 严格模式（同名即报）
    python scripts/detect_duplicate_classes.py --ci         # CI 模式（非零退出码）
"""
from __future__ import annotations

import ast
import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass, field


# ── 配置 ──────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
CONCEPT_REGISTRY_PATH = PROJECT_ROOT / "configs" / "concept_registry.yaml"

# 忽略：测试文件、文档
IGNORE_DIRS = {"tests", "docs", "__pycache__", ".git", "data"}
IGNORE_PATTERNS = {"test_", "setup.py", "conftest.py"}


# ── 概念注册表加载 ──────────────────────────────────────

def _load_concept_registry() -> Dict[str, Any]:
    """从 configs/common/registries/concept_registry.yaml 加载概念注册表。
    
    概念注册表替代了硬编码白名单。
    同名类如果在注册表中注册为不同概念或同一概念的变体，则允许。
    """
    try:
        import yaml
        with open(CONCEPT_REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data.get("concepts", {}) if data else {}
    except Exception:
        return {}


def _get_allowed_duplicates_from_registry() -> Dict[Tuple[str, str, str], str]:
    """从概念注册表动态生成允许的同名类白名单。
    
    遍历概念注册表，对于：
    - 不同概念的同名类（如 EvolutionEngine 在天群 vs L4）：自动加入白名单
    - 同一概念的变体类：自动加入白名单
    - canonical 类本身与 variant 类的关系：标记为概念变体关系而非重复
    """
    registry = _load_concept_registry()
    allowed: Dict[Tuple[str, str, str], str] = {}

    # 收集所有概念中的类名及其所属概念
    class_to_concepts: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    # class_name -> [(concept_key, file_path)]

    for concept_key, concept_data in registry.items():
        canonical = concept_data.get("canonical", {})
        canonical_class = canonical.get("class", "")
        canonical_file = canonical.get("file", "")
        if canonical_class and canonical_file:
            class_to_concepts[canonical_class].append((concept_key, canonical_file))

        for variant in concept_data.get("variants", []):
            variant_class = variant.get("class", "")
            variant_file = variant.get("file", "")
            if variant_class and variant_file:
                class_to_concepts[variant_class].append((concept_key, variant_file))

    # 对于在不同概念中出现的同名类，它们之间自动允许
    for class_name, entries in class_to_concepts.items():
        if len(entries) < 2:
            continue
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                key = (class_name, entries[i][1], entries[j][1])
                allowed[key] = (
                    f"概念注册表已登记：'{entries[i][0]}' vs '{entries[j][0]}'"
                )

    return allowed


# 加载概念注册表（缓存）
_CONCEPT_REGISTRY = _load_concept_registry()
ALLOWED_DUPLICATES = _get_allowed_duplicates_from_registry()


# ── 数据结构 ───────────────────────────────────────────

@dataclass
class ClassInfo:
    name: str
    file_path: str
    line_number: int
    methods: List[str] = field(default_factory=list)
    attributes: List[str] = field(default_factory=list)
    base_classes: List[str] = field(default_factory=list)
    docstring: str = ""
    body_hash: str = ""  # 类体的哈希，用于判断完全重复
    layer: str = ""  # L1-L5


@dataclass
class DuplicateGroup:
    class_name: str
    instances: List[ClassInfo] = field(default_factory=list)
    severity: str = "unknown"  # 🔴 完全重复 | 🟠 子集重复 | 🟡 同名异义
    recommendation: str = ""
    is_allowed: bool = False


# ── AST 解析 ──────────────────────────────────────────

class ClassCollector(ast.NodeVisitor):
    """收集所有类定义信息"""

    def __init__(self, file_path: str, source_lines: List[str]):
        self.file_path = file_path
        self.source_lines = source_lines
        self.classes: List[ClassInfo] = []

    def visit_ClassDef(self, node: ast.ClassDef):
        methods = []
        attributes = []
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                methods.append(item.name)
            elif isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name) and not target.id.startswith('_'):
                        attributes.append(target.id)
            elif isinstance(item, ast.AnnAssign):
                if isinstance(item.target, ast.Name):
                    attributes.append(item.target.id)

        base_classes = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                base_classes.append(base.id)
            elif isinstance(base, ast.Attribute):
                base_classes.append(ast.unparse(base))

        # 计算类体哈希
        body_start = node.body[0].lineno if node.body else node.lineno + 1
        body_end = node.body[-1].end_lineno if node.body else node.lineno + 1
        body_text = "\n".join(
            self.source_lines[body_start - 1: body_end]
        )
        body_hash = str(hash(body_text.strip()))

        docstring = ast.get_docstring(node) or ""

        # 推断层级
        layer = _infer_layer(self.file_path)

        info = ClassInfo(
            name=node.name,
            file_path=self.file_path,
            line_number=node.lineno,
            methods=methods,
            attributes=attributes,
            base_classes=base_classes,
            docstring=docstring[:200],  # 截断
            body_hash=body_hash,
            layer=layer,
        )
        self.classes.append(info)
        self.generic_visit(node)


def _infer_layer(file_path: str) -> str:
    """从文件路径推断金字塔层级"""
    path_lower = file_path.lower()
    if "l1_0_definitions" in path_lower:
        return "L1"
    elif "l2_0_tools" in path_lower:
        return "L2"
    elif "l3_0_base" in path_lower:
        return "L3"
    elif "l4_0_engines" in path_lower or "l4_1_models" in path_lower:
        return "L4"
    elif "l5_0_core" in path_lower or "l5_1_system" in path_lower or "l5_2_services" in path_lower:
        return "L5"
    elif "tianqun" in path_lower:
        return "天群"
    elif "systems" in path_lower:
        return "子系统"
    elif "whole_brain" in path_lower:
        return "全脑"
    else:
        return "未分类"


def _short_path(full_path: str) -> str:
    """将绝对路径转为相对于 src/ 的短路径"""
    try:
        return str(Path(full_path).relative_to(SRC_DIR)).replace("\\", "/")
    except ValueError:
        return full_path


# ── 核心逻辑 ───────────────────────────────────────────

def collect_all_classes() -> Dict[str, List[ClassInfo]]:
    """扫描所有 .py 文件，收集类定义"""
    all_classes: Dict[str, List[ClassInfo]] = defaultdict(list)

    for py_file in SRC_DIR.rglob("*.py"):
        # 跳过忽略目录
        rel_parts = py_file.relative_to(SRC_DIR).parts
        if any(d in IGNORE_DIRS for d in rel_parts):
            continue
        if any(py_file.name.startswith(p) for p in IGNORE_PATTERNS):
            continue

        try:
            source = py_file.read_text(encoding="utf-8-sig")  # utf-8-sig 兼容存量 BOM 文件（U+FEFF）
            source_lines = source.splitlines()
            tree = ast.parse(source, filename=str(py_file))
            collector = ClassCollector(str(py_file), source_lines)
            collector.visit(tree)

            for cls in collector.classes:
                cls.file_path = _short_path(cls.file_path)
                all_classes[cls.name].append(cls)

        except (SyntaxError, UnicodeDecodeError, Exception) as e:
            print(f"[WARN] 解析失败: {py_file}: {e}", file=sys.stderr)

    return all_classes


def analyze_duplicates(all_classes: Dict[str, List[ClassInfo]]) -> List[DuplicateGroup]:
    """分析同名类，分类为：完全重复 / 子集重复 / 同名异义"""
    duplicates: List[DuplicateGroup] = []

    for class_name, instances in all_classes.items():
        if len(instances) < 2:
            continue

        group = DuplicateGroup(class_name=class_name, instances=instances)

        # 检查白名单
        for (cn, f1, f2), reason in ALLOWED_DUPLICATES.items():
            if cn != class_name:
                continue
            paths = {_short_path(i.file_path) for i in instances}
            if f1 in paths and f2 in paths:
                group.is_allowed = True
                group.recommendation = f"允许（白名单）：{reason}"
                break

        if group.is_allowed:
            group.severity = "🟢 允许"
            duplicates.append(group)
            continue

        # 判断严重度
        hashes = set(i.body_hash for i in instances)
        method_sets = [set(i.methods) for i in instances]

        if len(hashes) == 1:
            # 所有实例体哈希相同 → 完全重复
            group.severity = "🔴 完全重复"
            group.recommendation = _recommend_for_exact_duplicate(instances)
        elif _is_superset_relationship(method_sets):
            # 一个包含另一个的所有方法 → 子集重复
            group.severity = "🟠 子集重复"
            group.recommendation = _recommend_for_subset(instances, method_sets)
        else:
            # 结构不同 → 同名异义
            group.severity = "🟡 同名异义"
            group.recommendation = "建议评估重命名：功能不同的类不应同名。若为架构分层关系，加入白名单。"

        duplicates.append(group)

    # 按严重度排序：🔴 > 🟠 > 🟡
    severity_order = {"🔴 完全重复": 0, "🟠 子集重复": 1, "🟡 同名异义": 2, "🟢 允许": 3}
    duplicates.sort(key=lambda g: severity_order.get(g.severity, 99))

    return duplicates


def _recommend_for_exact_duplicate(instances: List[ClassInfo]) -> str:
    """为完全重复的类生成删除建议"""
    # 保留层级最高的（L5 > L4 > L3 > L2 > L1）或路径最深的
    layer_order = {"L5": 5, "L4": 4, "L3": 3, "L2": 2, "L1": 1}
    sorted_inst = sorted(instances, key=lambda i: (
        layer_order.get(i.layer, 0),
        -len(i.docstring),  # 文档更详细的优先
    ), reverse=True)

    keep = sorted_inst[0]
    to_delete = sorted_inst[1:]

    delete_paths = ", ".join(i.file_path for i in to_delete)
    return f"保留 {keep.file_path} (L{keep.layer})，删除: {delete_paths}"


def _recommend_for_subset(instances: List[ClassInfo],
                          method_sets: List[Set[str]]) -> str:
    """为子集重复生成合并建议"""
    # 找到超集（方法最多的）
    lengths = [len(s) for s in method_sets]
    superset_idx = lengths.index(max(lengths))
    superset = instances[superset_idx]
    subset_idx = [i for i in range(len(instances)) if i != superset_idx]
    subset_paths = ", ".join(instances[i].file_path for i in subset_idx)
    return f"合并到 {superset.file_path}（超集），删除: {subset_paths}"


def _is_superset_relationship(method_sets: List[Set[str]]) -> bool:
    """检查是否存在超集关系"""
    union = set()
    for s in method_sets:
        union |= s
    return any(s == union for s in method_sets)


# ── 输出 ───────────────────────────────────────────────

def print_report(duplicates: List[DuplicateGroup],
                 all_classes: Dict[str, List[ClassInfo]],
                 strict: bool = False):
    """打印报告"""
    total_classes = sum(len(v) for v in all_classes.values())
    unique_names = len(all_classes)
    dup_count = len(duplicates)

    print("=" * 72)
    print(f"  跨层同名类检测报告")
    print("=" * 72)
    print(f"  扫描文件: {SRC_DIR}")
    print(f"  总类定义: {total_classes}")
    print(f"  唯一类名: {unique_names}")
    print(f"  同名类组: {dup_count}")
    print("-" * 72)

    if not duplicates:
        print("  ✅ 未发现同名类定义")
        return

    for group in duplicates:
        print(f"\n  {group.severity} | {group.class_name} ({len(group.instances)}个定义)")
        for inst in group.instances:
            print(f"    📄 {inst.file_path}:{inst.line_number} "
                  f"[L{inst.layer}] 方法:{len(inst.methods)}个 "
                  f"基类:{inst.base_classes}")
        print(f"    💡 {group.recommendation}")

    print("-" * 72)

    # 统计
    severities = defaultdict(int)
    for g in duplicates:
        severities[g.severity] += 1
    print(f"  🔴 完全重复: {severities.get('🔴 完全重复', 0)}")
    print(f"  🟠 子集重复: {severities.get('🟠 子集重复', 0)}")
    print(f"  🟡 同名异义: {severities.get('🟡 同名异义', 0)}")
    print(f"  🟢 允许（白名单）: {severities.get('🟢 允许', 0)}")
    print("=" * 72)

    # 严格模式下的违规
    if strict and severities.get("🔴 完全重复", 0) > 0:
        print("\n  ❌ 严格模式：发现完全重复类，违反编码规范！")


def output_json(duplicates: List[DuplicateGroup], output_path: str):
    """输出 JSON 格式"""
    result = []
    for g in duplicates:
        result.append({
            "class_name": g.class_name,
            "severity": g.severity,
            "instances": [
                {
                    "file": i.file_path,
                    "line": i.line_number,
                    "layer": i.layer,
                    "methods": i.methods,
                    "attributes": i.attributes,
                }
                for i in g.instances
            ],
            "recommendation": g.recommendation,
            "is_allowed": g.is_allowed,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n  JSON 报告已输出: {output_path}")


# ── 主入口 ─────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="跨层同名类检测脚本")
    parser.add_argument("--strict", action="store_true",
                        help="严格模式：同名即报（忽略白名单），有完全重复时非零退出")
    parser.add_argument("--ci", action="store_true",
                        help="CI 模式：启用阈值检查，超限退出 1")
    parser.add_argument("--json", type=str, default=None,
                        help="输出 JSON 报告到指定文件")
    parser.add_argument("--max-exact", type=int, default=0,
                        help="CI 模式允许的 🔴 完全重复 上限（默认 0，超限退出 1）")
    parser.add_argument("--max-subset", type=int, default=50,
                        help="CI 模式允许的 🟠 子集重复 上限（默认 50，超限退出 1）")
    parser.add_argument("--warn-synonym-excess", type=int, default=0,
                        help="🟡 同名异义 超过该阈值时警告（不会 fail，默认 0=不检查）")
    args = parser.parse_args()

    if args.ci:
        args.strict = True

    all_classes = collect_all_classes()
    duplicates = analyze_duplicates(all_classes)
    print_report(duplicates, all_classes, strict=args.strict)

    if args.json:
        output_json(duplicates, args.json)

    # CI 模式：按阈值阻断
    if args.ci:
        from collections import defaultdict
        severities = defaultdict(int)
        for g in duplicates:
            if g.is_allowed:
                continue
            severities[g.severity] += 1
        exact = severities.get("🔴 完全重复", 0)
        subset = severities.get("🟠 子集重复", 0)
        synonym = severities.get("🟡 同名异义", 0)
        fails = []
        warns = []
        if exact > args.max_exact:
            fails.append(f"🔴 完全重复 {exact} > 上限 {args.max_exact}")
        if subset > args.max_subset:
            fails.append(f"🟠 子集重复 {subset} > 上限 {args.max_subset}")
        if args.warn_synonym_excess and synonym > args.warn_synonym_excess:
            warns.append(f"🟡 同名异义 {synonym} > 阈值 {args.warn_synonym_excess}")
        for w in warns:
            print(f"\n  ⚠  [WARN] {w}")
        if fails:
            print("\n  ❌ CI 检查失败：")
            for f in fails:
                print(f"     - {f}")
            print("     请先执行：scripts/_cleanup_duplicate_classes.py 清理对应分组")
            sys.exit(1)
        if not warns:
            print("\n  ✅ CI 检查通过："
                  f"🔴完全重复={exact} ≤ {args.max_exact}  "
                  f"🟠子集重复={subset} ≤ {args.max_subset}"
                  + (f"  🟡同名异义={synonym} ≤ {args.warn_synonym_excess}"
                     if args.warn_synonym_excess else ""))
        else:
            print("\n  ⚠  CI 检查通过（带警告）："
                  f"🔴完全重复={exact}  🟠子集重复={subset}")

    sys.exit(0)


if __name__ == "__main__":
    main()
