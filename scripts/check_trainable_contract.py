"""TrainableComponent 契约静态校验脚本（防复发门禁 2）

用途：
    在不导入 torch、不实例化任何对象的前提下，静态校验"可训练组件"是否遵守
    TrainableComponent 统一训练契约，避免组件在训练时才静默失败。

    运行时契约见：
      - common.L1_0_definitions.trainer_types.TrainableComponent（4 方法 Protocol）
      - common.L3_0_base.base.trainer.trainable_component.is_trainable_component()
      - common.L3_0_base.base.trainer.trainable_component.assert_no_standalone_trainer()

三项静态检查：
    C-A 协议签名漂移：train_step 签名中出现 optimizer/opt 参数。
                      （协议为 train_step(batch, global_step)，组件不得持有优化器）
    C-B 回传越权    ：train_step 函数体内调用 .backward()。
                      （反向传播必须由 WholeBrainTrainingEngine 统一执行）
    C-C 声明即契约  ：显式声明为可训练组件的类（继承 BaseTrainableComponent 或
                      类属性 _tiandao_meta 含 trainable: True），必须可证明地提供
                      Protocol 的 4 个方法；仅在"所有基类均可解析"时判定缺失，避免误报。

设计原则（追加式约束，不改动现有功能）：
    - 历史存量违规以"基线快照"冻结（仅告警不阻断）；只有"新增"违规才阻断。
      基线快照见 scripts/trainable_contract_baseline.json。
    - 仅扫描 src/，跳过 .venv/__pycache__/过期硬编码 等非源码目录。
    - 无法解析的基类（外部库 / 条件表达式基类）一律视为"不能证明缺失"，不报错。

执行：
    python scripts/check_trainable_contract.py
    python scripts/check_trainable_contract.py --ci
    python scripts/check_trainable_contract.py --update-baseline   # 冻结当前存量
    python scripts/check_trainable_contract.py --report-json data/tmp/trainable_contract.json

参考：
    - .trae/rules/project_rules.md
    - docs/validation/P0-2_新组件设计与验证防错规范.md
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCAN_ROOT = PROJECT_ROOT / "src"

BASELINE_FILE = PROJECT_ROOT / "scripts" / "trainable_contract_baseline.json"

# TrainableComponent Protocol 的 4 个必需方法
PROTOCOL_METHODS = (
    "get_trainable_params",
    "get_component_name",
    "train_step",
    "get_default_train_config",
)

# BaseTrainableComponent 已提供具体实现的协议方法（子类无需重复定义）
BASE_SUPPLIED_METHODS = {"get_trainable_params", "get_default_train_config"}

# 显式声明"可训练组件"的基类名
BASE_CLASS_NAMES = {"BaseTrainableComponent"}

# 协议之外的优化器参数名（出现即视为签名漂移）
OPTIMIZER_PARAM_NAMES = {"optimizer", "opt"}

# 已知的"空基类"：不提供任何协议方法，且可直接判定为已解析
KNOWN_BARE_BASES = {
    "object",
    "ABC",
    "ABCMeta",
    "Module",
    "Protocol",
    "Generic",
    "Mapping",
    "MutableMapping",
    "dict",
    "list",
}

SKIP_PARTS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "过期硬编码",
    "backups",
    "site-packages",
}


@dataclass
class ClassInfo:
    name: str
    rel: str
    lineno: int
    bases: list[str | None]
    methods: set[str] = field(default_factory=set)
    meta_trainable: bool = False


def _base_name(node: ast.AST) -> str | None:
    """提取基类简单名；非 Name/Attribute/Subscript(Name) 形式返回 None（视为不可解析）"""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        return node.value.id
    return None


def _meta_trainable(node: ast.ClassDef) -> bool:
    """判断类体 _tiandao_meta 中是否含 trainable: True"""
    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
            value = stmt.value
        else:
            continue
        if not any(
            isinstance(t, ast.Name) and t.id == "_tiandao_meta" for t in targets
        ):
            continue
        if not isinstance(value, ast.Dict):
            continue
        for key, val in zip(value.keys, value.values):
            if isinstance(key, ast.Constant) and key.value == "trainable":
                if isinstance(val, ast.Constant) and val.value is True:
                    return True
    return False


def _iter_py_files():
    for path in SCAN_ROOT.rglob("*.py"):
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        yield path


def _check_function(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    scope: str | None,
    rel: str,
    issues: list[tuple[str, str]],
) -> None:
    """C-A / C-B：检查单个函数定义（仅针对 train_step）"""
    if func.name != "train_step":
        return
    scope_name = scope or "<module>"

    args = func.args
    all_args = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    if args.vararg is not None:
        all_args.append(args.vararg)
    if args.kwarg is not None:
        all_args.append(args.kwarg)
    for arg in all_args:
        if arg.arg in OPTIMIZER_PARAM_NAMES:
            issues.append(
                (
                    f"{rel}::{scope_name}::train_step::optimizer",
                    f"[CONTRACT] {rel}:{func.lineno}: {scope_name}.train_step 含 "
                    f"'{arg.arg}' 参数（协议签名为 (batch, global_step)，"
                    "组件不得持有优化器）",
                )
            )

    for sub in ast.walk(func):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "backward"
        ):
            issues.append(
                (
                    f"{rel}::{scope_name}::train_step::backward",
                    f"[CONTRACT] {rel}:{sub.lineno}: {scope_name}.train_step 调用了 "
                    ".backward()（反向传播须由 WholeBrainTrainingEngine 统一执行）",
                )
            )


def _scan(
    node: ast.AST,
    scope: str | None,
    rel: str,
    registry: dict[str, list[ClassInfo]],
    issues: list[tuple[str, str]],
) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            info = ClassInfo(
                name=child.name,
                rel=rel,
                lineno=child.lineno,
                bases=[_base_name(b) for b in child.bases],
                meta_trainable=_meta_trainable(child),
            )
            for sub in child.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info.methods.add(sub.name)
            registry.setdefault(child.name, []).append(info)
            _scan(child, child.name, rel, registry, issues)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_function(child, scope, rel, issues)
            _scan(child, scope, rel, registry, issues)
        else:
            _scan(child, scope, rel, registry, issues)


def collect() -> tuple[list[tuple[str, str]], dict[str, list[ClassInfo]]]:
    """返回 (C-A/C-B 违规候选, 类注册表)"""
    issues: list[tuple[str, str]] = []
    registry: dict[str, list[ClassInfo]] = {}
    for path in _iter_py_files():
        try:
            source = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(source, filename=str(path))
        except (OSError, SyntaxError, ValueError):
            continue
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        _scan(tree, None, rel, registry, issues)
    return issues, registry


def _resolve_methods(
    name: str,
    registry: dict[str, list[ClassInfo]],
    memo: dict[str, tuple[set[str], bool]],
    visiting: set[str],
) -> tuple[set[str], bool]:
    """解析类的可用方法集合，返回 (方法集合, 是否存在未解析基类)"""
    if name in memo:
        return memo[name]
    if name in BASE_CLASS_NAMES:
        result = (set(BASE_SUPPLIED_METHODS), False)
        memo[name] = result
        return result

    infos = registry.get(name)
    if infos is None:
        if name in KNOWN_BARE_BASES:
            result = (set(), False)
        else:
            result = (set(), True)
        memo[name] = result
        return result
    if name in visiting:
        return set(), True

    visiting.add(name)
    methods: set[str] = set()
    unresolved = False
    for info in infos:
        methods |= info.methods
        for base in info.bases:
            if base is None:
                unresolved = True
                continue
            sub_methods, sub_unresolved = _resolve_methods(
                base, registry, memo, visiting
            )
            methods |= sub_methods
            unresolved = unresolved or sub_unresolved
    visiting.discard(name)

    result = (methods, unresolved)
    memo[name] = result
    return result


def collect_contract_violations(
    registry: dict[str, list[ClassInfo]],
) -> list[tuple[str, str]]:
    """C-C：声明为可训练组件的类必须可证明地提供 4 个协议方法"""
    issues: list[tuple[str, str]] = []
    memo: dict[str, tuple[set[str], bool]] = {}
    for name, infos in registry.items():
        for info in infos:
            inherits_base = any(b in BASE_CLASS_NAMES for b in info.bases if b)
            if not (info.meta_trainable or inherits_base):
                continue

            available = set(info.methods)
            unresolved = False
            for base in info.bases:
                if base is None:
                    unresolved = True
                    continue
                sub_methods, sub_unresolved = _resolve_methods(
                    base, registry, memo, set()
                )
                available |= sub_methods
                unresolved = unresolved or sub_unresolved

            if unresolved:
                continue

            missing = [m for m in PROTOCOL_METHODS if m not in available]
            if missing:
                issues.append(
                    (
                        f"{info.rel}::{name}::missing::{','.join(missing)}",
                        f"[CONTRACT] {info.rel}:{info.lineno}: 类 {name} 声明为可训练"
                        f"组件，但缺少协议方法 {missing}"
                        "（TrainableComponent 4 方法契约）",
                    )
                )
    return issues


def load_baseline() -> set[str]:
    if BASELINE_FILE.exists():
        try:
            data = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return set()
        return set(data.get("violations", []))
    return set()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TrainableComponent 契约静态校验（防复发门禁 2）"
    )
    parser.add_argument("--ci", action="store_true", help="CI 模式：基线告警也视为失败")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="将当前全部存量违规写入基线快照（存量治理用）",
    )
    parser.add_argument(
        "--report-json", metavar="PATH", default=None, help="将结果写入 JSON 报告"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Tiandao TrainableComponent Contract Gate (门禁 2)")
    print("=" * 70)

    signature_issues, registry = collect()
    contract_issues = collect_contract_violations(registry)
    items = signature_issues + contract_issues

    if args.update_baseline:
        payload = {
            "_comment": "存量为防复发门禁 2 冻结的基线；仅『新增』违规会阻断。",
            "violations": sorted({key for key, _ in items}),
        }
        BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n[BASELINE] 已写入 {BASELINE_FILE.name}：{len(payload['violations'])} 条")
        return 0

    baseline = load_baseline()
    violations = [msg for key, msg in items if key not in baseline]
    warnings = [msg for key, msg in items if key in baseline]

    if violations:
        print(f"\n[X] 契约违规: {len(violations)} 条")
        for item in violations[:50]:
            print(f"  {item}")
        if len(violations) > 50:
            print(f"  ... 其余 {len(violations) - 50} 条省略")
    else:
        print("\n[OK] 契约违规")

    if warnings:
        print(f"  [!] 基线遗留 {len(warnings)} 条（不阻断）：")
        for item in warnings[:20]:
            print(f"      {item}")
        if len(warnings) > 20:
            print(f"      ... 其余 {len(warnings) - 20} 条省略")

    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"violations": violations, "warnings": warnings},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\n" + "=" * 70)
    if violations:
        print(
            f"[FAIL] 发现 {len(violations)} 条新增契约违规。"
            "参见 .trae/rules/project_rules.md 与 "
            "docs/validation/P0-2_新组件设计与验证防错规范.md"
        )
        return 1
    if args.ci and warnings:
        print(
            f"[FAIL] 严格模式（--ci）：基线遗留 {len(warnings)} 条告警视为失败。"
            "如为存量治理阶段，请勿使用 --ci。"
        )
        return 1
    print(f"[PASS] 无新增契约违规（基线遗留 {len(warnings)} 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
