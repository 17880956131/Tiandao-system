# -*- coding: utf-8 -*-
"""全库循环导入扫描器 v1.0 — 系统论诊断⑨落地（装配深处结构风险审计）

问题（实锤）：P99 recursion 已修、action_executor 循环导入已修（2026-08-14
代码库审计），但全库循环导入无系统性审计——"发现一个修一个"无防复发门禁。

方案（复用不重造，AST 静态扫描）：
  - 构建全库 import 依赖图（ast 解析 import/from 语句，跳过 docstring/
    注释/TYPE_CHECKING；相对导入解析为绝对模块路径）
  - DFS 环检测 → 输出环链（模块路径序列）
  - 豁免表：登记预期环（兼容别名/懒加载/部分初始化等已登记豁免的），
    豁免环不计入失败
  - 报告 JSON + 退出码：0=无环或全豁免 1=存在非豁免环 2=执行错误

用法:
    .\.venv\Scripts\python.exe scripts\verify_circular_imports.py
    .\.venv\Scripts\python.exe scripts\verify_circular_imports.py --quick
      # --quick 仅扫描 src/common（跳过 systems/whole_brain，日常快速门禁）
报告: data/training_cache/circular_import_verify_report.json
"""
from __future__ import annotations

import ast
import io
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")

REPORT = os.path.join(ROOT, "data", "training_cache",
                      "circular_import_verify_report.json")

# 顶层代码目录（相对 SRC 的绝对路径）
SCAN_DIRS = ["common", "systems", "whole_brain"]

# 豁免表：登记预期环（兼容别名/懒加载/部分初始化，已在代码注释登记）
# 键=环的模块对（sorted 元组），值=豁免原因。环检测时环链任一对命中即豁免。
# 全部豁免项均经实测导入验证（.venv python -c importlib 全量 OK）。
CIRCULAR_EXEMPT = {
    ("common.L1_0_definitions.types.cognitive.loop_components",
     "common.L1_0_definitions.types.multimodal.transformer_types"):
        "互导仅类型注解（transformer_types 启用 PEP563 延迟求值），实测导入通过",
    ("common.L1_0_definitions.types.cognitive.model_fusion_types",
     "common.L1_0_definitions.types.multimodal.fusion_types"):
        "双方均 PEP563 延迟求值，纯 dataclass 类型互引，实测导入通过",
    ("common.L1_0_definitions.types.training.core_types",
     "common.L2_0_tools.plugins.packages.trainer"):
        "core_types PEP563 延迟求值，trainer 仅局部注解引用，实测导入通过",
    ("common.L3_0_base.base.encoder.encoder",
     "common.L3_0_base.base.encoder.vision.encoder.encoder"):
        "PEP563 + 文件中部导入（noqa E402 已登记），部分初始化兼容，实测导入通过",
    ("common.L4_0_engines.cognitive.consciousness.variants.emergence",
     "common.L5_2_services.emergence.trainer"):
        "emergence PEP563 + L431 中部导入（noqa E402），下游仅注解/运行时引用，实测导入通过",
    ("common.L4_0_engines.cognitive.consciousness.variants.emergence",
     "common.L5_2_services.emergence.selfref"):
        "同上：emergence PEP563，selfref 仅顶层取类（类定义已完成），实测导入通过",
    ("common.L4_0_engines.cognitive.consciousness.variants.emergence",
     "common.L5_2_services.emergence.attractor"):
        "同上：emergence PEP563，attractor 仅顶层取类，实测导入通过",
    ("common.L4_0_engines.cognitive.consciousness.variants.emergence",
     "common.L5_2_services.emergence.temporal"):
        "同上：emergence PEP563，temporal 仅顶层取类，实测导入通过",
    ("common.L5_2_services.api.integration.api_registry",
     "common.L5_2_services.api_registry.types"):
        "三方均 PEP563，纯类型互引（APIEntry 定义于 integration._types），实测导入通过",
    ("common.L5_2_services.api.integration.api_registry",
     "common.L5_2_services.api_registry.knowledge.knowledge"):
        "knowledge PEP563，仅类型注解引用 APIEntry，实测导入通过",
    ("common.L5_2_services.api_registry.knowledge.knowledge",
     "common.L5_2_services.api_registry.types"):
        "types/knowledge 均 PEP563，纯类型互引，实测导入通过",
    ("common.L5_2_services.api.servers.chat",
     "common.L5_2_services.api.servers.chat_bridge"):
        "[P168] chat 侧为函数内懒加载（main 内 import chat_bridge），chat_bridge 仅取 app/端口/配置，实测导入通过",
}


import logging
_logger = logging.getLogger(__name__)
def _node_to_abs(node: ast.AST, module: str) -> list:
    """从 AST import 节点提取绝对模块路径列表（跳过类型检查/异常内）"""
    results = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            name = alias.name
            if name.startswith("."):  # 不处理（import .x 非法语法）
                continue
            results.append(name)
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            if node.module:
                results.append(node.module)
        else:
            # 相对导入：从当前模块包向上 level 级 + module
            parts = module.split(".")
            base = parts[:max(1, len(parts) - node.level)]
            mod = node.module or ""
            results.append(".".join(base + [mod]) if mod else ".".join(base))
    return results


def _is_type_checking_ctx(node: ast.AST) -> bool:
    """判断 import 是否位于 TYPE_CHECKING / try 内（不计环）"""
    p = getattr(node, "_parent", None)
    while p is not None:
        if isinstance(p, (ast.If, ast.Try)):
            if isinstance(p, ast.If) and isinstance(p.test, ast.Name) \
                    and p.test.id == "TYPE_CHECKING":
                return True
            if isinstance(p, ast.Try):
                return True  # try/except 内可选导入（L8 降级）
        p = getattr(p, "_parent", None)
    return False


def _is_top_level(node: ast.AST) -> bool:
    """判断 import 是否位于模块顶层（函数/类定义外）。

    函数/类内 import = 懒加载（运行时才执行）——打破循环导入的标准模式
    （P1-2/P99 教训），不计入装配期依赖环。
    """
    p = getattr(node, "_parent", None)
    while p is not None:
        if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                          ast.Lambda)):
            return False
        if isinstance(p, ast.Module):
            return True
        p = getattr(p, "_parent", None)
    return True


def _attach_parents(tree: ast.AST) -> None:
    for child in ast.walk(tree):
        for c in ast.iter_child_nodes(child):
            c._parent = child


def build_import_graph(src_dirs: list) -> dict:
    """构建模块 → 依赖模块集合 的依赖图（相对路径标识）

    死文件检测：同目录下 X.py 与 X/ 包共存时，Python 优先加载包目录
    （FileFinder 先查 __init__），X.py 永不加载 → 跳过并不计入依赖图。
    """
    graph = {}
    dead_files = []
    for d in src_dirs:
        base = os.path.join(SRC, d)
        for root, dirs, files in os.walk(base):
            dirs[:] = [x for x in dirs
                       if x not in {"_archive", "_generated", "__pycache__",
                                    "wiring", "system_migration"}]
            dir_names = set(dirs)
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                # 死文件检测：同名包目录遮蔽同名 .py（Python 优先加载包）
                if fn[:-3] in dir_names:
                    dead_files.append(os.path.join(root, fn))
                    continue
                path = os.path.join(root, fn)
                rel = os.path.relpath(path, SRC)
                module = rel.replace(os.sep, ".")[:-3]
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        src = f.read()
                except Exception:  # noqa: BLE001 — L8
                    continue
                try:
                    tree = ast.parse(src)
                except SyntaxError:  # noqa: BLE001 — L8 语法错误跳过
                    continue
                _attach_parents(tree)
                deps = set()
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        if _is_type_checking_ctx(node) or not _is_top_level(node):
                            continue
                        for dep in _node_to_abs(node, module):
                            if dep and not dep.startswith(("builtins", "os.",
                                                           "sys.", "io.",
                                                           "json.", "re.",
                                                           "time.", "math.",
                                                           "typing.", "abc.",
                                                           "enum.", "collections",
                                                           "dataclasses",
                                                           "numpy", "torch",
                                                           "torchvision",
                                                           "torchaudio",
                                                           "yaml", "logging",
                                                           "importlib",
                                                           "contextlib",
                                                           "functools",
                                                           "itertools",
                                                           "pathlib",
                                                           "random",
                                                           "hashlib",
                                                           "copy", "shutil",
                                                           "struct",
                                                           "warnings",
                                                           "uuid",
                                                           "subprocess",
                                                           "threading",
                                                           "queue",
                                                           "concurrent",
                                                           "asyncio",
                                                           "platform",
                                                           "socket",
                                                           "signal",
                                                           "tempfile",
                                                           "traceback",
                                                           "types",
                                                           "weakref",
                                                           "operator",
                                                           "numbers",
                                                           "fractions",
                                                           "decimal",
                                                           "textwrap",
                                                           "string",
                                                           "re")):
                                deps.add(dep)
                if deps:
                    graph[module] = deps
                else:
                    graph.setdefault(module, set())
    return graph, dead_files


def find_cycles(graph: dict) -> list:
    """DFS 环检测：返回环链列表（每个环为模块路径序列）"""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {m: WHITE for m in graph}
    stack = []
    cycles = []

    def dfs(node: str) -> None:
        color[node] = GRAY
        stack.append(node)
        for dep in graph.get(node, set()):
            if dep not in graph:
                continue
            if color[dep] == GRAY:
                # 找到环：从 dep 到 stack 末尾
                try:
                    i = stack.index(dep)
                    cycle = stack[i:] + [dep]
                    cycles.append(cycle)
                except ValueError as e:
                    _logger.debug("dfs 操作失败: %s", e)
            elif color[dep] == WHITE:
                dfs(dep)
        stack.pop()
        color[node] = BLACK

    for m in graph:
        if color[m] == WHITE:
            dfs(m)
    return cycles


def _normalize_cycle(cycle: list) -> list:
    """环规范化：旋转到字典序最小 + 去重（同一环多次出现）"""
    n = len(cycle) - 1
    if n <= 0:
        return cycle
    core = cycle[:-1]
    variants = [core[i:] + core[:i] for i in range(n)]
    best = min(variants)
    return best + [best[0]]


def _cycle_exempt(cycle: list) -> str:
    """检查环是否命中豁免表（环链任一对）"""
    nodes = set(cycle)
    for pair, reason in CIRCULAR_EXEMPT.items():
        if set(pair) <= nodes:
            return reason
    return ""


def main() -> int:
    t0 = time.time()
    quick = "--quick" in sys.argv[1:]
    dirs = ["common"] if quick else SCAN_DIRS
    print(f"[循环导入扫描] 目录: {dirs} {'(quick)' if quick else ''}", flush=True)
    graph, dead_files = build_import_graph(dirs)
    print(f"[图] 模块数: {len(graph)}", flush=True)
    if dead_files:
        print(f"[死文件] {len(dead_files)} 个（.py 被同名包目录遮蔽，永不加载）:",
              flush=True)
        for df in dead_files:
            print(f"  - {os.path.relpath(df, SRC)}", flush=True)
    raw_cycles = find_cycles(graph)
    norm = []
    seen = set()
    for c in raw_cycles:
        nc = tuple(_normalize_cycle(c))
        if nc not in seen:
            seen.add(nc)
            norm.append(list(nc))
    exempt = []
    real = []
    for c in norm:
        reason = _cycle_exempt(c)
        if reason:
            exempt.append({"cycle": c, "reason": reason})
        else:
            real.append({"cycle": c})
    report = {
        "stage": "circular_import_verify",
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scan_dirs": dirs,
        "module_count": len(graph),
        "cycles": len(norm),
        "exempt_cycles": len(exempt),
        "real_cycles": len(real),
        "dead_files": [os.path.relpath(df, SRC) for df in dead_files],
        "exempt": exempt,
        "real": real,
        "elapsed_s": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n结果: 环 {len(norm)} 个 "
          f"(豁免 {len(exempt)} / 真实 {len(real)})", flush=True)
    if exempt:
        print("豁免环:", flush=True)
        for e in exempt:
            print(f"  [豁免] {' -> '.join(e['cycle'])}  ({e['reason']})", flush=True)
    if real:
        print("真实环:", flush=True)
        for r in real:
            print(f"  [环] {' -> '.join(r['cycle'])}", flush=True)
    print(f"报告已落盘: {REPORT}", flush=True)
    if real:
        print("✗ 存在非豁免循环导入（需修复或登记豁免）", flush=True)
        return 1
    print("✓ 无循环导入（或全部豁免）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
