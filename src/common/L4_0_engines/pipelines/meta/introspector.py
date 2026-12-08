# -*- coding: utf-8 -*-
"""天道代码自省 — 增量索引 + 优化建议 + 完整管线

组合 AST 提取、符号解析、增量索引和自优化建议，提供一站式代码自省入口。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import os
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from common.L1_0_definitions.types.code.introspector.types import (
    NodeKind, PythonExtractor,
)
from common.L2_0_tools.engines_toolkit.introspector.ast import CodeIntrospector
from common.L2_0_tools.engines_toolkit.introspector.resolver import SymbolResolver
from common.L4_1_models.cognitive.engine.graph import GraphEngine, GraphNode
import logging
_logger = logging.getLogger(__name__)



class IncrementalIndexer(BaseModule):
    """增量索引 — CodeGraph size+mtime 预过滤 + hash 确认"""

    def __init__(self, introspector: CodeIntrospector,
                 graph: GraphEngine = None):
        self.introspector = introspector
        self.graph = graph or introspector.graph
        self._file_records: Dict[str, dict] = {}

    def scan_directory(self, root_dir: str = None,
                       extensions: tuple = (".py",),
                       ignore_dirs: set = None) -> List[str]:
        """扫描目录获取文件列表 — CodeGraph scanDirectoryAsync"""
        root_dir = root_dir or os.getcwd()
        ignore_dirs = ignore_dirs or PythonExtractor.IGNORE_DIRS
        files = []

        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [d for d in dirnames
                          if d not in ignore_dirs and not d.startswith(".")]

            for fname in filenames:
                if fname.endswith(extensions) and fname not in PythonExtractor.IGNORE_FILES:
                    full_path = os.path.join(dirpath, fname)
                    files.append(full_path)

        return files

    def incremental_index(self, root_dir: str = None) -> dict:
        """增量索引 — CodeGraph sync: size+mtime预过滤 + hash确认"""
        root_dir = root_dir or os.getcwd()
        current_files = self.scan_directory(root_dir)
        stats = {"new": 0, "changed": 0, "skipped": 0, "deleted": 0,
                 "total_nodes": 0, "total_edges": 0}

        current_set = set(current_files)
        known_set = set(self._file_records.keys())

        for path in known_set - current_set:
            self._file_records.pop(path, None)
            stats["deleted"] += 1

        for path in current_files:
            try:
                file_stat = os.stat(path)
                size = file_stat.st_size
                mtime = file_stat.st_mtime
            except OSError as e:
                _logger.warning("incremental_index 执行失败: %s", e)
                continue

            prev = self._file_records.get(path, {})

            if prev.get("size") == size and abs(prev.get("mtime", 0) - mtime) < 0.001:
                stats["skipped"] += 1
                continue

            try:
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    source = f.read()
                file_hash = hashlib.sha256(source.encode()).hexdigest()[:16]
            except Exception as e:
                _logger.warning("incremental_index 执行失败: %s", e)
                continue

            if prev.get("hash") == file_hash:
                self._file_records[path] = {"size": size, "mtime": mtime,
                                            "hash": file_hash}
                stats["skipped"] += 1
                continue

            is_new = path not in known_set
            n, e = self.introspector.index_file(path, source)
            self._file_records[path] = {"size": size, "mtime": mtime,
                                        "hash": file_hash}
            if is_new:
                stats["new"] += 1
            else:
                stats["changed"] += 1
            stats["total_nodes"] += n
            stats["total_edges"] += e

        return stats

    def full_index(self, root_dir: str = None) -> dict:
        """全量索引 → 覆盖所有文件"""
        root_dir = root_dir or os.getcwd()
        files = self.scan_directory(root_dir)
        stats = {"files": len(files), "nodes": 0, "edges": 0, "errors": 0}

        for path in files:
            try:
                n, e = self.introspector.index_file(path)
                stats["nodes"] += n
                stats["edges"] += e
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    source = f.read()
                stat = os.stat(path)
                self._file_records[path] = {
                    "size": stat.st_size, "mtime": stat.st_mtime,
                    "hash": hashlib.sha256(source.encode()).hexdigest()[:16],
                }
            except Exception as e:
                _logger.warning("full_index 执行失败: %s", e)
                stats["errors"] += 1

        return stats


class SelfOptimizationAdvisor(BaseModule):
    """基于代码符号图给出自优化建议

    检测:
      1. 高扇出函数 (过多出边 → 耦合过重)
      2. 循环依赖 (DFS 检测)
      3. 死代码 (无入边未导出)
      4. 过长文件 (节点数过多)
      5. 重复功能 (相似名称/参数的不同实现)
    """

    def __init__(self, graph: GraphEngine):
        self.graph = graph
        self._suggestions: List[dict] = []

    def analyze(self) -> List[dict]:
        """运行全部分析 → 返回优化建议列表"""
        self._suggestions.clear()

        self._check_high_fanout()
        self._check_cycles()
        self._check_dead_code()
        self._check_large_modules()
        self._check_duplication()

        return sorted(self._suggestions, key=lambda s: s.get("priority", 5))

    def _check_high_fanout(self):
        """高扇出检测 — CodeGraph getNodeMetrics"""
        for nid, node in self.graph.nodes.items():
            if node.kind in (NodeKind.FUNCTION.value, NodeKind.METHOD.value):
                if node.outdegree > 15:
                    self._suggestions.append({
                        "type": "high_fanout",
                        "priority": 2,
                        "node": node.name,
                        "node_id": nid,
                        "outdegree": node.outdegree,
                        "suggestion": f"'{node.name}' 调用 {node.outdegree} 个符号, "
                                      f"建议拆分为更小的函数或引入门面模式",
                        "action": "refactor_large_function",
                    })

        for nid, node in self.graph.nodes.items():
            if node.kind == NodeKind.CLASS.value:
                if node.outdegree > 30:
                    self._suggestions.append({
                        "type": "high_fanout_class",
                        "priority": 2,
                        "node": node.name,
                        "outdegree": node.outdegree,
                        "suggestion": f"类 '{node.name}' 有 {node.outdegree} 个依赖, "
                                      f"建议检查单一职责",
                    })

    def _check_cycles(self):
        """循环依赖检测 — CodeGraph findCircularDependencies"""
        cycles = self.graph.detect_cycles(max_cycle_len=8)
        for cycle in cycles:
            if len(cycle) > 1:
                names = [self.graph.nodes.get(n, GraphNode(id=n, kind="", name=n)).name
                        for n in cycle]
                self._suggestions.append({
                    "type": "circular_dependency",
                    "priority": 1,
                    "cycle": " → ".join(names),
                    "length": len(cycle),
                    "suggestion": f"检测到循环依赖: {' → '.join(names[:4])}... "
                                  f"建议打破循环",
                    "action": "break_cycle",
                })

    def _check_dead_code(self):
        """死代码检测 — CodeGraph findDeadCode"""
        dead = self.graph.detect_dead_nodes()
        for d in dead[:20]:
            if d.get("reason") == "完全孤立":
                self._suggestions.append({
                    "type": "dead_code",
                    "priority": 3,
                    "node": d["name"],
                    "kind": d["kind"],
                    "suggestion": f"'{d['name']}' (kind={d['kind']}) 完全孤立无引用, "
                                  f"可能为死代码",
                    "action": "review_or_remove",
                })

    def _check_large_modules(self):
        """大文件检测"""
        file_nodes = defaultdict(list)
        for nid, node in self.graph.nodes.items():
            f = node.attributes.get("file", "")
            if f:
                file_nodes[f].append(nid)

        for fpath, nids in file_nodes.items():
            if len(nids) > 100:
                fname = os.path.basename(fpath)
                self._suggestions.append({
                    "type": "large_file",
                    "priority": 4,
                    "file": fname,
                    "node_count": len(nids),
                    "suggestion": f"'{fname}' 包含 {len(nids)} 个符号节点, "
                                  f"建议拆分",
                })

    def _check_duplication(self):
        """重复检测: 相似名称 + 相似参数"""
        seen = {}
        for nid, node in self.graph.nodes.items():
            if node.kind in (NodeKind.FUNCTION.value, NodeKind.METHOD.value):
                params = tuple(node.attributes.get("params", []))
                key = (node.name.lower(), params[:5])
                if key in seen:
                    other = seen[key]
                    if nid != other:
                        self._suggestions.append({
                            "type": "possible_duplication",
                            "priority": 5,
                            "node_a": node.name,
                            "node_b": self.graph.nodes[other].name,
                            "params": list(key[1][:3]),
                            "suggestion": f"'{node.name}' 看起来与 '{self.graph.nodes[other].name}' "
                                          f"功能重复 (同名+同参)",
                        })
                else:
                    seen[key] = nid

    @property
    def report(self) -> str:
        lines = ["=== 代码自优化报告 ===", ""]
        if not self._suggestions:
            lines.append("未发现优化建议 ✓")
            return "\n".join(lines)

        counts = defaultdict(int)
        for s in self._suggestions:
            counts[s["type"]] += 1

        lines.append(f"共 {len(self._suggestions)} 条建议:")
        for t, c in sorted(counts.items()):
            lines.append(f"  [{t}] x{c}")

        lines.append("")
        for i, s in enumerate(self._suggestions[:15], 1):
            lines.append(f"{i}. [P{s.get('priority', '?')}] {s['suggestion']}")

        return "\n".join(lines)


class WholeBrainSelfIndexer(BaseModule):
    """天道代码自索引完整管线

    流程:
      1. IncrementalIndexer.scan → 增量索引
      2. CodeIntrospector → Python AST → GraphEngine
      3. SymbolResolver → 延迟引用解析
      4. SelfOptimizationAdvisor → 优化建议

    返回: 图引擎 + 优化报告
    """

    def __init__(self, root_dir: str = None):
        self.root_dir = root_dir or self._find_source_root()
        self.graph = GraphEngine(name="tiandao_self_index")
        self.introspector = CodeIntrospector(self.graph)
        self.indexer = IncrementalIndexer(self.introspector, self.graph)
        self.resolver = SymbolResolver(self.graph)
        self.advisor = SelfOptimizationAdvisor(self.graph)

    def _find_source_root(self) -> str:
        """查找天道项目根目录 (向上找 setup.py / pyproject.toml)"""
        current = Path(__file__).resolve()
        for _ in range(10):
            if (current / "src" / "tiandao").exists():
                return str(current)
            parent = current.parent
            if parent == current:
                break
            current = parent
        return os.getcwd()

    def index(self, incremental: bool = True) -> dict:
        """执行索引"""
        if incremental:
            return self.indexer.incremental_index(self.root_dir)
        else:
            return self.indexer.full_index(self.root_dir)

    def resolve(self) -> int:
        """解析未解析引用"""
        refs = self.introspector.unresolved_refs
        import_map = self.introspector._import_map
        resolved, total = self.resolver.resolve_all(refs, import_map)
        return resolved

    def analyze(self) -> List[dict]:
        return self.advisor.analyze()

    @property
    def report(self) -> str:
        lines = [
            "=" * 60,
            "  天道代码自省报告",
            "=" * 60,
            f"  GraphEngine: {self.graph}",
            f"  未解析引用: {len(self.introspector.unresolved_refs)} 条",
            f"  文件记录: {len(self.indexer._file_records)} 个",
            "",
            self.advisor.report,
        ]
        return "\n".join(lines)


_self_indexer: Optional[WholeBrainSelfIndexer] = None


def get_self_indexer() -> WholeBrainSelfIndexer:
    global _self_indexer
    if _self_indexer is None:
        _self_indexer = WholeBrainSelfIndexer()
    return _self_indexer


if __name__ == "__main__":
    import sys
    from common.L1_0_definitions.constants.path_constants import resolve

    print("=" * 60)
    print("  天道代码自省引擎 — CodeGraph 模式")
    print("=" * 60)

    root = str(Path(__file__).resolve())
    while root and not (Path(root) / "src" / "tiandao").exists():
        parent = str(Path(root).parent)
        if parent == root:
            root = os.getcwd()
            break
        root = parent

    tiandao_src = str(resolve('src_root', 'src')) + '/tiandao'
    print(f"  索引目录: {tiandao_src}")

    si = WholeBrainSelfIndexer(root)
    si.root_dir = tiandao_src

    stats = si.index(incremental=False)
    print(f"  全量索引: {stats['files']} 文件, "
          f"{stats['nodes']} 节点, {stats['edges']} 边, "
          f"{stats['errors']} 错误")

    resolved = si.resolve()
    print(f"  符号解析: {resolved} 个引用已解析 "
          f"(共 {len(si.introspector.unresolved_refs)} 未解析)")

    metrics = si.graph.get_metrics()
    print(f"  图度量: {metrics['node_count']} 节点, {metrics['edge_count']} 边")
    print(f"  节点种类: {metrics['kind_distribution']}")
    print(f"  边种类: {metrics['edge_kind_distribution']}")

    suggestions = si.analyze()
    print(f"\n  优化建议: {len(suggestions)} 条")
    for s in suggestions[:5]:
        print(f"    [P{s['priority']}] {s['type']}: {s['suggestion'][:80]}...")

    bfs = si.graph.bfs(list(si.graph.nodes.keys())[0], max_depth=2, max_nodes=10)
    print(f"\n  BFS 遍历: {len(bfs)} 个可达节点")

    pr = si.graph.pagerank(iterations=15)
    top3 = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:3]
    parts = []
    for nid, s in top3:
        short = nid.split("::")[-1]
        parts.append(f"{short}:{s:.3f}")
    print(f"  PageRank Top3: {' | '.join(parts)}")

    print(f"\n{si.report}")

TiandaoSelfIndexer = WholeBrainSelfIndexer  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainSelfIndexer）
