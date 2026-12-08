#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_symbol_graph.py — 符号级调用图构建工具（P589 / codegraph 落地）

目标：扫描项目 src/ 下 Python 代码，构建符号级（qualified_name =
``module.path::ClassName::method_name`` 粒度）调用图，落 SQLite，
提供 blast-radius 查询（改某符号前先看谁依赖它）。

服务对象：P561 活性链 L3/L5「谁消费了谁」的实证校验；P585 配置化 invoke 接线
的静态对照（注意：配置反射调用不在静态图内，见文档诚实边界）。

设计（P211：不抄 TS 源码，只借 schema 与算法思路）：
- qualified_name schema：``file_module_path::Class::method``（模块路径取
  src/ 之下、``/`` 换成 ``.``，如
  ``common.L3_0_base.base.trainer.trainable_component::BaseTrainableComponent::train_step``）。
- 双后端：有 tree_sitter + tree_sitter_python → TS 精确 CST 解析；
  否则降级用内置 ``ast``（同为精确 AST，非正则），并打印显式告警。
- 自动跳过生成/归档代码：目录名命中 __pycache__ / _generated / _legacy / _archive / .git。

用法：
    python scripts/build_symbol_graph.py                 # 建图，写 data/audit/symbol_graph.db
    python scripts/build_symbol_graph.py --db tmp/x.db
    python scripts/build_symbol_graph.py --backend ast    # 强制内置 ast 后端
    python scripts/build_symbol_graph.py --stats
    python scripts/build_symbol_graph.py --blast-radius \
        "common.L3_0_base.base.trainer.trainable_component::BaseTrainableComponent::train_step"

退出码：0 成功；2 参数/环境错误。
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from collections import defaultdict, deque

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
SKIP_DIR_NAMES = {
    "__pycache__", "_generated", "_legacy", "_archive", ".git", ".mypy_cache",
    ".pytest_cache", "node_modules",
}
DEFAULT_DB = os.path.join("data", "audit", "symbol_graph.db")
DEFAULT_ROOT = "src"

# self / cls 作为接收者时识别为当前类方法调用
SELF_NAMES = {"self", "cls", "mcs"}


# ---------------------------------------------------------------------------
# 后端：探测 tree_sitter
# ---------------------------------------------------------------------------
def detect_backend() -> str:
    try:
        import tree_sitter  # noqa: F401
        import tree_sitter_python  # noqa: F401
        return "ts"
    except Exception:
        return "ast"


# ---------------------------------------------------------------------------
# 归一化中间结构
# 一个文件解析后返回：
#   {
#     "module": str,                 # 模块点号路径（相对 src/）
#     "classes": {name: {"line": int, "methods": {mname: line}}},
#     "funcs":   {name: line},       # 模块级函数
#     "imports": [(local_name, target_module, target_symbol_or_None)],
#     "calls":   [(class_or_None, func_or_None, chain: [str], line)],
#   }
# ---------------------------------------------------------------------------
def parse_file_ast(source: str, module: str) -> dict:
    import ast

    tree = ast.parse(source)
    classes: dict = {}
    funcs: dict = {}
    imports: list = []
    calls: list = []

    def walk_calls(node, cur_class, cur_func):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call):
                chain = attr_chain(child.func)
                calls.append((cur_class, cur_func, chain, child.lineno))
            walk_calls(child, cur_class, cur_func)

    def attr_chain(func_node):
        # ast.Name(id) -> [id]; ast.Attribute(value, attr) -> recurse + [attr]
        if isinstance(func_node, ast.Name):
            return [func_node.id]
        if isinstance(func_node, ast.Attribute):
            base = attr_chain(func_node.value)
            return base + [func_node.attr]
        if isinstance(func_node, ast.Subscript):
            base = attr_chain(func_node.value)
            return base
        return []

    for top in ast.iter_child_nodes(tree):
        if isinstance(top, ast.Import):
            for alias in top.names:
                target = alias.name
                local = alias.asname or target.split(".")[0]
                imports.append((local, target, None))
        elif isinstance(top, ast.ImportFrom):
            level = top.level or 0
            base = "." * level
            mod = (top.module or "")
            if level:
                # 相对导入：相对当前包解析
                parts = module.split(".")
                # level=1 -> 当前包; level=2 -> 上一级包
                cut = len(parts) - level
                if cut < 0:
                    cut = 0
                pkg = ".".join(parts[:cut])
                target_module = (pkg + "." + mod).strip(".") if mod else pkg
            else:
                target_module = mod
            for alias in top.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                imports.append((local, target_module, alias.name))
        elif isinstance(top, ast.ClassDef):
            methods = {}
            classes[top.name] = {"line": top.lineno, "methods": methods}
            for item in top.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = item.lineno
                    walk_calls(item, top.name, item.name)
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[top.name] = top.lineno
            walk_calls(top, None, top.name)
        else:
            # 模块级其他语句（含赋值/表达式），其中可能有调用但归属不明确，忽略
            pass

    return {
        "module": module,
        "classes": classes,
        "funcs": funcs,
        "imports": imports,
        "calls": calls,
    }


# ---- tree-sitter 后端 ----
_TS_PARSER = None
_TS_IMPORT_ERR = None


def _get_ts_parser():
    global _TS_PARSER, _TS_IMPORT_ERR
    if _TS_PARSER is not None:
        return _TS_PARSER
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_python as tsp
        lang = Language(tsp.language())
        _TS_PARSER = Parser(lang)
    except Exception as e:  # noqa: BLE001
        _TS_IMPORT_ERR = e
        _TS_PARSER = False
    return _TS_PARSER


def _node_text(node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _dotted_to_list(node):
    # dotted_name -> [ident...]
    out = []
    if node is None:
        return out
    if node.type == "identifier":
        return [node.text.decode("utf-8", "replace")] if hasattr(node, "text") else []
    for c in node.children:
        if c.type == "identifier":
            out.append(c.text.decode("utf-8", "replace"))
        elif c.type == "dotted_name":
            out.extend(_dotted_to_list(c))
    return out


def parse_file_ts(source: str, module: str):
    parser = _get_ts_parser()
    if not parser:
        raise RuntimeError(f"tree_sitter 不可用: {_TS_IMPORT_ERR}")
    src = source.encode("utf-8")
    tree = parser.parse(src)
    root = tree.root_node

    classes: dict = {}
    funcs: dict = {}
    imports: list = []
    calls: list = []

    def chain_of_call(func_node):
        # call 的 function 子节点：identifier / attribute
        if func_node is None:
            return []
        if func_node.type == "identifier":
            return [func_node.text.decode("utf-8", "replace")]
        if func_node.type == "attribute":
            # attribute: value . attr
            value = None
            attr = None
            for c in func_node.children:
                if c.type == "identifier" and attr is None and value is None:
                    value = c
                elif c.type == ".":
                    pass
                elif c.type in ("identifier", "attribute"):
                    attr = c
            # children order: [value, '.', attr]
            kids = [c for c in func_node.children if c.type != "."]
            if len(kids) == 2:
                base = chain_of_call(kids[0])
                a = kids[1].text.decode("utf-8", "replace")
                return base + [a]
            return []
        return []

    def collect_calls(block_node, cur_class, cur_func):
        for n in _walk_descendants(block_node):
            if n.type == "call":
                fn = None
                for c in n.children:
                    if c.type in ("identifier", "attribute", "subscript"):
                        fn = c
                        break
                ch = chain_of_call(fn)
                if ch:
                    calls.append((cur_class, cur_func, ch, n.start_point[0] + 1))

    def _walk_descendants(node):
        stack = [node]
        while stack:
            n = stack.pop()
            yield n
            for c in n.children:
                stack.append(c)

    def _extract_fn(block_item):
        # 处理 decorated_definition（@decorator 包裹的 function_definition）
        node = block_item
        if node.type == "decorated_definition":
            for c in node.children:
                if c.type == "function_definition":
                    node = c
                    break
        if node.type != "function_definition":
            return None, None, node
        fname = None
        fblock = None
        for c in node.children:
            if c.type == "identifier" and fname is None:
                fname = c.text.decode("utf-8", "replace")
            elif c.type == "block":
                fblock = c
        return fname, fblock, node

    for child in root.children:
        t = child.type
        if t == "import_statement":
            # import a.b.c [as d], e.f [as g]
            # children: import dotted_name (as alias)? (, dotted_name as alias)*
            names = [c for c in child.children if c.type == "dotted_name"]
            aliases = [c for c in child.children if c.type == "aliased_import"]
            # 简化：按 dotted_name 取
            for dn in names:
                parts = _dotted_to_list(dn)
                if not parts:
                    continue
                target = ".".join(parts)
                local = parts[0]
                imports.append((local, target, None))
            for ai in aliases:
                # aliased_import: dotted_name as identifier
                dn = None
                as_id = None
                for c in ai.children:
                    if c.type == "dotted_name":
                        dn = c
                    elif c.type == "identifier":
                        as_id = c
                if dn is not None:
                    parts = _dotted_to_list(dn)
                    target = ".".join(parts)
                    local = as_id.text.decode("utf-8", "replace") if as_id else parts[0]
                    imports.append((local, target, None))
        elif t == "import_from_statement":
            # from .a.b import x [as y], z
            dots = 0
            mod_node = None
            for c in child.children:
                if c.type == "relative_import":
                    dots = sum(1 for cc in c.children if cc.type == ".")
                elif c.type == "dotted_name":
                    mod_node = c
            mod_parts = _dotted_to_list(mod_node) if mod_node else []
            mod = ".".join(mod_parts)
            if dots:
                parts = module.split(".")
                cut = max(0, len(parts) - dots)
                pkg = ".".join(parts[:cut])
                target_module = (pkg + "." + mod).strip(".") if mod else pkg
            else:
                target_module = mod
            # 取 import 后的 name list（identifier / aliased_import）
            seen_import = False
            for c in child.children:
                if c.type == "import":
                    seen_import = True
                    continue
                if not seen_import:
                    continue
                if c.type == "identifier":
                    nm = c.text.decode("utf-8", "replace")
                    imports.append((nm, target_module, nm))
                elif c.type == "aliased_import":
                    dn = None
                    as_id = None
                    for cc in c.children:
                        if cc.type == "identifier" and dn is None:
                            dn = cc
                        elif cc.type == "identifier":
                            as_id = cc
                    if dn is not None:
                        nm = dn.text.decode("utf-8", "replace")
                        local = as_id.text.decode("utf-8", "replace") if as_id else nm
                        imports.append((local, target_module, nm))
        elif t == "class_definition":
            name = None
            block = None
            for c in child.children:
                if c.type == "identifier" and name is None:
                    name = c.text.decode("utf-8", "replace")
                elif c.type == "block":
                    block = c
            if name is None:
                continue
            methods = {}
            classes[name] = {"line": child.start_point[0] + 1, "methods": methods}
            if block is not None:
                for item in block.children:
                    fname, fblock, fnode = _extract_fn(item)
                    if fname:
                        methods[fname] = fnode.start_point[0] + 1
                        if fblock is not None:
                            collect_calls(item, name, fname)
        elif t == "function_definition" or t == "decorated_definition":
            fname, block, fnode = _extract_fn(child)
            if fname is None:
                continue
            funcs[fname] = fnode.start_point[0] + 1
            if block is not None:
                collect_calls(child, None, fname)

    return {
        "module": module,
        "classes": classes,
        "funcs": funcs,
        "imports": imports,
        "calls": calls,
    }


# ---------------------------------------------------------------------------
# 文件发现
# ---------------------------------------------------------------------------
def discover_py_files(root: str):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        # 原地过滤跳过目录
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        for fn in filenames:
            if fn.endswith(".py"):
                out.append(os.path.join(dirpath, fn))
    return out


def file_to_module(path: str, root: str) -> str:
    rel = os.path.relpath(path, root)
    rel = rel.replace(os.sep, "/")
    if rel.endswith(".py"):
        rel = rel[:-3]
    if rel.endswith("/__init__"):
        rel = rel[: -len("/__init__")]
    return rel.replace("/", ".")


# ---------------------------------------------------------------------------
# 建图
# ---------------------------------------------------------------------------
class GraphBuilder:
    def __init__(self, root: str, backend: str):
        self.root = root
        self.backend = backend
        # module -> file path
        self.module_file: dict = {}
        # module -> parsed dict
        self.parsed: dict = {}
        # qualified_name -> id (filled in sqlite)
        self.nodes: dict = {}  # qname -> (kind, file, line)
        self.edges: list = []  # (caller_q, callee_q, site_file, site_line, source)

    def parse_all(self):
        files = discover_py_files(self.root)
        # 第一轮：模块表
        for f in files:
            mod = file_to_module(f, self.root)
            self.module_file[mod] = f
        # 第二轮：解析
        for f in files:
            mod = file_to_module(f, self.root)
            try:
                with open(f, "r", encoding="utf-8", errors="replace") as fh:
                    src = fh.read()
            except Exception as e:  # noqa: BLE001
                print(f"[warn] 读文件失败 {f}: {e}", file=sys.stderr)
                continue
            # 去 BOM（U+FEFF），否则 ast.parse 抛 SyntaxError
            src = src.lstrip("﻿")
            try:
                if self.backend == "ts":
                    data = parse_file_ts(src, mod)
                else:
                    data = parse_file_ast(src, mod)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] 解析失败(降级ast) {f}: {e}", file=sys.stderr)
                data = parse_file_ast(src, mod)
            self.parsed[mod] = data

    def add_node(self, qname, kind, file, line):
        if qname not in self.nodes:
            self.nodes[qname] = (kind, file, line)

    def build(self):
        # 先登记所有定义节点
        for mod, data in self.parsed.items():
            f = self.module_file[mod]
            self.add_node(mod, "module", f, 1)
            for cname, cinfo in data["classes"].items():
                q = f"{mod}::{cname}"
                self.add_node(q, "class", f, cinfo["line"])
                for mname, mline in cinfo["methods"].items():
                    mq = f"{mod}::{cname}::{mname}"
                    self.add_node(mq, "method", f, mline)
            for fname, fline in data["funcs"].items():
                fq = f"{mod}::{fname}"
                self.add_node(fq, "function", f, fline)

        # 再解析调用边
        for mod, data in self.parsed.items():
            f = self.module_file[mod]
            # 本地 import 表：local_name -> (target_module, target_symbol_or_None)
            local_import = {}
            for local, tmod, tsym in data["imports"]:
                local_import[local] = (tmod, tsym)

            for cur_class, cur_func, chain, line in data["calls"]:
                if not chain:
                    continue
                caller_q = self._caller_q(mod, cur_class, cur_func)
                callee_q, source = self._resolve_callee(
                    mod, cur_class, chain, local_import
                )
                if callee_q is None:
                    continue
                # 跳过自调用同名递归（保留，递归是合法边；这里不过滤）
                self.edges.append((caller_q, callee_q, f, line, source))

    def _caller_q(self, mod, cur_class, cur_func):
        if cur_class and cur_func:
            return f"{mod}::{cur_class}::{cur_func}"
        if cur_func:
            return f"{mod}::{cur_func}"
        return mod

    def _resolve_callee(self, mod, cur_class, chain, local_import):
        """返回 (callee_qualified 或 None, source)"""
        head = chain[0]
        # 1) self.xxx / cls.xxx -> 当前类方法
        if head in SELF_NAMES and len(chain) >= 2:
            method = chain[1]
            if cur_class:
                data = self.parsed.get(mod)
                cinfo = data["classes"].get(cur_class) if data else None
                if cinfo and method in cinfo["methods"]:
                    return (f"{mod}::{cur_class}::{method}", "project")
                # 也可能调用父类方法（本图内未做 MRO，标记 external）
            return (None, "external")

        # 2) head 是本模块内定义的类/函数
        data = self.parsed.get(mod)
        if data:
            if len(chain) == 1:
                name = chain[0]
                if name in data["classes"]:
                    return (f"{mod}::{name}", "project")
                if name in data["funcs"]:
                    return (f"{mod}::{name}", "project")
            # chain=[Class, method] 在本模块
            if len(chain) >= 2 and chain[0] in data["classes"]:
                cname = chain[0]
                attr = chain[1]
                cinfo = data["classes"][cname]
                if attr in cinfo["methods"]:
                    return (f"{mod}::{cname}::{attr}", "project")

        # 3) head 是 import 进来的名字
        if head in local_import:
            tmod, tsym = local_import[head]
            # import a.b.c  -> tmod=a.b.c, tsym=None, head=a（别名可能不同）
            # from a.b import X -> tmod=a.b, tsym=X
            if tmod and tmod in self.parsed:
                tdata = self.parsed[tmod]
                if len(chain) == 1:
                    # 直接调用 import 进来的符号
                    if tsym:
                        # from m import X -> X()
                        if tsym in tdata["classes"]:
                            return (f"{tmod}::{tsym}", "project")
                        if tsym in tdata["funcs"]:
                            return (f"{tmod}::{tsym}", "project")
                    else:
                        # import a.b.c 直接 a.b.c() 不会落到这里（head=a）
                        pass
                else:
                    # chain = [head, attr, ...]
                    # 情况A：head 是 import 的模块名（import a.b.c as a）
                    if tsym is None:
                        # head 别名 -> tmod 模块；attr 是该模块内符号
                        attr = chain[1]
                        if attr in tdata["classes"]:
                            return (f"{tmod}::{attr}", "project")
                        if attr in tdata["funcs"]:
                            return (f"{tmod}::{attr}", "project")
                        # 可能是 模块.类.方法：再深一层
                        if len(chain) >= 3 and attr in tdata["classes"]:
                            m = chain[2]
                            if m in tdata["classes"][attr]["methods"]:
                                return (f"{tmod}::{attr}::{m}", "project")
                    else:
                        # head 别名指向 from m import X（X 是类/函数）
                        # X.method()
                        attr = chain[1]
                        if tsym in tdata["classes"]:
                            cinfo = tdata["classes"][tsym]
                            if attr in cinfo["methods"]:
                                return (f"{tmod}::{tsym}::{attr}", "project")
            # 命中第三方/标准库
            return (None, "external")

        # 4) 未解析
        return (None, "external")

    def write_sqlite(self, db_path: str):
        dbdir = os.path.dirname(db_path)
        if dbdir:
            os.makedirs(dbdir, exist_ok=True)
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.executescript(
            """
            DROP TABLE IF EXISTS edges;
            DROP TABLE IF EXISTS nodes;
            CREATE TABLE nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                qualified_name TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL,
                file TEXT,
                line INTEGER
            );
            CREATE TABLE edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                caller_id INTEGER NOT NULL,
                callee_id INTEGER NOT NULL,
                call_site_file TEXT,
                call_site_line INTEGER,
                source TEXT
            );
            CREATE INDEX idx_edges_callee ON edges(callee_id);
            CREATE INDEX idx_edges_caller ON edges(caller_id);
            CREATE INDEX idx_nodes_qn ON nodes(qualified_name);
            """
        )
        qid = {}
        for q, (kind, f, line) in self.nodes.items():
            cur.execute(
                "INSERT INTO nodes(qualified_name, kind, file, line) VALUES (?,?,?,?)",
                (q, kind, f, line),
            )
            qid[q] = cur.lastrowid
        # 去重边
        seen = set()
        edge_rows = 0
        for caller_q, callee_q, sf, sl, source in self.edges:
            if caller_q not in qid or callee_q not in qid:
                continue
            key = (caller_q, callee_q, sf, sl)
            if key in seen:
                continue
            seen.add(key)
            cur.execute(
                "INSERT INTO edges(caller_id, callee_id, call_site_file, call_site_line, source)"
                " VALUES (?,?,?,?,?)",
                (qid[caller_q], qid[callee_q], sf, sl, source),
            )
            edge_rows += 1
        conn.commit()
        n_nodes = cur.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        n_edges = cur.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        conn.close()
        return n_nodes, n_edges, edge_rows


# ---------------------------------------------------------------------------
# blast-radius：谁直接/间接调用了目标符号
# ---------------------------------------------------------------------------
def blast_radius(db_path: str, target_q: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    row = cur.execute(
        "SELECT id, qualified_name, kind FROM nodes WHERE qualified_name=?",
        (target_q,),
    ).fetchone()
    if row is None:
        conn.close()
        return None, []
    target_id = row[0]
    # 反向 BFS：edges.callee_id -> caller_id
    adj = defaultdict(list)
    for cid, caller in cur.execute(
        "SELECT callee_id, caller_id FROM edges WHERE source='project'"
    ).fetchall():
        adj[cid].append(caller)
    visited = {target_id}
    layers = {0: [target_id]}
    dq = deque([(target_id, 0)])
    while dq:
        nid, depth = dq.popleft()
        for caller in adj.get(nid, []):
            if caller not in visited:
                visited.add(caller)
                layers.setdefault(depth + 1, []).append(caller)
                dq.append((caller, depth + 1))
    id2q = {}
    for nid, q, kind in cur.execute("SELECT id, qualified_name, kind FROM nodes").fetchall():
        id2q[nid] = (q, kind)
    conn.close()
    return row, layers, id2q


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv):
    ap = argparse.ArgumentParser(
        description="符号级调用图构建（P589 codegraph）：扫描 src/，落 SQLite，支持 blast-radius 查询。"
    )
    ap.add_argument("--root", default=DEFAULT_ROOT, help="扫描根目录（默认 src）")
    ap.add_argument("--db", default=DEFAULT_DB, help=f"SQLite 输出路径（默认 {DEFAULT_DB}）")
    ap.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "ts", "ast"],
        help="解析后端：auto=优先 tree_sitter 否则 ast；ts/tree_sitter；ast=内置 ast",
    )
    ap.add_argument("--blast-radius", default=None,
                    help="查询某 qualified_name 的下游调用者（直接+间接）")
    ap.add_argument("--stats", action="store_true", help="仅打印库统计")
    args = ap.parse_args(argv)

    if args.stats:
        if not os.path.exists(args.db):
            print(f"[err] db 不存在: {args.db}")
            return 2
        conn = sqlite3.connect(args.db)
        cur = conn.cursor()
        for kind, cnt in cur.execute(
            "SELECT kind, COUNT(*) FROM nodes GROUP BY kind"
        ).fetchall():
            print(f"  nodes[{kind}] = {cnt}")
        ne = cur.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        print(f"  edges(project+external dedup) = {ne}")
        conn.close()
        return 0

    # 后端选择
    if args.backend == "auto":
        backend = detect_backend()
        if backend == "ast":
            print("[warn] 未探测到 tree_sitter/tree_sitter_python，降级为内置 ast 后端"
                  "（同为精确 AST 解析，但无 tree-sitter 的容错 CST）。", file=sys.stderr)
    else:
        backend = args.backend
        if backend == "ts" and detect_backend() != "ts":
            print("[err] --backend ts 但 tree_sitter 不可用", file=sys.stderr)
            return 2

    print(f"[info] backend={backend} root={args.root} db={args.db}")
    builder = GraphBuilder(args.root, backend)
    builder.parse_all()
    print(f"[info] 解析文件/模块数: {len(builder.parsed)}")
    builder.build()
    n_nodes, n_edges, edge_rows = builder.write_sqlite(args.db)
    print(f"[info] 节点数 nodes={n_nodes}  边数 edges={n_edges} (写入 {edge_rows})")

    # blast-radius 查询
    if args.blast_radius:
        target_q = args.blast_radius
        result = blast_radius(args.db, target_q)
        if result is None or result[0] is None:
            print(f"[warn] 未找到符号: {target_q}")
            return 1
        row, layers, id2q = result
        print(f"[blast-radius] 目标: {row[1]}  (kind={row[2]})")
        total = 0
        for depth in sorted(layers.keys()):
            if depth == 0:
                continue
            ids = layers[depth]
            total += len(ids)
            print(f"  -- 第{depth}层 ({len(ids)} 个) --")
            for nid in ids:
                q, kind = id2q[nid]
                print(f"    [{kind}] {q}")
        print(f"[blast-radius] 下游调用者总数(不含自身) = {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
