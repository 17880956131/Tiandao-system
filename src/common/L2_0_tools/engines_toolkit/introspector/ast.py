# -*- coding: utf-8 -*-
"""天道代码自省 — Python AST → 符号图提取器

将 Python 源码解析为 GraphEngine 符号图，使用 nodeStack 管理作用域链。
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import ast
import os
import hashlib
from typing import Dict, List, Optional, Tuple, Union

from common.L1_0_definitions.types.code.introspector.types import (
    NodeKind, EdgeKind, Provenance, UnresolvedRef, PythonExtractor,
)
try:
    from common.L4_1_models.cognitive.engine.graph import GraphEngine
except ImportError:
    GraphEngine = None  # type: ignore


class CodeIntrospector(ToolBase):
    """将 Python 源码解析为符号图 — CodeGraph TreeSitterExtractor 模式

    流程:
      1. ast.parse(source) → AST tree
      2. walk + nodeStack → extractNodes + extractEdges
      3. 生成 UnresolvedRef 列表
      4. 延迟: 解析阶段由 SymbolResolver 处理

    CodeGraph 参考:
      - nodeStack: 类/函数体 push/pop, contains 边自动生成
      - qualifiedName: 栈中所有节点用 :: 拼接
      - visitNode dispatch: 大 switch 按 AST 节点类型分发
    """

    def __init__(self, graph: GraphEngine = None,
                 extractor: PythonExtractor = None):
        self.graph = graph or GraphEngine(name="tiandao_code_graph")
        self.extractor = extractor or PythonExtractor()
        self._node_stack: List[str] = []
        self._file_node_id: str = ""
        self._module_node_id: str = ""
        self._unresolved_refs: List[UnresolvedRef] = []
        self._current_file: str = ""
        self._class_stack: List[str] = []
        self._import_map: Dict[str, List[str]] = {}

    def index_file(self, filepath: str, source: str = None) -> Tuple[int, int]:
        """索引单个文件 → 返回 (nodes_added, edges_added)

        CodeGraph indexAll → indexFile → storeExtractionResult
        """
        self._current_file = os.path.abspath(filepath)
        self._node_stack = []

        if source is None:
            if not os.path.isfile(filepath):
                return 0, 0
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                source = f.read()

        node_count_before = len(self.graph.nodes)
        edge_count_before = len(self.graph.edges)

        try:
            tree = ast.parse(source, filename=filepath)
        except SyntaxError:
            return 0, 0

        rel_path = os.path.relpath(filepath, start=os.getcwd())
        file_id = f"file::{rel_path}"
        self._file_node_id = file_id
        self.graph.add_node(file_id, kind=NodeKind.FILE.value,
                            name=rel_path, attributes={
                "path": filepath, "rel_path": rel_path,
                "hash": hashlib.sha256(source.encode()).hexdigest()[:16],
                "size": len(source), "lines": source.count("\n") + 1,
            })

        module_name = rel_path.replace("/", ".").replace("\\", ".").replace(".py", "")
        module_id = f"module::{module_name}"
        self._module_node_id = module_id
        self.graph.add_node(module_id, kind=NodeKind.MODULE.value,
                            name=module_name,
                            attributes={"file": rel_path})
        self.graph.add_edge(file_id, module_id, EdgeKind.CONTAINS.value,
                            weight=1.0, provenance=Provenance.AST.value)

        self._current_module = module_name
        self._node_stack.append(module_id)
        self._class_stack = []
        self._import_map.clear()
        self._unresolved_refs.clear()

        self._visit_ast(tree.body, parent_id=module_id)

        self._node_stack.pop()

        return (
            len(self.graph.nodes) - node_count_before,
            len(self.graph.edges) - edge_count_before,
        )

    def _visit_ast(self, body: List[ast.stmt], parent_id: str):
        """递归遍历 AST body — CodeGraph visitNode dispatch"""
        for node in body:
            self._visit_node(node, parent_id)

    def _visit_node(self, node: ast.AST, parent_id: str):
        """大 switch: 按 AST 节点类型分发 — CodeGraph visitNode"""
        if node is None:
            return

        if isinstance(node, ast.FunctionDef):
            self._extract_function(node, parent_id)

        elif isinstance(node, ast.AsyncFunctionDef):
            self._extract_function(node, parent_id, is_async=True)

        elif isinstance(node, ast.ClassDef):
            self._extract_class(node, parent_id)

        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            self._extract_variable(node, parent_id)

        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            self._extract_import(node, parent_id)

        elif isinstance(node, ast.Expr):
            self._extract_expr(node, parent_id)

        elif isinstance(node, (ast.If, ast.For, ast.While, ast.Try,
                                ast.With, ast.AsyncFor, ast.AsyncWith)):
            for child in ast.walk(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                    pass
            for field_name, field_value in ast.iter_fields(node):
                if isinstance(field_value, list):
                    for item in field_value:
                        if isinstance(item, ast.stmt):
                            self._visit_node(item, parent_id)
                elif isinstance(field_value, ast.stmt):
                    self._visit_node(field_value, parent_id)

    def _extract_function(self, node: ast.FunctionDef, parent_id: str,
                          is_async: bool = False, is_method: bool = None):
        """提取函数/方法 — CodeGraph visitNode function_declaration"""
        func_name = node.name
        in_class = len(self._class_stack) > 0
        if is_method is None:
            is_method = in_class

        kind = NodeKind.METHOD if is_method else NodeKind.FUNCTION
        func_id = f"{parent_id}::{func_name}"
        qualified = self._qualified_name(func_name)

        decorator_list = []
        for dec in node.decorator_list:
            dec_name = self._extract_decorator_name(dec)
            decorator_list.append(dec_name)
            dec_id = f"{func_id}__decorator_{dec_name}"
            self.graph.add_node(dec_id, kind=NodeKind.DECORATOR.value,
                                name=f"@{dec_name}",
                                attributes={"target": func_name})
            self.graph.add_edge(func_id, dec_id, EdgeKind.DECORATES.value,
                                weight=0.9, provenance=Provenance.AST.value)

        params = []
        for arg in node.args.args:
            params.append(arg.arg)
            param_id = f"{func_id}__param_{arg.arg}"
            self.graph.add_node(param_id, kind=NodeKind.PARAMETER.value,
                                name=arg.arg,
                                attributes={"index": len(params)})
            self.graph.add_edge(func_id, param_id, EdgeKind.CONTAINS.value,
                                weight=1.0, provenance=Provenance.AST.value)

        self.graph.add_node(func_id, kind=kind.value,
                            name=func_name,
                            attributes={
                                "qualified_name": qualified,
                                "params": params,
                                "decorators": decorator_list,
                                "is_async": is_async,
                                "is_method": is_method,
                                "lineno": node.lineno,
                                "file": self._current_file,
                            })
        self.graph.add_edge(parent_id, func_id, EdgeKind.CONTAINS.value,
                            weight=1.0, provenance=Provenance.AST.value)

        self._node_stack.append(func_id)
        self._visit_ast(node.body, parent_id=func_id)
        self._node_stack.pop()

        if node.returns:
            returns_name = self._extract_name(node.returns)
            if returns_name:
                self._unresolved_refs.append(UnresolvedRef(
                    from_node=func_id, ref_name=returns_name,
                    ref_kind=EdgeKind.RETURNS.value,
                    loc_line=node.lineno, loc_file=self._current_file,
                ))

    def _extract_class(self, node: ast.ClassDef, parent_id: str):
        """提取类 — CodeGraph visitNode class_declaration"""
        class_name = node.name
        class_id = f"{parent_id}::{class_name}"
        qualified = self._qualified_name(class_name)

        bases = []
        for base in node.bases:
            base_name = self._extract_name(base)
            if base_name:
                bases.append(base_name)
                self._unresolved_refs.append(UnresolvedRef(
                    from_node=class_id, ref_name=base_name,
                    ref_kind=EdgeKind.EXTENDS.value,
                    loc_line=node.lineno, loc_file=self._current_file,
                ))

        decorator_list = []
        for dec in node.decorator_list:
            dec_name = self._extract_decorator_name(dec)
            decorator_list.append(dec_name)

        self.graph.add_node(class_id, kind=NodeKind.CLASS.value,
                            name=class_name,
                            attributes={
                                "qualified_name": qualified,
                                "bases": bases,
                                "decorators": decorator_list,
                                "lineno": node.lineno,
                                "file": self._current_file,
                            })
        self.graph.add_edge(parent_id, class_id, EdgeKind.CONTAINS.value,
                            weight=1.0, provenance=Provenance.AST.value)

        self._node_stack.append(class_id)
        self._class_stack.append(class_name)
        self._visit_ast(node.body, parent_id=class_id)
        self._class_stack.pop()
        self._node_stack.pop()

    def _extract_variable(self, node: Union[ast.Assign, ast.AnnAssign],
                          parent_id: str):
        """提取变量 — CodeGraph visitNode variable_declaration"""
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                var_id = f"{parent_id}::{target.id}"
                self.graph.add_node(var_id, kind=NodeKind.VARIABLE.value,
                                    name=target.id,
                                    attributes={
                                        "lineno": node.lineno,
                                        "file": self._current_file,
                                    })
                self.graph.add_edge(parent_id, var_id,
                                    EdgeKind.CONTAINS.value,
                                    weight=1.0, provenance=Provenance.AST.value)

        value = node.value if isinstance(node, ast.Assign) else node.value
        if isinstance(value, ast.Call):
            self._extract_call(value, parent_id)

    def _extract_import(self, node: Union[ast.Import, ast.ImportFrom],
                        parent_id: str):
        """提取导入 — CodeGraph visitNode import_statement"""
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                local = alias.asname or mod.split(".")[-1]
                if mod.split(".")[0] not in self.extractor.BUILTIN_MODULES:
                    imp_id = f"import::{mod}"
                    self.graph.add_node(imp_id, kind=NodeKind.IMPORT.value,
                                        name=local,
                                        attributes={"module": mod, "alias": alias.asname})
                    self.graph.add_edge(parent_id, imp_id,
                                        EdgeKind.IMPORTS.value,
                                        weight=0.8, provenance=Provenance.AST.value)
                self._import_map[local] = [mod]

        elif isinstance(node, ast.ImportFrom):
            module_base = node.module or ""
            if module_base.split(".")[0] in self.extractor.BUILTIN_MODULES:
                return
            for alias in node.names:
                local = alias.asname or alias.name
                full = f"{module_base}.{alias.name}" if module_base else alias.name
                imp_id = f"import::{full}"
                self.graph.add_node(imp_id, kind=NodeKind.IMPORT.value,
                                    name=local,
                                    attributes={"module": full, "from": module_base})
                self.graph.add_edge(parent_id, imp_id,
                                    EdgeKind.IMPORTS.value,
                                    weight=0.8, provenance=Provenance.AST.value)
                self._import_map[local] = [full]

    def _extract_expr(self, node: ast.Expr, parent_id: str):
        """提取表达式中的调用"""
        if isinstance(node.value, ast.Call):
            self._extract_call(node.value, parent_id)
        elif isinstance(node.value, ast.Await) and isinstance(node.value.value, ast.Call):
            self._extract_call(node.value.value, parent_id)

        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                self._extract_call(child, parent_id)

    def _extract_call(self, node: ast.Call, parent_id: str):
        """提取函数调用 → UnresolvedRef — CodeGraph extractCall"""
        callee = self._extract_name(node.func)
        if not callee or callee in self.extractor.PYTHON_BUILTINS:
            return

        caller = self._node_stack[-1] if self._node_stack else parent_id

        self._unresolved_refs.append(UnresolvedRef(
            from_node=caller,
            ref_name=callee,
            ref_kind=EdgeKind.CALLS.value,
            loc_line=getattr(node, 'lineno', 0),
            loc_file=self._current_file,
            metadata={"arg_count": len(node.args) if node.args else 0}
        ))

    def _extract_name(self, node: ast.AST) -> Optional[str]:
        """从 AST 节点提取名称 — CodeGraph getNodeText"""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return self._extract_name(node.value)
        if isinstance(node, ast.Subscript):
            return self._extract_name(node.value)
        if isinstance(node, ast.Call):
            return self._extract_name(node.func)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    def _extract_decorator_name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = self._extract_name(node.value) or ""
            return f"{base}.{node.attr}" if base else node.attr
        if isinstance(node, ast.Call):
            return self._extract_decorator_name(node.func)
        return "unknown_decorator"

    def _qualified_name(self, name: str) -> str:
        """构建限定名 — CodeGraph nodeStack:: 拼接"""
        parts = []
        for nid in self._node_stack:
            node = self.graph.nodes.get(nid)
            if node and node.kind not in (NodeKind.FILE.value,):
                parts.append(node.name)
        parts.append(name)
        return "::".join(parts)

    @property
    def unresolved_refs(self) -> List[UnresolvedRef]:
        return list(self._unresolved_refs)
