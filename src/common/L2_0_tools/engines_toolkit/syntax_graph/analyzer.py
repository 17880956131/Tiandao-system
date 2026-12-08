from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import ast

from common.L1_0_definitions.types.python.syntax.graph.types import (
    SyntaxNode,
    SyntaxEdge,
    CompositionPath
)
from .builder import PythonSyntaxGraph


class GrammarComposer(ToolBase):
    """
    语法组合器 — 使用 PythonSyntaxGraph 将概念规格编译为 Python 代码。

    输入：概念列表 + 函数名 + 参数
    输出：完整的 Python 代码字符串

    工作原理：
      1. 查图：从概念列表找到覆盖所有概念的语法路径
      2. 编排：将路径节点按语法规则排列 (header→body→return)
      3. 填充：根据任务描述填充模板变量
      4. 验证：用 AST 验证语法正确性
      5. 如果 AST 失败 → 简化路径重试

    用法：
      graph = PythonSyntaxGraph()
      composer = GrammarComposer(graph)
      code = composer.compose(
          concepts=["loop_for", "condition_if", "return"],
          function_name="find_first_even",
          params="numbers",
          description="找到列表中第一个偶数",
      )
    """

    def __init__(self, syntax_graph: Optional[PythonSyntaxGraph] = None):
        self._graph = syntax_graph or PythonSyntaxGraph()
        self._fallback_templates = self._build_fallback_templates()

    def set_graph(self, syntax_graph: PythonSyntaxGraph) -> None:
        self._graph = syntax_graph

    def _build_fallback_templates(self) -> Dict[str, str]:
        return {
            "loop_for+condition_if+return": (
                "def {function_name}({params}):\n"
                "    for item in items:\n"
                "        if item:\n"
                "            return item\n"
                "    return None\n"
            ),
            "loop_for+assign+return": (
                "def {function_name}({params}):\n"
                "    result = 0\n"
                "    for item in items:\n"
                "        result += item\n"
                "    return result\n"
            ),
            "condition_if+return": (
                "def {function_name}({params}):\n"
                "    if condition:\n"
                "        return a\n"
                "    return b\n"
            ),
            "loop_while+assign+return": (
                "def {function_name}({params}):\n"
                "    left, right = 0, len(items) - 1\n"
                "    while left <= right:\n"
                "        mid = (left + right) // 2\n"
                "        if items[mid] == target:\n"
                "            return mid\n"
                "        elif items[mid] < target:\n"
                "            left = mid + 1\n"
                "        else:\n"
                "            right = mid - 1\n"
                "    return -1\n"
            ),
        }

    def compose(self, concepts: List[str],
                function_name: str = "solution",
                params: str = "data",
                description: str = "",
                max_depth: int = 5) -> Tuple[str, float]:
        """
        语法组合 — 从概念列表生成 Python 代码。

        Returns:
            (code, confidence) — 代码字符串和置信度 (0.0~1.0)
        """
        paths = self._graph.query_composition(
            concepts, root_node="function_def", max_depth=max_depth)

        if not paths:
            return self._compose_fallback(
                concepts, function_name, params, description)

        for path in paths:
            code, conf = self._realize_path(
                path, function_name, params, description)
            if self._validate_syntax(code):
                path.generated_code = code
                path.confidence = conf * min(1.0, path.total_weight / len(path.nodes))
                return code, path.confidence

        return self._compose_fallback(
            concepts, function_name, params, description)

    def _realize_path(self, path: CompositionPath,
                      function_name: str, params: str,
                      description: str) -> Tuple[str, float]:
        nodes = path.nodes
        edges = path.edges
        indent_level = 0
        lines: List[str] = []

        for i, node_name in enumerate(nodes):
            node = self._graph.get_node(node_name)
            if not node:
                continue

            if node.node_type == "header":
                if node_name == "function_def":
                    lines.append(f"def {function_name}({params}):")
                    indent_level = 1
                elif node_name == "class_def":
                    lines.append(f"class {function_name.title()}:")
                    indent_level = 1
            elif node.node_type in ("control", "statement", "expression"):
                if i < len(edges):
                    edges[i] if i < len(edges) else None
                    line = self._generate_body_line(
                        node, nodes, edges, i, indent_level, function_name,
                        params, description)
                else:
                    line = self._generate_leaf_line(
                        node, indent_level, function_name)
                if line:
                    lines.append(line)
                    if node.node_type == "control":
                        indent_level = min(indent_level + 1, 3)

            if node_name == "return_stmt" and i < len(nodes) - 1:
                pass

        if "return" not in "\n".join(lines).lower():
            lines.append("    return None")

        code = "\n".join(lines)
        return code, 0.70

    def _generate_body_line(self, node: SyntaxNode,
                            all_nodes: List[str],
                            edges: List[SyntaxEdge],
                            index: int,
                            indent: int,
                            function_name: str,
                            params: str,
                            description: str) -> str:
        prefix = "    " * indent

        if node.name == "return_stmt":
            if index + 1 < len(edges):
                next_node = self._graph.get_node(all_nodes[index + 1])
                if next_node:
                    if next_node.name == "call":
                        return f"{prefix}return {function_name}_{index}(data)"
                    elif next_node.name == "math_operation":
                        return f"{prefix}return a + b"
                    elif next_node.name == "bool_compare":
                        return f"{prefix}return a == target"
            return f"{prefix}return result"

        if node.name == "condition_if":
            return f"{prefix}if item == target:"
        if node.name == "loop_for":
            return f"{prefix}for item in items:"
        if node.name == "loop_while":
            return f"{prefix}while condition:"
        if node.name == "assign":
            return f"{prefix}result = initial_value"
        if node.name == "call":
            return f"{prefix}helper(data)"
        if node.name == "list_comp":
            return f"{prefix}result = [x for x in items if x]"

        return f"{prefix}pass"

    def _generate_leaf_line(self, node: SyntaxNode,
                            indent: int,
                            function_name: str) -> str:
        prefix = "    " * indent
        leaf_templates = {
            "return_stmt": f"{prefix}return result",
            "assign": f"{prefix}result = value",
            "call": f"{prefix}{function_name}_inner(data)",
            "print_stmt": f"{prefix}print(result)",
            "bool_compare": f"{prefix}    a == b",
            "math_operation": f"{prefix}    a + b",
            "len_call": f"{prefix}    len(items)",
            "range_call": f"{prefix}    range(n)",
            "slice_expr": f"{prefix}    items[0:n]",
            "dict_literal": f"{prefix}    {{'key': value}}",
            "set_literal": f"{prefix}    {{1, 2, 3}}",
            "list_method": f"{prefix}    items.append(x)",
            "string_method": f"{prefix}    s.split(',')",
            "sort_fn": f"{prefix}    sorted(items)",
            "filter_fn": f"{prefix}    list(filter(lambda x: x, items))",
            "map_fn": f"{prefix}    list(map(lambda x: x * 2, items))",
            "float_convert": f"{prefix}    float(x)",
            "int_convert": f"{prefix}    int(x)",
            "lambda_expr": f"{prefix}    lambda x: x > 0",
            "import_stmt": "import math",
        }
        return leaf_templates.get(node.name, f"{prefix}pass")

    def _compose_fallback(self, concepts: List[str],
                          function_name: str, params: str,
                          description: str) -> Tuple[str, float]:
        concept_key = "+".join(sorted(concepts))
        for template_key, template in self._fallback_templates.items():
            if all(c in concept_key for c in template_key.split("+")):
                code = template.format(function_name=function_name, params=params)
                return code, 0.45

        code = f"def {function_name}({params}):\n    pass\n    return None"
        return code, 0.20

    def _validate_syntax(self, code: str) -> bool:
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def compose_from_description(self, description: str,
                                 function_name: str = "solution",
                                 params: str = "data") -> Tuple[str, float]:
        """
        从自然语言描述推导概念列表并生成代码。

        解析描述 → 提取关键词 → 映射到语法节点 → 组合生成
        """
        desc_lower = description.lower()
        concept_hits: Dict[str, float] = defaultdict(float)

        keyword_to_concept = {
            "循环": "loop_for", "遍历": "loop_for", "迭代": "loop_for",
            "重复": "loop_for", "for": "loop_for",
            "判断": "condition_if", "条件": "condition_if",
            "如果": "condition_if", "否则": "condition_if",
            "if": "condition_if", "else": "condition_if",
            "返回": "return", "return": "return", "输出": "return",
            "函数": "function_def", "def": "function_def",
            "字典": "dict_literal", "dict": "dict_literal",
            "映射": "dict_literal",
            "排序": "sort_fn", "sorted": "sort_fn",
            "过滤": "filter_fn", "筛选": "filter_fn",
            "映射": "map_fn", "转换": "map_fn",
            "求和": "math_operation", "累加": "math_operation",
            "计算": "math_operation",
            "查找": "condition_if", "搜索": "condition_if",
            "计数": "assign", "统计": "assign",
            "最大": "bool_compare", "最小": "bool_compare",
            "列表": "loop_for", "数组": "loop_for",
            "字符串": "string_method",
            "异常": "try_except", "错误": "try_except",
            "集合": "set_literal", "去重": "set_literal",
            "lambda": "lambda_expr", "匿名": "lambda_expr",
            "切片": "slice_expr", "子串": "slice_expr",
            "当": "loop_while", "while": "loop_while",
            "二分": "loop_while",
            "推导": "list_comp",
        }

        for keyword, concept in keyword_to_concept.items():
            if keyword.lower() in desc_lower:
                concept_hits[concept] += 1.0

        if not concept_hits:
            concept_hits["return"] = 1.0
            concept_hits["function_def"] = 1.0

        concepts = sorted(concept_hits, key=concept_hits.get, reverse=True)[:5]
        if "function_def" not in concepts:
            concepts.insert(0, "function_def")
        if "return" not in concepts:
            concepts.append("return")

        return self.compose(concepts, function_name, params, description)

    def extend_code_generator(self, code_generator):
        """
        为 CodeGenerator 注入语法组合能力。

        将 GrammarComposer 挂载为 CodeGenerator 的第四层策略：
          1. 模板匹配
          2. 记忆检索
          3. 语法组合 ← 新增
          4. 空模板
        """
        composer = self

        def extended_generate(task, cognitive_state=None, attempt_number=1):
            desc_lower = task.description.lower()

            for name, tmpl in code_generator.TEMPLATES.items():
                for kw in tmpl["keywords"]:
                    if kw.lower() in desc_lower:
                        code = code_generator._adapt_template(
                            tmpl["code"], task, attempt_number)
                        return code, 0.95

            if code_generator._memory:
                similar = code_generator._memory.retrieve_similar(
                    task.description, top_k=1)
                if similar:
                    adapted = code_generator._adapt_code(
                        similar[0].code, task, attempt_number)
                    return adapted, 0.80

            comp_code, comp_conf = composer.compose_from_description(
                task.description,
                function_name=task.function_name or "solution",
                params="data",
            )
            if comp_conf > 0.40 and composer._validate_syntax(comp_code):
                adapted = code_generator._adapt_code(
                    comp_code, task, attempt_number)
                return adapted, comp_conf * 0.85

            code = code_generator._generate_from_scratch(task, attempt_number)
            return code, 0.40

        code_generator.generate = extended_generate
        code_generator._grammar_composer = composer

        code_generator.generate.__name__ = "generate_with_grammar"
        return code_generator


__all__ = ["GrammarComposer"]
