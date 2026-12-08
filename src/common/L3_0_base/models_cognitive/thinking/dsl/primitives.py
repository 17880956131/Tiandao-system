"""
DSL Primitives — 程序合成 DSL 原语表
======================================

定义程序合成所需的最小原语集合。
这些原语将作为 MCTS 搜索空间的基本操作单元。

参考：
- PROGRAM_SYNTHESIS_CONTINGENCY_PLAN.md P1 阶段
- Chollet "深度学习引导的程序合成" 范式
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


import logging
_logger = logging.getLogger(__name__)
class PrimitiveType(Enum):
    """原语类型"""
    VARIABLE = "variable"
    CONSTANT = "constant"
    OPERATION = "operation"
    CONDITION = "condition"
    LOOP = "loop"
    FUNCTION = "function"
    INPUT = "input"
    OUTPUT = "output"


@dataclass
class Primitive:
    """程序原语基类"""
    id: str
    name: str
    type: PrimitiveType
    signature: str = ""
    description: str = ""
    arity: int = 0
    is_terminal: bool = False
    cost: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type.value,
            "signature": self.signature,
            "arity": self.arity,
            "is_terminal": self.is_terminal,
            "cost": self.cost,
        }


@dataclass
class ProgramTree:
    """程序树结构"""
    root: Optional[Primitive] = None
    children: list["ProgramTree"] = field(default_factory=list)
    variables: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    is_valid: bool = True

    def add_child(self, child: "ProgramTree") -> None:
        self.children.append(child)

    def get_depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(child.get_depth() for child in self.children)

    def get_size(self) -> int:
        count = 1
        for child in self.children:
            count += child.get_size()
        return count

    def to_expression(self) -> str:
        """将程序树转换为可读表达式"""
        if self.root is None:
            return ""

        if not self.children:
            return self.root.name

        child_exprs = [child.to_expression() for child in self.children]
        return f"{self.root.name}({', '.join(child_exprs)})"

    def execute(self, inputs: dict[str, Any]) -> Any:
        """执行程序树（简化版）"""
        if self.root is None:
            return None

        result = inputs.copy()
        for child in self.children:
            child_result = child.execute(result)
            if child.root and child.root.type == PrimitiveType.OUTPUT:
                return child_result

        return result


class PrimitiveLibrary:
    """
    原语库
    
    管理所有可用的程序合成原语。
    支持动态加载和配置化扩展。
    """

    def __init__(self, config: Optional[dict] = None):
        self._primitives: dict[str, Primitive] = {}
        self._config = config or {}
        self._initialize_default_primitives()

    def _initialize_default_primitives(self) -> None:
        """初始化默认原语集合"""
        default_primitives = [
            # 变量和常量
            Primitive("var", "var", PrimitiveType.VARIABLE, "var(name)", "创建变量", 1, True, 0.5),
            Primitive("const", "const", PrimitiveType.CONSTANT, "const(value)", "常量值", 0, True, 0.3),
            Primitive("input", "input", PrimitiveType.INPUT, "input()", "读取输入", 0, True, 0.5),

            # 基本操作
            Primitive("add", "add", PrimitiveType.OPERATION, "add(a, b)", "加法", 2, False, 1.0),
            Primitive("sub", "sub", PrimitiveType.OPERATION, "sub(a, b)", "减法", 2, False, 1.0),
            Primitive("mul", "mul", PrimitiveType.OPERATION, "mul(a, b)", "乘法", 2, False, 1.0),
            Primitive("div", "div", PrimitiveType.OPERATION, "div(a, b)", "除法", 2, False, 1.2),

            # 条件操作
            Primitive("eq", "eq", PrimitiveType.CONDITION, "eq(a, b)", "等于判断", 2, False, 0.8),
            Primitive("gt", "gt", PrimitiveType.CONDITION, "gt(a, b)", "大于判断", 2, False, 0.8),
            Primitive("lt", "lt", PrimitiveType.CONDITION, "lt(a, b)", "小于判断", 2, False, 0.8),
            Primitive("if", "if", PrimitiveType.CONDITION, "if(cond, then, else)", "条件分支", 3, False, 1.5),

            # 循环操作
            Primitive("loop", "loop", PrimitiveType.LOOP, "loop(n, body)", "循环执行", 2, False, 2.0),

            # 输出
            Primitive("output", "output", PrimitiveType.OUTPUT, "output(value)", "输出结果", 1, True, 0.5),
        ]

        for prim in default_primitives:
            self.register_primitive(prim)

    def register_primitive(self, primitive: Primitive) -> None:
        """注册原语"""
        self._primitives[primitive.id] = primitive

    def get_primitive(self, primitive_id: str) -> Optional[Primitive]:
        """获取原语"""
        return self._primitives.get(primitive_id)

    def get_all_primitives(self) -> list[Primitive]:
        """获取所有原语"""
        return list(self._primitives.values())

    def get_primitives_by_type(self, type: PrimitiveType) -> list[Primitive]:
        """按类型获取原语"""
        return [p for p in self._primitives.values() if p.type == type]

    def get_terminal_primitives(self) -> list[Primitive]:
        """获取终止原语"""
        return [p for p in self._primitives.values() if p.is_terminal]

    def get_non_terminal_primitives(self) -> list[Primitive]:
        """获取非终止原语"""
        return [p for p in self._primitives.values() if not p.is_terminal]

    def create_program_tree(
        self,
        root_id: Optional[str] = None,
        max_depth: int = 5,
        depth: int = 0,
    ) -> ProgramTree:
        """创建随机程序树"""
        import random
        
        tree = ProgramTree()
        non_terminals = self.get_non_terminal_primitives()
        terminals = self.get_terminal_primitives()

        if root_id:
            root_prim = self.get_primitive(root_id)
        else:
            can_use_non_terminal = max_depth > 1 and non_terminals
            
            if can_use_non_terminal:
                root_prim = random.choice(non_terminals)
            elif terminals:
                root_prim = random.choice(terminals)
            elif non_terminals:
                root_prim = random.choice(non_terminals)
            else:
                root_prim = None

        tree.root = root_prim

        if root_prim and max_depth > 1 and not root_prim.is_terminal:
            for i in range(root_prim.arity):
                remaining_depth = max_depth - 1
                if remaining_depth >= 1:
                    child = self.create_program_tree(max_depth=remaining_depth, depth=depth + 1)
                    tree.add_child(child)

        return tree

    def validate_program(self, tree: ProgramTree) -> tuple[bool, list[str]]:
        """验证程序树的有效性"""
        errors = []
        is_valid = True

        if tree.root is None:
            return False, ["程序树为空"]

        if not self._validate_node(tree, errors):
            is_valid = False

        return is_valid, errors

    def _validate_node(self, node: ProgramTree, errors: list[str]) -> bool:
        """验证单个节点"""
        if node.root is None:
            errors.append("节点无根原语")
            return False

        valid = True
        if not node.children and not node.root.is_terminal:
            errors.append(f"非终止原语 {node.root.name} 缺少子节点")
            valid = False

        if len(node.children) > node.root.arity:
            errors.append(f"原语 {node.root.name} 子节点数 ({len(node.children)}) 超过 arity ({node.root.arity})")
            valid = False

        for child in node.children:
            if not self._validate_node(child, errors):
                valid = False

        return valid


class ProgramSynthesizer:
    """
    程序合成器
    
    使用 MCTS 搜索算法合成满足输入输出样例的程序。
    """

    def __init__(
        self,
        library: Optional[PrimitiveLibrary] = None,
        max_depth: int = 5,
        max_iterations: int = 1000,
    ):
        self.library = library or PrimitiveLibrary()
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self._best_program: Optional[ProgramTree] = None
        self._best_score: float = float('-inf')

    def synthesize(
        self,
        examples: list[tuple[Any, Any]],
        max_iterations: Optional[int] = None,
    ) -> Optional[ProgramTree]:
        """
        合成程序
        
        Args:
            examples: 输入输出样例对 [(input, output), ...]
            max_iterations: 最大迭代次数
        
        Returns:
            最佳程序树
        """
        iterations = max_iterations or self.max_iterations
        
        self._best_program = None
        self._best_score = float('-inf')

        for i in range(iterations):
            # 生成候选程序
            candidate = self._generate_candidate()
            
            # 在样例上评估
            score = self._evaluate_program(candidate, examples)
            candidate.score = score

            # 更新最优
            if score > self._best_score:
                self._best_score = score
                self._best_program = candidate

            # 提前终止条件
            if score >= len(examples):
                break

        return self._best_program

    def _generate_candidate(self) -> ProgramTree:
        """生成候选程序"""
        return self.library.create_program_tree(max_depth=self.max_depth)

    def _evaluate_program(
        self,
        program: ProgramTree,
        examples: list[tuple[Any, Any]],
    ) -> float:
        """评估程序在样例上的表现"""
        correct = 0

        for input_val, expected_output in examples:
            try:
                result = self._run_program(program, input_val)
                if result == expected_output:
                    correct += 1
            except Exception as e:
                _logger.debug("_evaluate_program 操作失败: %s", e)

        return correct

    def _run_program(self, program: ProgramTree, input_val: Any) -> Any:
        """运行程序（简化解释器）"""
        # 简化实现：直接返回输入
        # 实际实现需要完整的程序解释器
        return input_val

    def get_best_program(self) -> Optional[ProgramTree]:
        """获取最佳程序"""
        return self._best_program

    def get_best_score(self) -> float:
        """获取最佳分数"""
        return self._best_score


def load_primitive_library(config_path: Optional[str] = None) -> PrimitiveLibrary:
    """
    从配置文件加载原语库
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        原语库实例
    """
    import yaml
    from pathlib import Path

    config = {}
    if config_path:
        path = Path(config_path)
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

    return PrimitiveLibrary(config)
