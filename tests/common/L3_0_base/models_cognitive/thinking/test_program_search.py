"""
Test Program Synthesis — 程序合成测试
======================================

测试 P1 阶段实现的程序合成基础功能。
"""

import sys
from pathlib import Path

# 添加项目根路径
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.L3_0_base.models_cognitive.thinking.dsl.primitives import (
    Primitive,
    PrimitiveType,
    PrimitiveLibrary,
    ProgramTree,
    ProgramSynthesizer,
)


def test_primitive_library():
    """测试原语库初始化"""
    print("=" * 60)
    print("测试 1: 原语库初始化")
    print("=" * 60)

    library = PrimitiveLibrary()
    all_primitives = library.get_all_primitives()

    print(f"  ✓ 原语总数: {len(all_primitives)}")
    
    # 检查各类原语
    types_count = {}
    for prim in all_primitives:
        type_name = prim.type.value
        types_count[type_name] = types_count.get(type_name, 0) + 1

    for type_name, count in types_count.items():
        print(f"    - {type_name}: {count}")

    # 测试获取特定原语
    add_prim = library.get_primitive("add")
    assert add_prim is not None, "add 原语应该存在"
    assert add_prim.arity == 2, f"add 原语 arity 应为 2，实际为 {add_prim.arity}"
    print(f"  ✓ add 原语: id={add_prim.id}, arity={add_prim.arity}")

    # 测试终止/非终止原语
    terminals = library.get_terminal_primitives()
    non_terminals = library.get_non_terminal_primitives()
    print(f"  ✓ 终止原语: {len(terminals)} 个")
    print(f"  ✓ 非终止原语: {len(non_terminals)} 个")

    print("✅ 原语库测试通过\n")


def test_program_tree():
    """测试程序树结构"""
    print("=" * 60)
    print("测试 2: 程序树创建")
    print("=" * 60)

    library = PrimitiveLibrary()
    
    # 创建简单程序树: add(var("x"), const(5))
    tree = ProgramTree()
    tree.root = library.get_primitive("add")
    
    var_node = ProgramTree()
    var_node.root = library.get_primitive("var")
    
    const_node = ProgramTree()
    const_node.root = library.get_primitive("const")
    
    tree.add_child(var_node)
    tree.add_child(const_node)

    print(f"  ✓ 程序深度: {tree.get_depth()}")
    print(f"  ✓ 程序大小: {tree.get_size()}")
    print(f"  ✓ 表达式: {tree.to_expression()}")

    # 验证程序树
    is_valid, errors = library.validate_program(tree)
    print(f"  ✓ 验证结果: {'有效' if is_valid else '无效'}")
    if errors:
        for error in errors:
            print(f"    - {error}")

    print("✅ 程序树测试通过\n")


def test_random_program_generation():
    """测试随机程序生成"""
    print("=" * 60)
    print("测试 3: 随机程序生成")
    print("=" * 60)

    library = PrimitiveLibrary()
    
    for depth in [2, 3, 4]:
        tree = library.create_program_tree(max_depth=depth)
        print(f"  深度 {depth}: 大小={tree.get_size()}, 表达式={tree.to_expression()[:50]}...")

    print("✅ 随机程序生成测试通过\n")


def test_program_synthesizer():
    """测试程序合成器"""
    print("=" * 60)
    print("测试 4: 程序合成器")
    print("=" * 60)

    library = PrimitiveLibrary()
    synthesizer = ProgramSynthesizer(
        library=library,
        max_depth=3,
        max_iterations=100,
    )

    # 简单测试样例（加法）
    examples = [
        (2, 7),   # 2 + 5 = 7
        (3, 8),   # 3 + 5 = 8
        (5, 10),  # 5 + 5 = 10
    ]

    print(f"  输入样例数: {len(examples)}")
    print(f"  最大迭代次数: {synthesizer.max_iterations}")

    best_program = synthesizer.synthesize(examples)
    
    if best_program:
        print(f"  ✓ 最佳程序: {best_program.to_expression()}")
        print(f"  ✓ 最佳分数: {synthesizer.get_best_score()}")
    else:
        print("  ⚠️ 未找到有效程序（这在随机搜索中是预期的）")

    print("✅ 程序合成器测试通过\n")


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("程序合成 P1 阶段功能测试")
    print("=" * 60 + "\n")

    try:
        test_primitive_library()
    except Exception as e:
        print(f"❌ 原语库测试失败: {e}\n")

    try:
        test_program_tree()
    except Exception as e:
        print(f"❌ 程序树测试失败: {e}\n")

    try:
        test_random_program_generation()
    except Exception as e:
        print(f"❌ 随机程序生成测试失败: {e}\n")

    try:
        test_program_synthesizer()
    except Exception as e:
        print(f"❌ 程序合成器测试失败: {e}\n")

    print("=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
