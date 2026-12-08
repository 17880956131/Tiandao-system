#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重复功能检查工具
扫描项目代码，检查是否有重复实现的功能

使用方法：
    python scripts/check_duplicate_functions.py
    python scripts/check_duplicate_functions.py --verbose
"""

import os
import sys
import ast
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))


def load_function_aliases():
    """加载功能别名映射"""
    try:
        from common.L5_0_core.core.module_id import FUNCTION_ALIASES
        return FUNCTION_ALIASES
    except ImportError as e:
        print(f"❌ 无法导入 FUNCTION_ALIASES: {e}")
        return {}


def scan_python_files(directory: str, exclude_dirs: List[str] = None) -> List[Path]:
    """扫描目录中的所有Python文件
    
    Args:
        directory: 要扫描的目录
        exclude_dirs: 要排除的目录列表
        
    Returns:
        Python文件路径列表
    """
    if exclude_dirs is None:
        exclude_dirs = ['__pycache__', '.git', 'node_modules', '.venv', 'venv', 'tests']
    
    python_files = []
    for root, dirs, files in os.walk(directory):
        # 过滤排除的目录
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        
        for file in files:
            if file.endswith('.py') and not file.startswith('test_'):
                python_files.append(Path(root) / file)
    
    return python_files


def extract_class_and_function_names(file_path: Path) -> Tuple[List[str], List[str]]:
    """从Python文件中提取类和函数名
    
    Args:
        file_path: Python文件路径
        
    Returns:
        (类名列表, 函数名列表)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 解析AST
        tree = ast.parse(content)
        
        classes = []
        functions = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, ast.FunctionDef) and not node.name.startswith('_'):
                functions.append(node.name)
        
        return classes, functions
    
    except Exception as e:
        return [], []


def find_function_implementations(
    python_files: List[Path],
    aliases: Dict[str, List[str]]
) -> Dict[str, List[Tuple[Path, str]]]:
    """查找功能实现
    
    Args:
        python_files: Python文件列表
        aliases: 功能别名映射
        
    Returns:
        功能到实现文件的映射
    """
    implementations = defaultdict(list)
    
    for file_path in python_files:
        classes, functions = extract_class_and_function_names(file_path)
        
        # 检查每个类名和函数名
        all_names = set(classes + functions)
        
        for name in all_names:
            name_lower = name.lower()
            
            # 在所有别名中查找匹配
            for func_key, func_aliases in aliases.items():
                for alias in func_aliases:
                    alias_lower = alias.lower()
                    
                    # 完全匹配
                    if name_lower == alias_lower:
                        implementations[func_key].append((file_path, name))
                        break
                    # 部分匹配（包含关系）
                    elif len(name_lower) > 5 and len(alias_lower) > 5:
                        if name_lower in alias_lower or alias_lower in name_lower:
                            implementations[func_key].append((file_path, name))
                            break
    
    return implementations


def check_for_duplicates(implementations: Dict[str, List[Tuple[Path, str]]]) -> Dict[str, List]:
    """检查重复实现
    
    Args:
        implementations: 功能实现映射
        
    Returns:
        重复实现报告
    """
    duplicates = {}
    
    for func_key, impl_list in implementations.items():
        # 如果有多个实现
        if len(impl_list) > 1:
            # 按文件名分组
            files = {}
            for file_path, name in impl_list:
                file_key = str(file_path)
                if file_key not in files:
                    files[file_key] = []
                files[file_key].append(name)
            
            # 如果有多个文件实现了同一功能
            if len(files) > 1:
                duplicates[func_key] = {
                    'implementations': impl_list,
                    'file_count': len(files),
                    'files': files
                }
    
    return duplicates


def generate_report(duplicates: Dict[str, Dict], aliases: Dict[str, List[str]]) -> str:
    """生成重复检查报告
    
    Args:
        duplicates: 重复实现字典
        aliases: 功能别名映射
        
    Returns:
        报告文本
    """
    lines = []
    lines.append("\n" + "=" * 80)
    lines.append("🔍 功能重复检查报告")
    lines.append("=" * 80)
    
    if not duplicates:
        lines.append("\n✅ 未发现重复的功能实现！")
        lines.append("=" * 80)
        return "\n".join(lines)
    
    lines.append(f"\n⚠️ 发现 {len(duplicates)} 个功能存在重复实现:\n")
    
    for i, (func_key, info) in enumerate(sorted(duplicates.items()), 1):
        lines.append(f"\n{i}. 功能: {func_key}")
        
        # 显示别名
        if func_key in aliases:
            lines.append(f"   别名: {', '.join(aliases[func_key][:5])}")
        if len(aliases[func_key]) > 5:
            lines.append(f"        ... (+{len(aliases[func_key]) - 5} 更多)")
        
        lines.append(f"   重复文件数: {info['file_count']}")
        lines.append("   实现位置:")
        
        for file_path, names in info['files'].items():
            rel_path = Path(file_path).relative_to(project_root)
            lines.append(f"     - {rel_path}")
            lines.append(f"       类/函数: {', '.join(names)}")
        
        lines.append("   💡 建议: 检查这些实现是否可以合并或共享")
    
    lines.append("\n" + "=" * 80)
    lines.append(f"总计: {len(duplicates)} 个功能存在重复")
    lines.append("=" * 80)
    
    return "\n".join(lines)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='重复功能检查工具 - 检查项目中的重复实现',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='显示详细信息')
    parser.add_argument('--directory', '-d', type=str,
                       default='src',
                       help='要检查的目录 (默认: src)')
    parser.add_argument('--no-color', action='store_true',
                       help='不使用颜色输出')
    
    args = parser.parse_args()
    
    print("🔍 正在扫描项目文件...")
    
    # 加载功能别名
    aliases = load_function_aliases()
    
    if not aliases:
        print("❌ 未能加载功能映射表")
        sys.exit(1)
    
    print(f"✅ 已加载 {len(aliases)} 个功能映射")
    
    # 扫描Python文件
    scan_dir = project_root / args.directory
    if not scan_dir.exists():
        print(f"❌ 目录不存在: {scan_dir}")
        sys.exit(1)
    
    python_files = scan_python_files(str(scan_dir))
    print(f"✅ 找到 {len(python_files)} 个Python文件")
    
    if args.verbose:
        print("\n📁 扫描的文件列表:")
        for f in sorted(python_files)[:10]:
            print(f"  - {f.relative_to(project_root)}")
        if len(python_files) > 10:
            print(f"  ... 还有 {len(python_files) - 10} 个文件")
    
    # 查找功能实现
    print("\n🔍 正在分析功能实现...")
    implementations = find_function_implementations(python_files, aliases)
    print(f"✅ 发现 {len(implementations)} 个功能有对应实现")
    
    # 检查重复
    print("🔍 正在检查重复实现...")
    duplicates = check_for_duplicates(implementations)
    
    # 生成报告
    report = generate_report(duplicates, aliases)
    print(report)
    
    # 输出建议
    if duplicates:
        print("\n💡 建议操作:")
        print("   1. 使用 --verbose 查看详细信息")
        print("   2. 检查每个功能的多个实现是否可以合并")
        print("   3. 如果现有实现足够好，删除重复的实现")
        print("   4. 如果需要新功能但已有类似实现，考虑扩展现有功能")


if __name__ == "__main__":
    main()
