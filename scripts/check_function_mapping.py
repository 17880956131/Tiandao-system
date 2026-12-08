#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能映射查询工具（增强版）
用于检查功能是否已有实现，避免重复实现，集成概念相似度检测

使用方法：
    python scripts/check_function_mapping.py --query="你的功能描述"
    python scripts/check_function_mapping.py --list-all
    python scripts/check_function_mapping.py --check-duplicate="功能名"
    python scripts/check_function_mapping.py --check-concepts="认知矩阵"
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Optional

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))


# 核心概念列表（用于特殊检测）
CORE_CONCEPTS = [
    "认知", "cognitive", "cognition",
    "矩阵", "matrix", "matrices",
    "意识", "consciousness",
    "注意力", "attention", "attn",
    "记忆", "memory", "memories",
    "递归", "recursive", "recursion",
    "循环", "loop", "loops",
    "波动", "wave", "waves",
    "追踪", "track", "tracker", "tracking",
    "目标", "target",
    "SNN", "脉冲", "spiking",
    "量子", "quantum",
    "元认知", "meta cognition", "meta_cognition",
    "世界模型", "world model", "world_model"
]


def load_function_aliases():
    """加载功能别名映射"""
    try:
        from common.L2_0_tools.function.aliases.data import FUNCTION_ALIASES
        return FUNCTION_ALIASES
    except ImportError:
        try:
            from common.L4_0_engines.infra.module_id import FUNCTION_ALIASES
            return FUNCTION_ALIASES
        except ImportError as e:
            print(f"❌ 无法导入 FUNCTION_ALIASES: {e}")
            return {}


def search_function_mapping(query: str, aliases: Dict[str, List[str]]) -> List[Dict]:
    """搜索功能映射
    
    Args:
        query: 查询关键词
        aliases: 功能别名字典
        
    Returns:
        匹配的功能列表
    """
    query_lower = query.lower()
    results = []
    
    for func_name, func_aliases in aliases.items():
        # 检查函数名本身
        if query_lower in func_name.lower():
            results.append({
                'function_name': func_name,
                'aliases': func_aliases,
                'match_type': 'exact_name'
            })
            continue
        
        # 检查别名
        for alias in func_aliases:
            if query_lower in alias.lower():
                results.append({
                    'function_name': func_name,
                    'aliases': func_aliases,
                    'match_type': 'alias_match',
                    'matched_alias': alias
                })
                break
    
    return results


def check_core_concepts(query: str) -> List[str]:
    """检查查询是否包含核心概念
    
    Args:
        query: 查询字符串
        
    Returns:
        匹配的核心概念列表
    """
    query_lower = query.lower()
    matched = []
    
    for concept in CORE_CONCEPTS:
        if concept.lower() in query_lower:
            matched.append(concept)
    
    return matched


def check_duplicate_functions(function_name: str, aliases: Dict[str, List[str]]) -> Dict:
    """检查是否有重复的功能实现
    
    Args:
        function_name: 功能名称
        aliases: 功能别名字典
        
    Returns:
        检查结果
    """
    query_lower = function_name.lower()
    
    # 首先在映射中查找
    for func_name, func_aliases in aliases.items():
        if query_lower == func_name.lower():
            return {
                'exists': True,
                'function_name': func_name,
                'aliases': func_aliases,
                'message': f"✅ 功能 '{function_name}' 已在功能映射表中注册"
            }
        
        # 检查别名
        for alias in func_aliases:
            if query_lower == alias.lower():
                return {
                    'exists': True,
                    'function_name': func_name,
                    'aliases': func_aliases,
                    'message': f"⚠️ 功能 '{function_name}' 是现有功能 '{func_name}' 的别名"
                }
    
    return {
        'exists': False,
        'function_name': function_name,
        'message': f"❌ 功能 '{function_name}' 未在映射表中找到，可能是新功能"
    }


def list_all_mappings(aliases: Dict[str, List[str]]):
    """列出所有功能映射"""
    print("\n" + "=" * 80)
    print("📋 所有已注册的功能映射")
    print("=" * 80)
    
    # 分类显示
    categories = {
        "核心基础设施": ["tool_registry", "api_gateway", "security_defense", "monitoring", "path_management"],
        "模型与训练": ["training", "model_management", "unified_world_model"],
        "多模态系统": ["multimodal_fusion", "vla_system", "concept_graph", "cross_modal_attention", "unified_vision"],
        "认知系统": ["cognition", "cognitive_matrix", "recursive_cognition", "target_matrix_tracker", 
                   "meta_cognition", "snn_cognition", "quantum_cognition"],
        "其他功能": []
    }
    
    # 分配功能到类别
    categorized = {cat: [] for cat in categories}
    for func_name in aliases.keys():
        found = False
        for cat, cat_funcs in categories.items():
            if func_name in cat_funcs:
                categorized[cat].append(func_name)
                found = True
                break
        if not found:
            categorized["其他功能"].append(func_name)
    
    # 显示
    for cat, funcs in categorized.items():
        if funcs:
            print(f"\n📂 {cat}")
            for func_name in funcs:
                func_aliases = aliases[func_name]
                print(f"   • {func_name}")
                print(f"     别名: {', '.join(func_aliases[:3])}", end="")
                if len(func_aliases) > 3:
                    print(f" ... (+{len(func_aliases) - 3} 更多)")
                else:
                    print()
    
    print("\n" + "=" * 80)
    print(f"总计: {len(aliases)} 个功能类别")
    print("=" * 80)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='功能映射查询工具 - 检查功能是否已有实现',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --query="认知矩阵"
  %(prog)s --query="多模态融合"
  %(prog)s --list-all
  %(prog)s --check-duplicate="视觉识别"
  %(prog)s --check-concepts="认知意识矩阵"
        """
    )
    
    parser.add_argument('--query', '-q', type=str,
                       help='查询功能关键词')
    parser.add_argument('--list-all', '-l', action='store_true',
                       help='列出所有功能映射')
    parser.add_argument('--check-duplicate', '-c', type=str,
                       help='检查功能是否重复')
    parser.add_argument('--check-concepts', '-C', type=str,
                       help='检查是否包含核心概念并给出警告')
    
    args = parser.parse_args()
    
    # 加载功能映射
    aliases = load_function_aliases()
    
    if not aliases:
        print("❌ 未能加载功能映射表")
        sys.exit(1)
    
    # 执行查询
    if args.list_all:
        list_all_mappings(aliases)
    elif args.check_duplicate:
        result = check_duplicate_functions(args.check_duplicate, aliases)
        print("\n" + "=" * 80)
        print("🔍 功能重复检查结果")
        print("=" * 80)
        print(f"\n{result['message']}")
        if result['exists']:
            print(f"\n功能名称: {result['function_name']}")
            print(f"别名列表: {', '.join(result['aliases'][:10])}", end="")
            if len(result['aliases']) > 10:
                print(f" ... (+{len(result['aliases']) - 10} 更多)")
            else:
                print()
        print("\n" + "=" * 80)
    elif args.check_concepts:
        print("\n" + "=" * 80)
        print(f"🎯 核心概念检测: '{args.check_concepts}'")
        print("=" * 80)
        
        matched_concepts = check_core_concepts(args.check_concepts)
        
        if matched_concepts:
            print(f"\n⚠️ 检测到 {len(matched_concepts)} 个核心概念:")
            for concept in matched_concepts:
                print(f"   • {concept}")
            
            print("\n🔴 重要提示:")
            print("   这些是高风险重复概念，在继续之前请先运行概念相似度检测:")
            print("   python scripts/detect_similar_concepts.py --dir src/common/L4_1_models/cognitive")
            
            # 同时进行功能映射查询
            results = search_function_mapping(args.check_concepts, aliases)
            if results:
                print(f"\n📋 相关功能映射 ({len(results)} 个):")
                for i, result in enumerate(results, 1):
                    print(f"   {i}. {result['function_name']}")
        else:
            print("\n✅ 未检测到核心概念")
        
        print("\n" + "=" * 80)
    elif args.query:
        # 首先检查核心概念
        matched_concepts = check_core_concepts(args.query)
        
        print("\n" + "=" * 80)
        print(f"🔍 查询结果: '{args.query}'")
        print("=" * 80)
        
        if matched_concepts:
            print(f"\n⚠️ 检测到核心概念: {', '.join(matched_concepts)}")
            print("   建议同时运行概念相似度检测:")
            print("   python scripts/detect_similar_concepts.py --dir src/common/L4_1_models/cognitive")
        
        results = search_function_mapping(args.query, aliases)
        
        if results:
            print(f"\n找到 {len(results)} 个相关功能:\n")
            for i, result in enumerate(results, 1):
                print(f"{i}. {result['function_name']}")
                print(f"   匹配类型: {result['match_type']}")
                if 'matched_alias' in result:
                    print(f"   匹配别名: {result['matched_alias']}")
                print(f"   所有别名: {', '.join(result['aliases'][:5])}", end="")
                if len(result['aliases']) > 5:
                    print(f" ... (+{len(result['aliases']) - 5} 更多)")
                else:
                    print()
                print()
        else:
            print(f"\n❌ 未找到与 '{args.query}' 相关的功能")
            print("💡 建议:")
            print("   1. 检查是否有拼写错误")
            print("   2. 尝试使用不同的关键词")
            print("   3. 使用 --list-all 查看所有可用功能")
            if matched_concepts:
                print("   4. 运行概念相似度检测检查是否有相似实现")
        
        print("=" * 80)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
