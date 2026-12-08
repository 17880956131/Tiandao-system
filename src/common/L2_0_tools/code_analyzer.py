# -*- coding: utf-8 -*-
"""代码分析器模块 - Code Analyzer"""

import ast
import os
from typing import Dict, Any


from common.L2_0_tools.tools_core.tool_base import ToolBase
class CodeAnalyzer(ToolBase):
    """代码分析器:静态分析Python代码质量"""

    def __init__(self, target_dir: str = '.'):
        self.target_dir = target_dir
        self.issues = []
        self.stats = {
            'total_files': 0,
            'total_lines': 0,
            'total_functions': 0,
            'total_classes': 0,
            'issues_found': 0,
        }

    def analyze_file(self, file_path: str) -> Dict[str, Any]:
        """分析单个文件"""
        result = {
            'file_path': file_path,
            'issues': [],
            'functions': [],
            'classes': [],
            'imports': [],
            'lines': 0,
        }

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()
                result['lines'] = len(source.splitlines())

            tree = ast.parse(source)

            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    result['functions'].append(node.name)
                elif isinstance(node, ast.ClassDef):
                    result['classes'].append(node.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        result['imports'].append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        result['imports'].append(node.module)

            self._check_complexity(tree, result)
            self._check_naming(source, result)

        except SyntaxError as e:
            result['issues'].append({
                'type': 'syntax_error',
                'message': str(e),
                'line': e.lineno,
            })
        except Exception as e:
            result['issues'].append({
                'type': 'parse_error',
                'message': str(e)
            })

        return result

    def analyze_all(self) -> Dict[str, Any]:
        """分析所有文件"""
        all_results = {}
        self.issues = []
        self.stats = {
            'total_files': 0,
            'total_lines': 0,
            'total_functions': 0,
            'total_classes': 0,
            'issues_found': 0
        }

        for root, dirs, files in os.walk(self.target_dir):
            for file in files:
                if file.endswith('.py'):
                    file_path = os.path.join(root, file)
                    result = self.analyze_file(file_path)
                    all_results[file_path] = result

                    self.stats['total_files'] += 1
                    self.stats['total_lines'] += result['lines']
                    self.stats['total_functions'] += len(result['functions'])
                    self.stats['total_classes'] += len(result['classes'])
                    self.stats['issues_found'] += len(result['issues'])
                    self.issues.extend(result['issues'])

        return all_results

    def _check_complexity(self, tree: ast.AST, result: Dict[str, Any]):
        """检查代码复杂度"""
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                complexity = self._calculate_complexity(node)
                if complexity > 10:
                    result['issues'].append({
                        'type': 'high_complexity',
                        'function': node.name,
                        'complexity': complexity,
                        'line': node.lineno,
                    })

    def _calculate_complexity(self, node: ast.FunctionDef) -> int:
        """计算函数复杂度"""
        complexity = 1
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler)):
                complexity += 1
        return complexity

    def _check_naming(self, source: str, result: Dict[str, Any]):
        """检查命名规范"""

    def get_report(self) -> Dict[str, Any]:
        """获取分析报告"""
        return {
            'stats': self.stats,
            'issues': self.issues[:100],
        }
