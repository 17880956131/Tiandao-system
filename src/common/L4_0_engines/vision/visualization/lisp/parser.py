# -*- coding: utf-8 -*-
"""
LISP风格架构编码解析器
支持将LISP格式的遗传编码解析为模型架构
"""

import re
from typing import List, Any, Dict
from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


class LISPParser(BaseModule):
    """LISP风格架构编码解析器"""

    def __init__(self):
        self.logger = None

    def parse(self, code: str) -> List[Any]:
        """解析LISP风格的架构编码

        Args:
          code: LISP风格的架构编码字符串

        Returns:
          解析后的抽象语法树(AST)
        """
        # 移除注释和多余空格
        code = re.sub(r';.*', '', code)  # 移除注释
        code = code.replace('\n', ' ')  # 移除换行
        code = ' '.join(code.split())  # 移除多余空格

        # 标记化
        tokens = re.findall(r'\(|\)|[^\s()]+', code)

        # 递归解析
        def parse_recursive(tokens):
            if not tokens:
                return []

            token = tokens.pop(0)
            if token == '(':
                expr = []
                while tokens and tokens[0] != ')':
                    expr.append(parse_recursive(tokens))
                tokens.pop(0)  # 移除 ')
                return expr
            else:
                # 尝试转换为数字
                try:
                    return int(token) if '.' not in token else float(token)
                except Exception as e:
                    _logger.warning("parse_recursive 执行失败: %s", e)
                    return token

        return parse_recursive(tokens)

    def ast_to_gene_sequence(self, ast: List[Any]) -> List[Dict[str, Any]]:
        """将AST转换为基因序列格式

        Args:
          ast: 抽象语法树

        Returns:
          基因序列
        """
        gene_sequence = []
        layer_counter = 1

        # 如果最外层是Sequential,取其子层
        if ast and isinstance(ast, list) and len(ast) > 0:
            if isinstance(ast[0], list) and len(ast[0]) > 0 and ast[0][0] == 'Sequential':
                layers = ast[0][1:]
            elif ast[0] == 'Sequential':
                layers = [x for x in ast[1:] if isinstance(x, list)]
            else:
                layers = [x for x in ast if isinstance(x, list)]
        else:
            layers = [x for x in ast if isinstance(x, list)]

        # 转换每一层
        for i, layer_ast in enumerate(layers):
            if isinstance(layer_ast, list):
                layer_type = layer_ast[0]
                params = layer_ast[1:]

                # 根据层类型构建参数
                layer_params = {}

                if layer_type == 'Conv2d':
                    if len(params) >= 4:
                        layer_params = {
                            'filters': params[1],  # out_channels
                            'kernel_size': params[2],
                            'in_channels': params[0],
                            'stride': params[3]
                        }
                elif layer_type == 'MaxPool2d':
                    if len(params) >= 2:
                        layer_params = {
                            'pool_size': params[0],
                            'kernel_size': params[0],
                            'stride': params[1]
                        }
                elif layer_type == 'Linear':
                    if len(params) >= 2:
                        layer_params = {
                            'units': params[1],  # out_features
                            'in_features': params[0],
                            'out_features': params[1]
                        }

                # 创建层描述
                layer_desc = {
                    'type': layer_type.lower(),
                    'parameters': layer_params,
                    'id': layer_counter
                }
                gene_sequence.append(layer_desc)
                layer_counter += 1

        # 添加连接关系
        for i in range(1, len(gene_sequence)):
            conn_desc = {
                'from_layer': i,
                'to_layer': i + 1,
                'type': 'direct'
            }
            gene_sequence.append(conn_desc)

        return gene_sequence

    def slice_architecture(self, ast: List[Any], start_idx: int, end_idx: int) -> List[Any]:
        if ast and isinstance(ast, list) and len(ast) > 0:
            if isinstance(ast[0], list) and len(ast[0]) > 0 and ast[0][0] == 'Sequential':
                layers = ast[0][1:]
            elif ast[0] == 'Sequential':
                layers = [x for x in ast[1:] if isinstance(x, list)]
            else:
                layers = [x for x in ast if isinstance(x, list)]
        else:
            layers = [x for x in ast if isinstance(x, list)]
        return layers[start_idx:end_idx]

    def get_layer_names(self, ast: List[Any]) -> List[str]:
        """获取所有层的名称

        Args:
          ast: 抽象语法树

        Returns:
          层名称列表
        """
        layer_names = []

        # 如果最外层是Sequential,取其子层
        if ast and isinstance(ast[0], list) and ast[0][0] == 'Sequential':
            layers = ast[0][1:]
        else:
            layers = ast

        for layer_ast in layers:
            if isinstance(layer_ast, list):
                layer_names.append(layer_ast[0])

        return layer_names

    def validate_architecture(self, code: str) -> bool:
        """验证架构编码的有效性

        Args:
          code: LISP风格的架构编码字符串

        Returns:
          是否有效
        """
        try:
            ast = self.parse(code)
            if not ast:
                return False

            # 检查是否以Sequential开始
            if not (isinstance(ast, list) and len(ast) > 0 and len(ast[0]) > 0):
                return False
            has_sequential = (isinstance(ast[0], list) and ast[0][0] == 'Sequential') or ast[0] == 'Sequential'
            if not has_sequential:
                return False

            # 检查括号是否匹配
            open_count = code.count('(')
            close_count = code.count(')')
            if open_count != close_count:
                return False

            # 检查是否至少有一个层
            n_layers = len([x for x in ast if isinstance(x, list)])
            if ast[0] == 'Sequential':
                n_layers = len([x for x in ast[1:] if isinstance(x, list)])
            if n_layers <= 1:
                return False

            return True
        except Exception as e:
            _logger.warning("validate_architecture 执行失败: %s", e)
            return False
