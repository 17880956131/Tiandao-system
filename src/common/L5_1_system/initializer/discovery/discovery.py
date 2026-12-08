# -*- coding: utf-8 -*-
"""
模块发现系统 - Module Discovery System

负责自动发现项目中的所有模块
"""

import os
import importlib
import inspect
import logging

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class ModuleDiscoveryL517(BaseModule):
    """
    模块发现器

    自动扫描项目目录，发现所有带有 @register_module 装饰器的类
    """

    def __init__(self):
        self.discovered_modules = {}

    def discover(self, base_path: str = None):
        """
        自动发现模块

        :param base_path: 基础路径，默认为项目根目录
        :return: 发现的模块字典
        """
        if base_path is None:
            base_path = os.path.join(os.path.dirname(__file__), "..", "..")

        logger.info("开始自动发现模块: %s", base_path)

        # 遍历目录结构
        for root, dirs, files in os.walk(base_path):
            # 跳过隐藏目录和测试目录
            dirs[:] = [d for d in dirs if not d.startswith(
                '.') and d != '__pycache__' and d != 'tests']

            for file in files:
                if file.endswith('.py') and file != '__init__.py':
                    # 计算相对路径
                    rel_path = os.path.relpath(root, base_path)
                    module_path = os.path.join(
                        rel_path, file[:-3]).replace(os.sep, '.')

                    # 跳过 tests 和 examples
                    if 'tests' in module_path or 'examples' in module_path:
                        continue

                    # 尝试导入模块
                    try:
                        module = importlib.import_module(module_path)

                        # 查找带有 @register_module 装饰器的类
                        for name, obj in inspect.getmembers(module):
                            if inspect.isclass(obj):
                                # 检查是否有注册标记
                                if hasattr(obj, '_tiandao_module_info'):
                                    info = obj._tiandao_module_info
                                    module_name = info.get(
                                        'name', name.lower())

                                    self.discovered_modules[module_name] = {
                                        'class_type': obj,
                                        'info': info,
                                        'module_path': module_path
                                    }
                                    logger.debug("发现模块: %s", module_name)

                    except Exception as e:
                        # 忽略导入错误（可能是缺少依赖）
                        logger.debug("跳过模块 %s: %s", module_path, e)

        logger.info("模块发现完成，共发现 %s 个模块", len(self.discovered_modules))
        return self.discovered_modules

    def get_discovered_modules(self):
        """获取发现的模块列表"""
        return self.discovered_modules

    def list_discovered(self):
        """列出所有发现的模块"""
        print("\n=== 已发现模块 ===")
        for name, info in self.discovered_modules.items():
            cat = info['info'].get('category', 'unknown')
            desc = info['info'].get('description', '')
            print(
                f"  ✅ {name} [{cat.value if hasattr(cat, 'value') else cat}]: {desc}")


def create_module_discovery() -> ModuleDiscoveryL517:
    """创建模块发现器"""
    return ModuleDiscoveryL517()


# [阶段5 修复] 兼容别名 — __init__.py 导入 ModuleDiscovery,
# 实际类名为 ModuleDiscoveryL517,添加别名保持兼容
ModuleDiscovery = ModuleDiscoveryL517
