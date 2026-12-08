# -*- coding: utf-8 -*-
"""
路径扫描器 - 处理模块和测试文件的自动扫描
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os
import logging
from pathlib import Path
from typing import List, Dict
from .registry import PathRegistry

from common.L1_0_definitions.constants.path_constants import PATH_MAPPINGS_FILE, SRC_DIR


class PathScanner(ToolBase):
    """路径扫描器"""

    def __init__(self, registry: PathRegistry):
        self.logger = logging.getLogger('PathScanner')
        self.registry = registry

    def scan_modules(self, base_dir: str = None, detect_new_only: bool = True) -> List[str]:
        """扫描项目目录,自动发现新模块"""
        if base_dir is None:
            base_dir = str(SRC_DIR)
        
        self.logger.info("开始扫描模块: %s", base_dir)

        base_path = Path(base_dir)
        if not base_path.exists():
            self.logger.error("扫描目录不存在: %s", base_dir)
            return []

        new_modules = []
        for module_path in base_path.rglob("*.py"):
            if "__pycache__" in str(module_path):
                continue

            relative_path = module_path.relative_to(base_path)
            module_name = str(relative_path).replace(
                os.path.sep, ".").replace(".py", "")

            if detect_new_only and module_name in self.registry.path_mappings:
                continue

            if self.registry.register(module_name, str(module_path.parent)):
                new_modules.append(module_name)

        self.logger.info("模块扫描完成,发现 %s 个新模块", len(new_modules))
        return new_modules

    def scan_test_files(self, base_dir: str = "tests", detect_new_only: bool = True) -> List[str]:
        """扫描测试文件,自动发现新测试"""
        self.logger.info("开始扫描测试文件: %s", base_dir)

        base_path = Path(base_dir)
        if not base_path.exists():
            self.logger.error("扫描目录不存在: %s", base_dir)
            return []

        new_test_files = []
        for test_path in base_path.rglob("test_*.py"):
            if "__pycache__" in str(test_path):
                continue

            relative_path = test_path.relative_to(base_path)
            test_name = str(relative_path).replace(
                os.path.sep, "_").replace(".py", "")
            test_key = f"test_{test_name}"

            if detect_new_only and test_key in self.registry.path_mappings:
                continue

            if self.registry.register(test_key, str(test_path)):
                new_test_files.append(test_name)

        self.logger.info("测试文件扫描完成,发现 %s 个新测试文件", len(new_test_files))
        return new_test_files

    def get_new_modules(self, base_dir: str = "src") -> List[str]:
        """获取新增加的模块"""
        return self.scan_modules(base_dir, detect_new_only=True)

    def get_new_test_files(self, base_dir: str = "tests") -> List[str]:
        """获取新增加的测试文件"""
        return self.scan_test_files(base_dir, detect_new_only=True)

    def get_system_test_paths(self) -> Dict[str, str]:
        """获取系统测试的路径"""
        system_test_paths = {}
        for key, path in self.registry.path_mappings.items():
            if key.startswith("test_system_"):
                system_test_paths[key] = str(path)
        return system_test_paths

    def sync_with_project(self) -> Dict[str, List[str]]:
        """与项目同步,检测并注册新增加的模块和测试文件"""
        self.logger.info("开始与项目同步")

        new_modules = self.get_new_modules()
        new_test_files = self.get_new_test_files()

        self.logger.info("同步完成,发现 %s 个新模块和 %s 个新测试文件", len(new_modules), len(new_test_files))

        return {
            "new_modules": new_modules,
            "new_test_files": new_test_files
        }

    def auto_update_mappings(self, config_file: str = None):
        """自动更新路径映射配置文件"""
        if config_file is None:
            config_file = str(PATH_MAPPINGS_FILE)
        
        self.logger.info("开始自动更新路径映射配置: %s", config_file)

        self.scan_modules()
        self.scan_test_files()

        self.registry.save(config_file)

        self.logger.info("路径映射配置更新完成")

    def get_module_path(self, module_name: str) -> str:
        """获取模块路径"""
        return self.registry.get_mapped(module_name)

    def get_test_path(self, test_name: str) -> str:
        """获取测试文件路径"""
        return self.registry.get_mapped(f"test_{test_name}")
