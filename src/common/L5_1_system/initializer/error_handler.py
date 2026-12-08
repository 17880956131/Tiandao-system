from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from collections import defaultdict
from typing import Dict, Any, Optional

from .config_loader import ConfigError
from .discovery import ModuleImportError
from .resolver import DependencyResolutionError
from .instance_factory import InstanceCreationError


logger = logging.getLogger(__name__)


class InitializationError(Exception):
    """初始化错误基类"""
    pass


class ErrorHandler(BaseModule):
    """统一错误处理器"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.error_counts = defaultdict(int)

    def handle_error(self, error: Exception, context: str):
        """处理错误"""
        self.error_counts[type(error).__name__] += 1

        error_type = type(error).__name__
        if isinstance(error, ConfigError):
            self.logger.error(f"配置错误 [{context}]: {error}")
        elif isinstance(error, ModuleImportError):
            self.logger.warning(f"模块导入失败 [{context}]: {error}")
        elif isinstance(error, DependencyResolutionError):
            self.logger.error(f"依赖解析失败 [{context}]: {error}")
        elif isinstance(error, InstanceCreationError):
            self.logger.warning(f"实例创建失败 [{context}]: {error}")
        else:
            self.logger.error(f"未知错误 [{context}]: {error}")

    def get_error_summary(self) -> Dict[str, int]:
        """获取错误统计"""
        return dict(self.error_counts)

    def reset_error_counts(self):
        """重置错误计数"""
        self.error_counts.clear()
