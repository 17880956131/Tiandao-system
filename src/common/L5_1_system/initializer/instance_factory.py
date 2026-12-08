from __future__ import annotations
from common.L3_0_base import BaseModule

import inspect
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, Type


logger = logging.getLogger(__name__)


@dataclass
class InstanceCreationError(Exception):
    """实例创建错误"""
    module_key: str
    message: str

    def __str__(self):
        return f"实例创建失败 [{self.module_key}]: {self.message}"


class InstanceFactory(BaseModule):
    """专门负责对象实例化"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)

    def create_instance(self, module_info: 'ModuleInfo',
                       init_args: Dict[str, Any]) -> Optional[Any]:
        """创建实例"""
        if module_info.exported_class is None:
            return None

        cls_or_func = module_info.exported_class

        if init_args and self._args_match_signature(cls_or_func, init_args):
            try:
                return cls_or_func(**init_args)
            except Exception as e:
                self.logger.warning(f"实例化失败 {module_info.module_key}: {e}")

        try:
            return cls_or_func()
        except Exception as e:
            self.logger.warning(f"无参数实例化失败 {module_info.module_key}: {e}")
            return None

    def _args_match_signature(self, cls_or_func: Type, init_args: Dict[str, Any]) -> bool:
        """检查参数是否匹配签名"""
        try:
            sig = inspect.signature(cls_or_func)
            params = sig.parameters

            for key in init_args:
                if key not in params:
                    return False

            for param in params.values():
                if param.kind in (inspect.Parameter.VAR_POSITIONAL,
                                inspect.Parameter.VAR_KEYWORD):
                    return True

            return len(init_args) <= len(params)
        except Exception:
            return False
