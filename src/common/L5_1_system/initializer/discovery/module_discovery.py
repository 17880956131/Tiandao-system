from __future__ import annotations
from typing import Any
from common.L3_0_base import BaseModule

import importlib
import logging
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Type


logger = logging.getLogger(__name__)


@dataclass
class ModuleInfo:
    """模块信息"""
    module_key: str
    python_path: str
    module: Any
    exported_class: Optional[Type] = None
    exports: List[str] = None
    aliases: 'Any' = None
    dependencies: 'Any' = None
    description: 'Any' = None
    extra: 'Any' = None
    module_id: 'Any' = None
    module_type: 'Any' = None
    parent_id: 'Any' = None
    compatible_versions: 'Any' = None
    created_at: 'Any' = None
    input_dim: 'Any' = None
    output_dim: 'Any' = None
    param_shapes: 'Any' = None
    version: 'Any' = None

    def __post_init__(self):
        if self.exports is None:
            self.exports = []


@dataclass
class ModuleImportError(Exception):
    """模块导入错误"""
    module_key: str
    python_path: str
    message: str

    def __str__(self):
        return f"无法导入模块 {self.module_key} ({self.python_path}): {self.message}"


class ModuleDiscoveryL552(BaseModule):
    """专门负责模块的发现和导入"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self._import_cache: Dict[str, Any] = {}

    def import_module(self, python_path: str) -> Any:
        """导入模块，带缓存"""
        if python_path in self._import_cache:
            return self._import_cache[python_path]

        try:
            module = importlib.import_module(python_path)
            self._import_cache[python_path] = module
            return module
        except ImportError as e:
            raise ModuleImportError(python_path, python_path, str(e))

    def find_exported_class(self, module: Any, export_names: List[str]) -> Optional[Type]:
        """在模块中查找导出的类"""
        for export_name in export_names:
            if not hasattr(module, export_name):
                continue

            cls_or_func = getattr(module, export_name)
            if isinstance(cls_or_func, type):
                return cls_or_func

        return None

    def discover_module_info(self, module_key: str, config: Dict[str, Any]) -> ModuleInfo:
        """发现模块信息"""
        python_path = config.get("python_path", "")
        exports = config.get("exports", [])

        module = self.import_module(python_path)
        exported_class = self.find_exported_class(module, exports)

        return ModuleInfo(
            module_key=module_key,
            python_path=python_path,
            module=module,
            exported_class=exported_class,
            exports=exports
        )

    def clear_cache(self):
        """清除导入缓存"""
        self._import_cache.clear()


# [阶段5 修复] 兼容别名 — __init__.py 导入 ModuleDiscovery,
# 实际类名为 ModuleDiscoveryL552,添加别名保持兼容
ModuleDiscovery = ModuleDiscoveryL552
