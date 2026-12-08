# -*- coding: utf-8 -*-
"""
数据处理器基类 — 文件扫描、清洗、转换类模块的统一骨架

提取天洁(TianJieScanner)等数据处理模块的共同模式：
- 配置加载
- 文件扫描
- 阈值管理
- 报告生成

用法:
    class TianJieScanner(BaseDataProcessor):
        def __init__(self):
            super().__init__("tian_jie_scanner")
            self._init_config("cleansing.yaml")
            self._init_thresholds({"split_threshold_mb": 500})
"""

from __future__ import annotations

import os
from common.L1_0_definitions.brand import get_env_var
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule


import logging
_logger = logging.getLogger(__name__)
class BaseDataProcessor(BaseModule):
    """数据处理器基类

    提供数据处理类模块共有的基础设施：
    - 配置加载与管理
    - 阈值管理
    - 文件扫描辅助
    - 报告生成
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._config: Dict[str, Any] = {}
        self._thresholds: Dict[str, float] = {}
        self._project_root: str = ""
        self._init_config()

    def _find_project_root(self) -> str:
        """查找项目根目录 — 锚定到权威 PROJECT_ROOT，避免 CWD 落在 src/ 时污染源码仓"""
        candidates = [
            get_env_var("ROOT", ""),
            str(PROJECT_ROOT),
        ]
        for c in candidates:
            if c and os.path.isdir(os.path.join(c, "src", "systems")):
                return c
        return str(PROJECT_ROOT)

    def _resolve_config_path(self, config_name: str) -> str:
        """解析配置路径 — P327 优先走配置路由，路由不可用时降级为 configs/ 根目录

        配置文件迁移到子目录后（如 configs/common/desktop/cleansing.yaml），
        只要路由表已登记，调用方无需改路径；路由缺失时保留旧的根目录回退（L8 自护）。
        """
        base = config_name
        if base.endswith((".yaml", ".yml")):
            base = base.rsplit(".", 1)[0]
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            routed = _get_cfg(base, required=False)
            if routed:
                return routed
        except Exception as e:
            _logger.debug("_resolve_config_path 操作失败: %s", e)
        root = self._project_root or self._find_project_root()
        return os.path.join(root, "configs", f"{base}.yaml")

    def _load_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        """加载配置文件

        Args:
            config_path: 配置文件路径，None则使用默认路径（路由优先）

        Returns:
            配置字典
        """
        if self._project_root == "":
            self._project_root = self._find_project_root()

        if config_path is None:
            config_path = self._resolve_config_path(self.name)

        if config_path and os.path.exists(config_path):
            try:
                import yaml
                with open(config_path, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
            except Exception as e:
                self.logger.warning("配置加载失败: %s", e)
                return {}
        return {}

    def _init_config(self, config_name: str = None) -> None:
        """初始化配置

        Args:
            config_name: 配置文件名，不含路径
        """
        if config_name:
            config_path = self._resolve_config_path(config_name)
            self._config = self._load_config(config_path)
        else:
            self._config = self._load_config()

    def _init_thresholds(self, defaults: Dict[str, float]) -> None:
        """初始化阈值配置

        Args:
            defaults: 默认阈值字典
        """
        thresholds_cfg = self._config.get("thresholds", {})
        for name, default in defaults.items():
            self._thresholds[name] = thresholds_cfg.get(name, default)

    def _get_threshold(self, name: str) -> float:
        """获取阈值

        Args:
            name: 阈值名称

        Returns:
            阈值值
        """
        return self._thresholds.get(name, 0.0)

    def _scan_files(self, directory: str, patterns: List[str],
                     recursive: bool = True) -> List[str]:
        """扫描目录中的文件

        Args:
            directory: 目录路径
            patterns: 文件扩展名列表
            recursive: 是否递归扫描

        Returns:
            文件路径列表
        """
        results = []
        if not os.path.isdir(directory):
            return results

        for root, _, files in os.walk(directory):
            for f in files:
                if any(f.endswith(pattern) for pattern in patterns):
                    results.append(os.path.join(root, f))
            if not recursive:
                break
        return results

    def get_processor_report(self) -> Dict[str, Any]:
        """生成处理器报告

        Returns:
            报告字典
        """
        return {
            "module": self.name,
            "initialized": self._initialized,
            "healthy": self.is_healthy(),
            "config_loaded": len(self._config) > 0,
            "thresholds": dict(self._thresholds),
            "project_root": self._project_root,
            "stats": {
                "call_count": self._stats.call_count,
                "error_count": self._stats.error_count,
                "avg_time_ms": round(self._stats.avg_time_ms, 2),
            },
        }