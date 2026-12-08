# -*- coding: utf-8 -*-
"""
天道系统日志配置
"""

import os
import logging


_logger = logging.getLogger(__name__)
def _resolve_project_root() -> str:
    current = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        parent = os.path.dirname(current)
        if os.path.exists(os.path.join(parent, "configs", "launcher_config.json")):
            return parent
        if os.path.exists(os.path.join(parent, "configs", "module_integration.yaml")):
            return parent
        current = parent
    fallback = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )))
    return fallback


def _resolve_logs_dir() -> str:
    try:
        from common.L2_0_tools.path.manager import get_logs_path
        return os.path.join(get_logs_path(), "system")
    except ImportError as e:
        _logger.debug("_resolve_logs_dir 操作失败: %s", e)
    logs_dir = os.path.join(_resolve_project_root(), "logs", "system")
    return logs_dir


def setup_logging():
    """设置日志配置"""
    LOGS_DIR = _resolve_logs_dir()
    os.makedirs(LOGS_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(LOGS_DIR, 'tiandao.log'))
        ]
    )
    return logging.getLogger(__name__)
