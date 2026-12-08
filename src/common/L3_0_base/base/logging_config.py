# -*- coding: utf-8 -*-
"""统一日志配置 — P2-3 日志轮转

使用方式:
    from common.L3_0_base.base.logging_config import configure_logging
    configure_logging()  # 应用启动时调用一次

特性:
    - 按时间轮转 (每日)
    - 按大小轮转 (单文件最大 10MB)
    - 保留最近 30 天日志
    - 控制台输出 + 文件输出
    - 不同模块可设置不同日志级别
"""
from __future__ import annotations

import logging
import logging.handlers
import os
from common.L1_0_definitions.brand import get_env_var
from common.L1_0_definitions.strict_init import handle_init_error
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def get_log_dir() -> Path:
    """获取日志目录，优先级: 环境变量 > 项目根目录/logs"""
    env_log_dir = get_env_var("LOG_DIR")
    if env_log_dir:
        return Path(env_log_dir)
    # 项目根目录
    root = Path(__file__).parent.parent.parent.parent.parent  # src/common/L3_0_base/base/ -> Tiandao-system/
    return root / "logs"


def configure_logging(
    level: str = "INFO",
    log_dir: Optional[Path] = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 30,
    console: bool = True,
    json_format: bool = False,
) -> None:
    """配置统一日志

    Args:
        level: 根日志级别
        log_dir: 日志目录，默认 logs/
        max_bytes: 单个日志文件最大字节数
        backup_count: 保留的日志文件数量
        console: 是否输出到控制台
        json_format: 是否使用 JSON 格式
    """
    log_dir = log_dir or get_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)

    # 根日志配置
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 清除已有 handlers
    root_logger.handlers.clear()

    # 格式化器
    if json_format:
        try:
            import json
            class JsonFormatter(logging.Formatter):
                def format(self, record):
                    return json.dumps({
                        "ts": datetime.utcnow().isoformat(),
                        "level": record.levelname,
                        "logger": record.name,
                        "msg": record.getMessage(),
                        "file": record.filename,
                        "line": record.lineno,
                    })
            formatter = JsonFormatter()
        except Exception as e:  # noqa: BLE001
            handle_init_error("logging_json_formatter", e)
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
            )
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

    # 文件 handler (按大小轮转)
    log_file = log_dir / "tiandao.log"
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)  # 文件记录所有级别
    root_logger.addHandler(file_handler)

    # 错误日志单独文件
    error_file = log_dir / "error.log"
    error_handler = logging.handlers.RotatingFileHandler(
        error_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    error_handler.setFormatter(formatter)
    error_handler.setLevel(logging.ERROR)
    root_logger.addHandler(error_handler)

    # 控制台 handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        root_logger.addHandler(console_handler)

    # 第三方库日志级别控制
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    root_logger.info("日志系统初始化完成: log_dir=%s, level=%s", log_dir, level)


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的日志器"""
    return logging.getLogger(name)


# 便捷函数
def log_exception(logger: logging.Logger, msg: str, exc: Exception) -> None:
    """记录异常详情"""
    logger.error("%s: %s", msg, exc, exc_info=True)