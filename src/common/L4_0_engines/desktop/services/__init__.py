# -*- coding: utf-8 -*-
"""服务模块 - 提供应用层服务

子模块:
  - data/        数据抓取与管理 (DataFetcher / DataManager)

根目录文件:
  - base_service.py  服务基类 (BaseService / ServiceStatus / ErrorCode)
  - cache.py         缓存 (ResultCache / ConnectionPool)
  - manager.py       服务管理器 (ServiceManager)
  - os_shell.py      OS Shell
  - security.py      安全 (Validator / Sanitizer / InputValidator)
  - tts_adapter.py   TTS 语音适配器 (TTSVoiceAdapter)
  - datacollect/     数据采集
  - duix/            Duix API
  - social/          社交渠道
  - tianwang/        天网 MCP 网关
  - web/             Web 爬虫
"""

# 懒加载聚合子模块接口
def __getattr__(name):
    if name == "DataManager":
        from .data.manager import DataManager
        return DataManager
    if name in ("FetchSource", "FetchConfig", "FetchResult",
                "PurifyLevel", "PurifiedData", "DataPurifier",
                "DataFetcher", "UnifiedDataPipeline"):
        from . import data as _data
        return getattr(_data, name)
    if name == "ServiceManager":
        from .manager import ServiceManager
        return ServiceManager
    if name in ("BaseService", "ServiceStatus", "ErrorCode",
                "ServiceResponse", "ServiceHealth"):
        from .base_service import BaseService, ServiceStatus, ErrorCode, ServiceResponse, ServiceHealth
        return locals()[name]
    if name in ("ResultCache", "ConnectionPool"):
        from .cache import ResultCache, ConnectionPool
        return locals()[name]
    if name in ("Validator", "Sanitizer", "InputValidator", "rate_limit"):
        from .security import Validator, Sanitizer, InputValidator, rate_limit
        return locals()[name]
    if name in ("TTSVoiceAdapter", "get_tts_adapter"):
        from .tts_adapter import TTSVoiceAdapter, get_tts_adapter
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DataManager",
    "FetchSource", "FetchConfig", "FetchResult", "PurifyLevel", "PurifiedData",
    "DataPurifier", "DataFetcher", "UnifiedDataPipeline",
    "ServiceManager",
    "BaseService", "ServiceStatus", "ErrorCode", "ServiceResponse", "ServiceHealth",
    "ResultCache", "ConnectionPool",
    "Validator", "Sanitizer", "InputValidator", "rate_limit",
    "TTSVoiceAdapter", "get_tts_adapter",
]
