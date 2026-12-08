# -*- coding: utf-8 -*-
"""
Tiandao 服务基础层 - 统一服务适配器模式

参考架构：docs/services/architectures/SERVICE_ARCHITECTURE.md
"""

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.service.service_types import (
    ServiceStatus, ServiceErrorCode, ServiceHealth,
)

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
import time
import logging


ErrorCode = ServiceErrorCode


@dataclass
class ServiceResponse:
    """统一响应格式"""
    success: bool
    data: Optional[Any] = None
    error: Optional[str] = None
    error_code: ErrorCode = ErrorCode.SUCCESS
    timestamp: float = field(default_factory=time.time)
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "error_code": self.error_code.value,
            "timestamp": self.timestamp,
            "request_id": self.request_id,
            "metadata": self.metadata
        }


class BaseService(ABC, BaseModule):
    """
    统一服务适配器基类

    所有服务必须继承此类，实现标准接口：
    - initialize(): 服务初始化
    - process(): 同步处理请求
    - cleanup(): 资源清理
    - get_health(): 健康状态检查
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.status = ServiceStatus.UNINITIALIZED
        self.logger = logging.getLogger(self.__class__.__name__)
        self._start_time: Optional[float] = None
        self._request_count: int = 0
        self._error_count: int = 0

    @abstractmethod
    def initialize(self) -> bool:
        """
        初始化服务

        Returns:
            是否初始化成功
        """
        pass

    @abstractmethod
    def process(self, data: Dict[str, Any]) -> ServiceResponse:
        """
        处理请求

        Args:
            data: 请求数据

        Returns:
            统一响应格式
        """
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """清理服务资源"""
        pass

    def get_health(self) -> ServiceHealth:
        """
        获取健康状态

        Returns:
            健康状态对象
        """
        return ServiceHealth(
            status=self.status,
            available=self.status == ServiceStatus.READY,
            uptime=time.time() - self._start_time if self._start_time else 0.0,
            last_check=time.time(),
            details={
                "request_count": self._request_count,
                "error_count": self._error_count,
                "error_rate": (
                    self._error_count / self._request_count
                    if self._request_count > 0 else 0.0
                )
            }
        )

    def _validate_params(
        self,
        data: Dict[str, Any],
        required_fields: list
    ) -> Optional[str]:
        """验证必需参数"""
        for field_name in required_fields:
            if field_name not in data:
                return f"缺少必需参数: {field_name}"
            if data[field_name] is None:
                return f"参数 {field_name} 不能为空"
        return None

    def _wrap_error(
        self,
        error: Exception,
        error_code: ErrorCode = ErrorCode.INTERNAL_ERROR
    ) -> ServiceResponse:
        """统一错误包装"""
        self._error_count += 1
        self.logger.error(f"服务错误 [{error_code.value}]: {error}")
        return ServiceResponse(
            success=False,
            error=str(error),
            error_code=error_code
        )

    def _wrap_success(
        self,
        data: Any,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ServiceResponse:
        """统一成功响应"""
        self._request_count += 1
        return ServiceResponse(
            success=True,
            data=data,
            metadata=metadata or {}
        )

    async def process_async(self, data: Dict[str, Any]) -> ServiceResponse:
        """
        异步处理请求（可选实现）

        默认实现调用同步方法，子类可重写
        """
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.process, data)

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False
