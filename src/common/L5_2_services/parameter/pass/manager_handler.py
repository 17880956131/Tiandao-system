"""
参数传递管理器 - 处理器相关

包含前端API处理、后台路由转换、系统模块参数、验证规则等处理器逻辑
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L4_0_engines.modeling.parameters.manager import ParameterValidationError

_logger = get_logger("param_manager")


class ParameterPassHandlerMixin(BaseModule):
    """
    参数处理器混合类

    提供前端/后台/系统模块的参数处理方法
    """

    # ══════════════════════════════════════════════════════════════════════════
    # 前端 API 参数处理
    # ══════════════════════════════════════════════════════════════════════════

    def get_frontend_endpoint(self, name: str) -> Optional[Dict[str, Any]]:
        """获取前端 API 端点配置"""
        return self._config.get("frontend", {}).get(name)

    def validate_frontend(self, endpoint_name: str,
                          params: Dict[str, Any]) -> Dict[str, Any]:
        """
        验证并规范化前端 API 输入参数

        Args:
            endpoint_name: API 端点名称（如 "chat", "camera_status"）
            params: 原始参数（来自 request.json）

        Returns:
            验证并填充默认值后的参数字典

        Raises:
            ParameterValidationError: 参数验证失败
        """
        endpoint = self.get_frontend_endpoint(endpoint_name)
        if endpoint is None:
            raise ParameterValidationError(f"未知的API端点: {endpoint_name}")

        input_schema = endpoint.get("input", [])
        if not isinstance(input_schema, list):
            return params or {}

        validated = {}

        for field_def in input_schema:
            name = field_def.get("name")
            if not name:
                continue

            raw_value = params.get(name) if params else None

            # 必填检查
            if raw_value is None:
                if field_def.get("required", False):
                    if "default" not in field_def:
                        raise ParameterValidationError(
                            f"缺少必填参数: {name}", field=name
                        )
                    raw_value = field_def["default"]
                else:
                    if "default" in field_def:
                        raw_value = field_def["default"]

            # 类型转换
            if raw_value is not None:
                field_type = field_def.get("type", "string")
                try:
                    raw_value = self._cast_value(raw_value, field_type)
                except (ValueError, TypeError) as e:
                    raise ParameterValidationError(
                        f"参数 {name} 类型错误: 期望 {field_type}, 得到 {type(raw_value).__name__}",
                        field=name,
                        value=raw_value
                    ) from e

                # 范围检查
                if "min" in field_def and isinstance(raw_value, (int, float)):
                    if raw_value < field_def["min"]:
                        if field_def.get("transform") == "clamp":
                            raw_value = field_def["min"]
                        else:
                            raise ParameterValidationError(
                                f"参数 {name} 小于最小值 {field_def['min']}",
                                field=name, value=raw_value
                            )
                if "max" in field_def and isinstance(raw_value, (int, float)):
                    if raw_value > field_def["max"]:
                        if field_def.get("transform") == "clamp":
                            raw_value = field_def["max"]
                        else:
                            raise ParameterValidationError(
                                f"参数 {name} 大于最大值 {field_def['max']}",
                                field=name, value=raw_value
                            )
                if "min_length" in field_def and isinstance(raw_value, str):
                    if len(raw_value) < field_def["min_length"]:
                        raise ParameterValidationError(
                            f"参数 {name} 长度不足（最小{field_def['min_length']}字符）",
                            field=name, value=raw_value
                        )
                if "max_length" in field_def and isinstance(raw_value, str):
                    if len(raw_value) > field_def["max_length"]:
                        raise ParameterValidationError(
                            f"参数 {name} 超过最大长度 {field_def['max_length']}",
                            field=name, value=raw_value
                        )

            validated[name] = raw_value

        self._record_audit("frontend_validate", endpoint_name, validated)
        return validated

    def build_frontend_response(self, endpoint_name: str,
                                data: Dict[str, Any],
                                error: str = None) -> Dict[str, Any]:
        """
        构建标准前端 API 响应

        Args:
            endpoint_name: API 端点名称
            data: 返回数据
            error: 错误信息（如果有）

        Returns:
            标准化响应字典
        """
        wrapper = self._config.get("global", {}).get("response_wrapper", {})
        status_field = wrapper.get("status_field", "status")
        data_field = wrapper.get("data_field", "data")
        error_field = wrapper.get("error_field", "error")
        ok_value = wrapper.get("ok_value", "ok")
        err_value = wrapper.get("error_value", "error")

        response = {}
        response[status_field] = err_value if error else ok_value
        if error:
            response[error_field] = error
        else:
            response[data_field] = data

        self._record_audit("frontend_response", endpoint_name, data)
        return response

    def get_frontend_api_spec(self) -> Dict[str, Any]:
        """获取所有前端 API 的完整规格（供前端动态生成请求）"""
        frontend = self._config.get("frontend", {})

        spec = {}
        for name, endpoint in frontend.items():
            if not isinstance(endpoint, dict):
                continue
            spec[name] = {
                "path": endpoint.get("path", ""),
                "method": endpoint.get("method", "GET"),
                "description": endpoint.get("description", ""),
                "input": endpoint.get("input", []),
                "output": endpoint.get("output", {}),
            }

        return spec

    # ══════════════════════════════════════════════════════════════════════════
    # 后台 / 主模型 参数传递
    # ══════════════════════════════════════════════════════════════════════════

    def get_backend_endpoint(self, name: str) -> Optional[Dict[str, Any]]:
        """获取后台路由配置"""
        return self._config.get("backend", {}).get(name)

    def transform_to_backend(self, backend_name: str,
                             frontend_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        将前端参数转换为后台/模型期望的输入格式

        基于 bus_routing 和 backend.input 的 transform 规则

        Args:
            backend_name: 后台端点名称
            frontend_params: 已验证的前端参数

        Returns:
            后台期望的参数字典
        """
        endpoint = self.get_backend_endpoint(backend_name)
        if endpoint is None:
            return frontend_params

        input_schema = endpoint.get("input", [])
        if not isinstance(input_schema, list):
            return frontend_params

        routing = self._find_routing_for_backend(backend_name)

        transformed = {}
        for field_def in input_schema:
            name = field_def.get("name")
            if not name:
                continue

            source = field_def.get("source")
            if source and "." in source:
                source_value = self._resolve_source_path(source, frontend_params)
                if source_value is not None:
                    transformed[name] = source_value
                    continue

            if "default" in field_def:
                transformed[name] = field_def["default"]
            elif name in frontend_params:
                transformed[name] = frontend_params[name]
            elif field_def.get("required", False):
                transformed[name] = None

        if routing and "transform" in routing:
            for src_key, dst_key in routing["transform"].items():
                if src_key in frontend_params:
                    self._set_by_path(transformed, dst_key, frontend_params[src_key])

        self._record_audit("backend_transform", backend_name, transformed)
        return transformed

    def route_backend(self, backend_name: str, params: Dict[str, Any]) -> Any:
        """
        调用后台处理器（基于配置中的 routing 字段）

        会动态导入 handler 属性中声明的模块和方法

        Args:
            backend_name: 后台端点名称
            params: 后台输入参数

        Returns:
            处理器返回值
        """
        endpoint = self.get_backend_endpoint(backend_name)
        if endpoint is None:
            raise ParameterValidationError(f"未知的后台端点: {backend_name}")

        routing = endpoint.get("routing", {})
        handler = routing.get("handler")
        if not handler:
            raise ParameterValidationError(f"后台端点 {backend_name} 未配置 handler")

        try:
            import importlib
            module_path, method_part = handler.rsplit(":", 1)

            module = importlib.import_module(module_path)

            if "." in method_part:
                class_name, method_name = method_part.split(".", 1)
                cls = getattr(module, class_name, None)
                if cls is None:
                    raise ParameterValidationError(f"找不到类: {class_name} in {module_path}")
                instance = self._get_module_singleton(module, class_name)
                if instance is not None:
                    method = getattr(instance, method_name, None)
                    if callable(method):
                        start_time = time.time()
                        result = method(**params)
                        latency_ms = (time.time() - start_time) * 1000
                        self._record_audit(
                            "backend_route", backend_name,
                            {"latency_ms": latency_ms, "success": True}
                        )
                        return result

            func = getattr(module, method_part, None)
            if func is None:
                raise ParameterValidationError(
                    f"模块中找不到方法: {method_part} in {module_path}"
                )

            start_time = time.time()
            result = func(**params)
            latency_ms = (time.time() - start_time) * 1000
            self._record_audit(
                "backend_route", backend_name,
                {"latency_ms": latency_ms, "success": True}
            )
            return result

        except ImportError as e:
            _logger.error("[ParamManager] 导入模块失败: %s", e)
            raise ParameterValidationError(f"导入模块失败: {e}")
        except Exception as e:
            _logger.error("[ParamManager] 后台调用失败: %s", e)
            raise

    # ══════════════════════════════════════════════════════════════════════════
    # 系统层参数传递
    # ══════════════════════════════════════════════════════════════════════════

    def get_system_module(self, name: str) -> Optional[Dict[str, Any]]:
        """获取系统模块配置"""
        return self._config.get("system", {}).get(name)

    def validate_system_params(self, module_name: str, section: str,
                               params: Dict[str, Any]) -> Dict[str, Any]:
        """验证系统模块参数"""
        module = self.get_system_module(module_name)
        if module is None:
            return params or {}

        if "." in section:
            parts = section.split(".")
            sub = module
            for p in parts:
                sub = sub.get(p, {}) if isinstance(sub, dict) else {}
            schema = sub.get("input", []) if isinstance(sub, dict) else []
        else:
            schema = module.get(section, {}).get("input", []) if isinstance(module, dict) else []

        if not isinstance(schema, list) or not params:
            return params or {}

        validated = dict(params)
        for field_def in schema:
            name = field_def.get("name")
            if not name or name in validated:
                continue
            if field_def.get("required") and "default" in field_def:
                validated[name] = field_def["default"]
            elif not field_def.get("required") and "default" in field_def and name not in validated:
                validated[name] = field_def["default"]

        return validated

    # ══════════════════════════════════════════════════════════════════════════
    # 验证规则
    # ══════════════════════════════════════════════════════════════════════════

    def get_validation_rule(self, rule_name: str) -> Optional[List[Dict[str, Any]]]:
        """获取验证规则"""
        return self._config.get("validation_rules", {}).get(rule_name)

    def apply_validation_rule(self, rule_name: str,
                              value: Any) -> Tuple[bool, Any, str]:
        """
        应用验证规则

        Returns:
            (是否通过, 转换后的值, 错误消息)
        """
        rules = self.get_validation_rule(rule_name)
        if not rules:
            return True, value, ""

        current_value = value
        for rule in rules:
            if not isinstance(rule, dict):
                continue

            rule_type = rule.get("rule")

            if rule_type == "not_empty":
                if current_value is None or (isinstance(current_value, str) and not current_value.strip()):
                    return False, current_value, rule.get("message", "值不能为空")

            elif rule_type == "max_length" and isinstance(current_value, str):
                max_len = rule.get("value", 1000)
                if len(current_value) > max_len:
                    return False, current_value, rule.get("message", f"超过最大长度{max_len}")

            elif rule_type == "strip_whitespace" and rule.get("transform") and isinstance(current_value, str):
                current_value = current_value.strip()

            elif rule_type == "range" and isinstance(current_value, (int, float)):
                min_v = rule.get("min")
                max_v = rule.get("max")
                if min_v is not None and current_value < min_v:
                    if rule.get("transform") == "clamp":
                        current_value = min_v
                    else:
                        return False, current_value, f"低于最小值{min_v}"
                if max_v is not None and current_value > max_v:
                    if rule.get("transform") == "clamp":
                        current_value = max_v
                    else:
                        return False, current_value, f"超过最大值{max_v}"

            elif rule_type == "is_array":
                if not isinstance(current_value, (list, tuple)):
                    return False, current_value, rule.get("message", "必须是数组")

            elif rule_type == "length" and isinstance(current_value, (list, tuple)):
                expected_len = rule.get("value", 0)
                if len(current_value) != expected_len:
                    return False, current_value, rule.get("message", f"长度必须为{expected_len}")

            elif rule_type == "normalize" and isinstance(current_value, (list, tuple)):
                try:
                    import numpy as np
                    arr = np.array(current_value, dtype=float)
                    norm = np.linalg.norm(arr)
                    if norm > 0:
                        current_value = (arr / norm).tolist()
                except Exception as e:
                    _logger.debug("apply_validation_rule 操作失败: %s", e)

        return True, current_value, ""

    # ══════════════════════════════════════════════════════════════════════════
    # 前端组件配置
    # ══════════════════════════════════════════════════════════════════════════

    def get_frontend_component_config(self, component: str) -> Dict[str, Any]:
        """获取前端组件配置"""
        return self._config.get("frontend_components", {}).get(component, {})

    def get_poll_interval(self, component: str, panel_name: str,
                          default_ms: int = 3000) -> int:
        """获取组件的轮询间隔"""
        comp_cfg = self.get_frontend_component_config(component)
        intervals = comp_cfg.get("poll_intervals", {}) if isinstance(comp_cfg, dict) else {}
        return intervals.get(panel_name, default_ms) if isinstance(intervals, dict) else default_ms

    # ══════════════════════════════════════════════════════════════════════════
    # 缓存 TTL
    # ══════════════════════════════════════════════════════════════════════════

    def get_cache_ttl(self, endpoint_path: str) -> Optional[int]:
        """获取 API 端点的缓存 TTL（毫秒）"""
        caching = self._config.get("caching", {}).get("endpoints", {})
        return caching.get(endpoint_path, {}).get("ttl") if isinstance(caching, dict) else None
