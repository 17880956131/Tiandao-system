"""
参数传递管理器 - 统一管理前端/后台/主模型之间的参数传递

设计原则:
  1. 所有跨模块参数传递必须通过此管理器
  2. 参数格式、验证、转换统一在 parameter_pass.yaml 中声明
  3. 禁止在业务代码中硬编码参数名和默认值

使用方式:
  from common.L5_0_core.parameter_pass_manager import ParameterPassManager, get_param_manager

  # 获取单例
  mgr = get_param_manager()

  # 前端 API 参数验证 + 路由
  valid_params = mgr.validate_frontend("chat", request.json)
  result = mgr.route_frontend("chat", valid_params)

  # 后台到主模型的参数传递
  model_input = mgr.transform_to_backend("model_inference", frontend_params)
  model_output = mgr.route_backend("model_inference", model_input)

  # 获取 API 配置（供前端使用）
  api_config = mgr.get_frontend_api_config()

架构:
  configs/model/parameter_pass.yaml
          ↓ (加载)
  ParameterPassManager
          ↓
  ┌────────────────────────────────────────────────────────┐
  │  验证层:   validate_frontend / validate_backend          │
  │  转换层:   transform_input / transform_output            │
  │  路由层:   route_frontend / route_backend                │
  │  缓存层:   cache_get / cache_set                         │
  │  审计层:   record_transfer / get_audit_log               │
  └────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

# 提升归位记录（2026-07-07，P4-4a）：
#   原位置: common.L2_0_tools.modeling.parameters.parameter.pass.manager
#   新位置: common.L4_0_engines.modeling.parameters.pass.manager  (本文件)
#   原因:   BaseModule 子类是行为类（单例管理器，有完整生命周期），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import yaml

_logger = get_logger("param_manager")


# ─────────────────────────────────────────────────────────────────────────────
# 参数验证异常
# ─────────────────────────────────────────────────────────────────────────────
class ParameterValidationError(Exception):
    """参数验证失败"""

    def __init__(self, message: str, field: str = None, value: Any = None):
        self.field = field
        self.value = value
        self.message = message
        super().__init__(message)


# ─────────────────────────────────────────────────────────────────────────────
# 主管理器
# ─────────────────────────────────────────────────────────────────────────────
class ParameterPassManager(BaseModule):
    """
    参数传递管理器

    统一管理前端/后台/主模型/系统模块间的所有参数传递。
    单例模式。
    """

    _instance: Optional["ParameterPassManager"] = None
    _instance_lock = threading.RLock()

    @classmethod
    def get_instance(cls) -> "ParameterPassManager":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    inst = object.__new__(cls)
                    inst._initialized = False
                    cls._instance = inst
        return cls._instance

    @classmethod
    def reset_instance(cls):
        with cls._instance_lock:
            cls._instance = None

    def __init__(self):
        raise RuntimeError("使用 ParameterPassManager.get_instance() 获取实例")

    # ── 初始化 ─────────────────────────────────────────────────────────

    def initialize(self, config_path: str = None) -> bool:
        """
        初始化参数管理器

        Args:
            config_path: 配置文件路径，默认 configs/model/parameter_pass.yaml

        Returns:
            是否初始化成功
        """
        if self._initialized:
            return True

        self._config: Dict[str, Any] = {}
        self._cache: Dict[str, Tuple[float, Any]] = {}  # (expiry_time, value)
        self._lock = threading.RLock()
        self._audit_log: List[Dict[str, Any]] = []
        self._audit_counter: int = 0
        self._initialized = True

        # 加载配置
        if not self._load_config(config_path):
            _logger.warning("[ParamManager] 配置加载失败，使用空配置模式")

        _logger.info(
            "[ParamManager] ✅ 已初始化 | 前端API:%d 后台路由:%d 系统模块:%d",
            len(self._config.get("frontend", {})),
            len(self._config.get("backend", {})),
            len(self._config.get("system", {})),
        )
        return True

    def _load_config(self, config_path: str = None) -> bool:
        """加载 YAML 配置"""
        if config_path is None:
            config_path = "configs/model/parameter_pass.yaml"

        possible_paths = []
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("parameter_pass", required=False)
            if _routed:
                possible_paths.append(Path(_routed))
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            _logger.debug("_load_config 执行失败: %s", e)
        possible_paths.extend([
            Path(config_path),
            Path.cwd() / config_path,
            Path(__file__).parent.parent.parent / "configs" / "parameter_pass.yaml",
        ])

        for path in possible_paths:
            if path.exists():
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        self._config = yaml.safe_load(f) or {}
                    _logger.info("[ParamManager] 配置已加载: %s", path)
                    return True
                except Exception as e:
                    _logger.error("[ParamManager] 配置解析失败: %s", e)
                    return False

        _logger.warning("[ParamManager] 配置文件不存在: %s", config_path)
        return False

    def is_ready(self) -> bool:
        """管理器是否已就绪"""
        return self._initialized and bool(self._config)

    # ══════════════════════════════════════════════════════════════════════════
    # 前端 API 参数处理
    # ══════════════════════════════════════════════════════════════════════════

    def get_frontend_endpoint(self, name: str) -> Optional[Dict[str, Any]]:
        """获取前端 API 端点配置"""
        return self._config.get("frontend", {}).get(name)

    def validate_frontend(self, endpoint_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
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
                    # 可选但无默认值 - 使用配置中的默认值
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

        # 记录审计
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

        # 尝试从 bus_routing 查找转换规则
        routing = self._find_routing_for_backend(backend_name)

        transformed = {}
        for field_def in input_schema:
            name = field_def.get("name")
            if not name:
                continue

            # 1. 优先使用 source 映射（如 frontend.chat.input.text -> user_input）
            source = field_def.get("source")
            if source and "." in source:
                # 尝试解析 source 路径
                source_value = self._resolve_source_path(source, frontend_params)
                if source_value is not None:
                    transformed[name] = source_value
                    continue

            # 2. 使用默认值
            if "default" in field_def:
                transformed[name] = field_def["default"]
            # 3. 从前端参数找同名
            elif name in frontend_params:
                transformed[name] = frontend_params[name]
            # 4. 必填但无来源，留空让后端决定
            elif field_def.get("required", False):
                transformed[name] = None

        # 应用路由转换表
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

        # 解析 handler: "module.path:ClassName.method" 或 "module.path:function"
        try:
            module_path, method_part = handler.rsplit(":", 1)
            import importlib

            module = importlib.import_module(module_path)

            # 可能包含类名.方法名
            if "." in method_part:
                class_name, method_name = method_part.split(".", 1)
                cls = getattr(module, class_name, None)
                if cls is None:
                    raise ParameterValidationError(f"找不到类: {class_name} in {module_path}")
                # 获取单例（如果模块中暴露了实例）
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
            # 直接是模块方法/函数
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

        # 支持嵌套 section（如 knowledge_graph.injection）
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
    # 缓存管理
    # ══════════════════════════════════════════════════════════════════════════

    def cache_get(self, key: str) -> Optional[Any]:
        """从缓存获取值"""
        with self._lock:
            item = self._cache.get(key)
            if item is None:
                return None
            expiry, value = item
            if time.time() > expiry:
                del self._cache[key]
                return None
            return value

    def cache_set(self, key: str, value: Any, ttl_ms: int = 2000) -> None:
        """设置缓存值"""
        with self._lock:
            self._cache[key] = (time.time() + ttl_ms / 1000.0, value)

    def cache_clear(self, prefix: str = None) -> int:
        """清除缓存，返回清除的条目数"""
        with self._lock:
            if prefix is None:
                count = len(self._cache)
                self._cache.clear()
                return count
            keys = [k for k in self._cache.keys() if k.startswith(prefix)]
            for k in keys:
                del self._cache[k]
            return len(keys)

    def get_cache_ttl(self, endpoint_path: str) -> Optional[int]:
        """获取 API 端点的缓存 TTL（毫秒）"""
        caching = self._config.get("caching", {}).get("endpoints", {})
        return caching.get(endpoint_path, {}).get("ttl") if isinstance(caching, dict) else None

    # ══════════════════════════════════════════════════════════════════════════
    # 验证规则
    # ══════════════════════════════════════════════════════════════════════════

    def get_validation_rule(self, rule_name: str) -> Optional[List[Dict[str, Any]]]:
        """获取验证规则"""
        return self._config.get("validation_rules", {}).get(rule_name)

    def apply_validation_rule(self, rule_name: str, value: Any) -> Tuple[bool, Any, str]:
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
                    _logger.warning("apply_validation_rule 执行失败: %s", e)

        return True, current_value, ""

    # ══════════════════════════════════════════════════════════════════════════
    # 前端组件配置
    # ══════════════════════════════════════════════════════════════════════════

    def get_frontend_component_config(self, component: str) -> Dict[str, Any]:
        """获取前端组件配置"""
        return self._config.get("frontend_components", {}).get(component, {})

    def get_poll_interval(self, component: str, panel_name: str, default_ms: int = 3000) -> int:
        """获取组件的轮询间隔"""
        comp_cfg = self.get_frontend_component_config(component)
        intervals = comp_cfg.get("poll_intervals", {}) if isinstance(comp_cfg, dict) else {}
        return intervals.get(panel_name, default_ms) if isinstance(intervals, dict) else default_ms

    # ══════════════════════════════════════════════════════════════════════════
    # 审计/调试
    # ══════════════════════════════════════════════════════════════════════════

    def _record_audit(self, action: str, target: str, data: Any):
        """记录参数传递审计"""
        if not self._config.get("audit", {}).get("enabled", False):
            return

        with self._lock:
            self._audit_counter += 1
            entry = {
                "id": self._audit_counter,
                "action": action,
                "target": target,
                "timestamp": time.time(),
            }
            # 简单记录数据大小，避免泄露敏感信息
            if isinstance(data, dict):
                entry["size"] = len(str(data))
                entry["keys"] = list(data.keys())[:10]
            elif isinstance(data, (list, str)):
                entry["size"] = len(data)

            self._audit_log.append(entry)
            # 限制日志大小
            if len(self._audit_log) > 500:
                self._audit_log = self._audit_log[-500:]

    def get_audit_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        """获取审计日志（调试用）"""
        with self._lock:
            return list(self._audit_log[-limit:])

    def get_stats(self) -> Dict[str, Any]:
        """获取管理器统计信息"""
        with self._lock:
            return {
                "audit_entries": len(self._audit_log),
                "audit_total": self._audit_counter,
                "cache_entries": len(self._cache),
                "frontend_endpoints": len(self._config.get("frontend", {})),
                "backend_endpoints": len(self._config.get("backend", {})),
                "system_modules": len(self._config.get("system", {})),
            }

    # ══════════════════════════════════════════════════════════════════════════
    # 内部工具方法
    # ══════════════════════════════════════════════════════════════════════════

    def _cast_value(self, value: Any, target_type: str) -> Any:
        """类型转换"""
        type_lower = target_type.lower()

        if type_lower in ("string", "str"):
            return str(value) if value is not None else ""
        elif type_lower in ("integer", "int"):
            if isinstance(value, bool):
                return int(value)
            return int(float(value)) if value is not None else 0
        elif type_lower in ("float", "number", "numeric"):
            return float(value) if value is not None else 0.0
        elif type_lower in ("boolean", "bool"):
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.lower() in ("true", "1", "yes", "on")
            return bool(value)
        elif type_lower in ("array", "list"):
            if isinstance(value, (list, tuple)):
                return list(value)
            return [value] if value is not None else []
        elif type_lower in ("object", "dict", "map"):
            if isinstance(value, dict):
                return value
            return {}
        else:
            return value

    def _resolve_source_path(self, source: str, context: Dict[str, Any]) -> Any:
        """
        解析 source 路径，如 "frontend.chat.input.text"

        优先从 context（前端参数）查找，其次从配置中查找默认值
        """
        parts = source.split(".")

        # 简化规则: 如果 source 形如 "frontend.X.input.Y"，在 context 中查 Y
        if len(parts) >= 3 and parts[-2] == "input":
            key = parts[-1]
            if key in context:
                return context[key]
            # 支持 "frontend.X.input.[a,b,c]" 聚合
            if key.startswith("[") and key.endswith("]"):
                keys = [k.strip() for k in key[1:-1].split(",")]
                result = {}
                for k in keys:
                    if k in context:
                        result[k] = context[k]
                return result if result else None
        # 直接路径匹配 context
        if source in context:
            return context[source]
        # 点号路径: 逐层查找
        current = context
        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None
        return current

    def _find_routing_for_backend(self, backend_name: str) -> Optional[Dict[str, Any]]:
        """在 bus_routing 中找到对应后台端点的转换规则"""
        bus = self._config.get("bus_routing", {})
        if not isinstance(bus, dict):
            return None

        for flow_name, flow_cfg in bus.items():
            if not isinstance(flow_cfg, dict):
                continue
            steps = flow_cfg.get("steps", [])
            if not isinstance(steps, list):
                continue
            for step in steps:
                if not isinstance(step, dict):
                    continue
                to_field = step.get("to", "")
                if backend_name in to_field and "input" in to_field:
                    return step
        return None

    def _set_by_path(self, target: Dict[str, Any], path: str, value: Any):
        """按路径设置嵌套字典值：a.b.c -> {a:{b:{c:value}}}"""
        if not isinstance(target, dict):
            return
        if "." not in path:
            target[path] = value
            return
        parts = path.split(".")
        current = target
        for i, part in enumerate(parts[:-1]):
            if part not in current or not isinstance(current[part], dict):
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value

    def _get_module_singleton(self, module: Any, class_name: str) -> Any:
        """
        从模块中获取单例实例

        策略:
        1. 查找同名字母大写的变量（如 CAMERA_EYE, PERCEPTION_BRIDGE）
        2. 查找小写 + _singleton
        3. 查找 get_instance 方法
        """
        # 常见单例命名模式
        candidate_names = [
            class_name.upper(),  # CAMERA_EYE
            f"{class_name.upper()}_SINGLETON",
            f"_{class_name.lower()}_singleton",
        ]

        for name in candidate_names:
            inst = getattr(module, name, None)
            if inst is not None and not callable(inst):
                return inst

        # 查找 get_instance()
        cls = getattr(module, class_name, None)
        if cls is not None and callable(cls):
            get_inst = getattr(cls, "get_instance", None)
            if callable(get_inst):
                try:
                    return get_inst()
                except Exception as e:
                    _logger.warning("_get_module_singleton 执行失败: %s", e)

        return None


# ─────────────────────────────────────────────────────────────────────────────
# 便捷函数
# ─────────────────────────────────────────────────────────────────────────────

def get_param_manager() -> ParameterPassManager:
    """获取参数管理器单例（初始化后可用）"""
    return ParameterPassManager.get_instance()


def initialize_param_manager(config_path: str = None) -> ParameterPassManager:
    """初始化并返回参数管理器"""
    mgr = ParameterPassManager.get_instance()
    mgr.initialize(config_path)
    return mgr


def validate_params_frontend(endpoint_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """便捷函数：验证前端参数"""
    mgr = ParameterPassManager.get_instance()
    if not mgr.is_ready():
        mgr.initialize()
    return mgr.validate_frontend(endpoint_name, params)


def build_response(endpoint_name: str, data: Any = None, error: str = None) -> Dict[str, Any]:
    """便捷函数：构建标准响应"""
    mgr = ParameterPassManager.get_instance()
    if not mgr.is_ready():
        mgr.initialize()
    return mgr.build_frontend_response(endpoint_name, data or {}, error)


def get_api_spec() -> Dict[str, Any]:
    """便捷函数：获取前端 API 规格"""
    mgr = ParameterPassManager.get_instance()
    if not mgr.is_ready():
        mgr.initialize()
    return mgr.get_frontend_api_spec()


__all__ = [
    "ParameterPassManager",
    "ParameterValidationError",
    "get_param_manager",
    "initialize_param_manager",
    "validate_params_frontend",
    "build_response",
    "get_api_spec",
]
