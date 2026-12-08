# -*- coding: utf-8 -*-
"""
Tiandao 输入验证与安全模块

参考架构：docs/services/architectures/SERVICE_ARCHITECTURE.md
"""

from common.L3_0_base import BaseModule
import re
import html
from typing import Any, Dict, List, Optional, Callable
import logging

from ._types import ValidationType, ValidationRule, ValidationResult


class ValidatorSecurity(BaseModule):
    """
    输入验证器

    支持：
    - 必填验证
    - 类型验证
    - 范围验证
    - 正则验证
    - 长度验证
    - 枚举验证
    - 自定义验证
    """

    def __init__(self):
        self.logger = logging.getLogger("Validator")
        self._rules: Dict[str, List[ValidationRule]] = {}

    def add_rule(
        self,
        field: str,
        rule_type: ValidationType,
        params: Dict[str, Any],
        message: str,
        priority: int = 0
    ):
        """添加验证规则"""
        if field not in self._rules:
            self._rules[field] = []
        self._rules[field].append(ValidationRule(
            name=field,
            rule_type=rule_type,
            params=params,
            message=message,
            priority=priority
        ))
        self._rules[field].sort(key=lambda r: r.priority)

    def validate(self, data: Dict[str, Any]) -> ValidationResult:
        """
        验证数据

        Args:
            data: 要验证的数据

        Returns:
            验证结果
        """
        errors = []
        for field, rules in self._rules.items():
            for rule in rules:
                error = self._apply_rule(field, rule, data)
                if error:
                    errors.append(error)
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors
        )

    def _apply_rule(
        self,
        field: str,
        rule: ValidationRule,
        data: Dict[str, Any]
    ) -> Optional[str]:
        """应用验证规则"""
        if rule.rule_type == ValidationType.REQUIRED:
            if field not in data or data[field] is None:
                return rule.message
        elif field not in data:
            return None
        value = data[field]
        if rule.rule_type == ValidationType.TYPE:
            expected_type = rule.params.get("type")
            if not isinstance(value, expected_type):
                return rule.message
        elif rule.rule_type == ValidationType.RANGE:
            min_val = rule.params.get("min")
            max_val = rule.params.get("max")
            if min_val is not None and value < min_val:
                return rule.message
            if max_val is not None and value > max_val:
                return rule.message
        elif rule.rule_type == ValidationType.PATTERN:
            pattern = rule.params.get("pattern")
            if not re.match(pattern, str(value)):
                return rule.message
        elif rule.rule_type == ValidationType.LENGTH:
            min_len = rule.params.get("min")
            max_len = rule.params.get("max")
            length = len(value)
            if min_len is not None and length < min_len:
                return rule.message
            if max_len is not None and length > max_len:
                return rule.message
        elif rule.rule_type == ValidationType.ENUM:
            allowed = rule.params.get("values", [])
            if value not in allowed:
                return rule.message
        elif rule.rule_type == ValidationType.CUSTOM:
            validator_fn = rule.params.get("fn")
            if validator_fn and not validator_fn(value):
                return rule.message
        return None


class L4DesktopSecuritySanitizer(BaseModule):
    """
    输入清洗器

    支持：
    - XSS 防护
    - SQL 注入防护
    - 路径遍历防护
    - HTML 转义
    - 特殊字符过滤
    """

    def __init__(self):
        self.logger = logging.getLogger("Sanitizer")
        self._xss_pattern = re.compile(
            r'<script[^>]*>.*?</script>|'
            r'javascript:|on\w+\s*=',
            re.IGNORECASE | re.DOTALL
        )
        self._sql_pattern = re.compile(
            r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|UNION)\b)|"
            r"(--)|(\bOR\b\s+\d+\s*=\s*\d+)|"
            r"(\bAND\b\s+\d+\s*=\s*\d+)",
            re.IGNORECASE
        )
        self._path_traversal_pattern = re.compile(
            r'(\.\.[\\/])+|'
            r'^[\\/]+|'                                    r'[\\/]+(\.\.[\\/])+'
        )

    def sanitize_string(
        self,
        value: str,
        escape_html: bool = True,
        strip_tags: bool = True
    ) -> str:
        """清洗字符串"""
        if not isinstance(value, str):
            value = str(value)
        if strip_tags:
            value = re.sub(r'<[^>]+>', '', value)
        if escape_html:
            value = html.escape(value)
        value = value.strip()
        return value

    def sanitize_dict(
        self,
        data: Dict[str, Any],
        escape_html: bool = True,
        strip_tags: bool = True
    ) -> Dict[str, Any]:
        """清洗字典数据"""
        result = {}
        for key, value in data.items():
            if isinstance(value, str):
                result[key] = self.sanitize_string(
                    value,
                    escape_html=escape_html,
                    strip_tags=strip_tags
                )
            elif isinstance(value, dict):
                result[key] = self.sanitize_dict(
                    value,
                    escape_html=escape_html,
                    strip_tags=strip_tags
                )
            elif isinstance(value, list):
                result[key] = [
                    self.sanitize_string(v, escape_html, strip_tags)
                    if isinstance(v, str) else v
                    for v in value
                ]
            else:
                result[key] = value
        return result

    def check_xss(self, value: str) -> bool:
        """检查 XSS"""
        return bool(self._xss_pattern.search(str(value)))

    def check_sql_injection(self, value: str) -> bool:
        """检查 SQL 注入"""
        return bool(self._sql_pattern.search(str(value)))

    def check_path_traversal(self, value: str) -> bool:
        """检查路径遍历"""
        return bool(self._path_traversal_pattern.search(str(value)))

    def remove_dangerous(self, value: str) -> str:
        """移除危险内容"""
        value = self._xss_pattern.sub('', value)
        value = self._sql_pattern.sub('', value)
        return value


class InputValidator(BaseModule):
    """
    综合输入验证器

    整合 Validator 和 Sanitizer
    """

    def __init__(self):
        self.validator = ValidatorSecurity()
        self.sanitizer = Sanitizer()

    def add_required(
        self,
        field: str,
        field_type: type = str,
        message: Optional[str] = None
    ):
        """添加必填字段验证"""
        self.validator.add_rule(
            field,
            ValidationType.REQUIRED,
            {},
            message or f"字段 {field} 是必填的"
        )
        if field_type:
            self.validator.add_rule(
                field,
                ValidationType.TYPE,
                {"type": field_type},
                message or f"字段 {field} 类型错误"
            )

    def add_range(
        self,
        field: str,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        message: Optional[str] = None
    ):
        """添加范围验证"""
        self.validator.add_rule(
            field,
            ValidationType.RANGE,
            {"min": min_val, "max": max_val},
            message or f"字段 {field} 超出范围"
        )

    def add_pattern(
        self,
        field: str,
        pattern: str,
        message: Optional[str] = None
    ):
        """添加正则验证"""
        self.validator.add_rule(
            field,
            ValidationType.PATTERN,
            {"pattern": pattern},
            message or f"字段 {field} 格式错误"
        )

    def add_length(
        self,
        field: str,
        min_len: Optional[int] = None,
        max_len: Optional[int] = None,
        message: Optional[str] = None
    ):
        """添加长度验证"""
        self.validator.add_rule(
            field,
            ValidationType.LENGTH,
            {"min": min_len, "max": max_len},
            message or f"字段 {field} 长度不符合要求"
        )

    def validate(
        self,
        data: Dict[str, Any],
        sanitize: bool = True
    ) -> ValidationResult:
        """
        验证并清洗数据

        Args:
            data: 要验证的数据
            sanitize: 是否清洗

        Returns:
            验证结果
        """
        if sanitize:
            data = self.sanitizer.sanitize_dict(data)
        return self.validator.validate(data)


def rate_limit(
    max_calls: int = 100,
    window: float = 60.0
) -> Callable:
    """
    速率限制装饰器

    Args:
        max_calls: 最大调用次数
        window: 时间窗口（秒）

    Returns:
        装饰器函数
    """
    import time
    from threading import Lock

    calls: Dict[str, List[float]] = {}
    lock = Lock()

    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            key = f"{func.__name__}_{id(args)}"
            now = time.time()
            with lock:
                if key not in calls:
                    calls[key] = []
                calls[key] = [
                    t for t in calls[key]
                    if now - t < window
                ]
                if len(calls[key]) >= max_calls:
                    raise RuntimeError("请求过于频繁，请稍后重试")
                calls[key].append(now)
            return func(*args, **kwargs)
        return wrapper
    return decorator
