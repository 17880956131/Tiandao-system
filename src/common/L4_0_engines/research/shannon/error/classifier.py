# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.shannon.error_types import ErrorCode
"""Shannon 双层错误分类 — Code-based + String-based 模式匹配

Shannon (Keygraph) 核心:
  1. ErrorCode 枚举: 20 个精确错误码 (已下沉到 L1)
  2. RETRY_POLICIES: 8 类重试策略 (指数退避)
  3. STRING_PATTERNS: 外部 SDK/网络错误的字符串模式
  4. DualErrorClassifier: 双层分类 + 重试决策 + 错误截断
"""
import re
from collections import defaultdict
from typing import Any, Dict, List, Tuple
import logging
_logger = logging.getLogger(__name__)


RETRY_POLICIES = {
    "production":    {"max_retries": 50, "backoff_s": 1800},
    "testing":       {"max_retries": 5,  "backoff_s": 30},
    "subscription":  {"max_retries": 100, "backoff_s": 21600},
    "preflight":     {"max_retries": 3,  "backoff_s": 60},
    "immediate":     {"max_retries": 1,  "backoff_s": 1},
    "smart":         {"max_retries": 10, "backoff_s": 60},
    "resilient":     {"max_retries": 20, "backoff_s": 300},
    "no_retry":      {"max_retries": 0,  "backoff_s": 0},
}


STRING_PATTERNS: Dict[ErrorCode, List[re.Pattern]] = {
    ErrorCode.NETWORK_ERROR: [
        re.compile(r'ECONNREFUSED|ENOTFOUND|EHOSTUNREACH|getaddrinfo', re.I),
        re.compile(r'HTTP\s+(?:5\d{2})\b'),
        re.compile(r'Service\s+Unavailable', re.I),
    ],
    ErrorCode.API_RATE_LIMITED: [
        re.compile(r'rate\s+limit|too\s+many\s+requests', re.I),
        re.compile(r'429\b'),
        re.compile(r'API\s+rate\s+limit\s+exceeded', re.I),
    ],
    ErrorCode.AGENT_TIMEOUT: [
        re.compile(r'timed?\s*out|timeout', re.I),
        re.compile(r'deadline\s+exceeded', re.I),
        re.compile(r'TemporalFailure.*timeout', re.I),
    ],
    ErrorCode.SSL_ERROR: [
        re.compile(r'SSL|TLS|certificate\s+verify', re.I),
        re.compile(r'SSLError|SSLCertVerificationError'),
    ],
    ErrorCode.SPENDING_CAP_REACHED: [
        re.compile(r'budget\s+exceeded|cost\s+limit|spending\s+cap', re.I),
        re.compile(r'insufficient\s+(?:funds|balance|credits)', re.I),
    ],
}


class DualErrorClassifier(BaseModule):
    """Shannon 双层错误分类 — Code-based + String-based

    Shannon 设计:
      1. Code-based: 错误码 → ErrorCode 枚举精确匹配
      2. String-based: 消息模式正则 → 回退分类 (外部SDK/网络错误)
      3. 截断: 消息2000字符/堆栈1000字符, 防止序列化溢出

    Tiandao 适配: 模块错误的精确分类 + 智能重试决策
    """

    MAX_MESSAGE_LENGTH = 2000
    MAX_STACK_LENGTH = 1000

    @classmethod
    def classify(cls, error: Exception,
                 error_code: str = "") -> Tuple[ErrorCode, int]:
        """Shannon classify — 返回 (ErrorCode, 建议重试次数)

        双层策略:
          1. error_code 不为空 → Code-based 直接匹配
          2. 否则 → String-based 消息模式匹配
          3. 都匹配不到 → UNKNOWN_ERROR
        """
        if error_code:
            try:
                return ErrorCode(error_code), cls._get_retries(error_code)
            except ValueError as e:
                _logger.warning("classify 执行失败: %s", e)

        msg = str(error)[:cls.MAX_MESSAGE_LENGTH]

        for err_code, patterns in STRING_PATTERNS.items():
            for pat in patterns:
                if pat.search(msg):
                    return err_code, cls._get_retries(err_code.value)

        return ErrorCode.UNKNOWN_ERROR, 0

    @staticmethod
    def _get_retries(code: str) -> int:
        retry_map = {
            ErrorCode.NETWORK_ERROR.value: 3,
            ErrorCode.API_RATE_LIMITED.value: 5,
            ErrorCode.AGENT_TIMEOUT.value: 3,
            ErrorCode.SSL_ERROR.value: 2,
            ErrorCode.SPENDING_CAP_REACHED.value: 0,
            ErrorCode.OUTPUT_VALIDATION_FAILED.value: 3,
            ErrorCode.DELIVERABLE_NOT_FOUND.value: 2,
            ErrorCode.CONFIG_NOT_FOUND.value: 0,
            ErrorCode.CONFIG_VALIDATION_FAILED.value: 0,
            ErrorCode.CONFIG_PARSE_ERROR.value: 0,
        }
        return retry_map.get(code, 1)

    @staticmethod
    def truncate_error(msg: str, stack: str = "") -> Tuple[str, str]:
        """Shannon truncate — 防止序列化溢出"""
        return (
            msg[:DualErrorClassifier.MAX_MESSAGE_LENGTH],
            stack[:DualErrorClassifier.MAX_STACK_LENGTH],
        )

    @staticmethod
    def is_retryable(code: ErrorCode) -> bool:
        """是否应重试"""
        return code not in {
            ErrorCode.CONFIG_NOT_FOUND, ErrorCode.CONFIG_VALIDATION_FAILED,
            ErrorCode.CONFIG_PARSE_ERROR, ErrorCode.SPENDING_CAP_REACHED,
            ErrorCode.INSUFFICIENT_CREDITS, ErrorCode.AUTH_FAILED,
            ErrorCode.REPO_NOT_FOUND,
        }

    @staticmethod
    def get_retry_policy(policy_name: str) -> dict:
        return RETRY_POLICIES.get(policy_name, RETRY_POLICIES["testing"])

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "error_codes": len(ErrorCode.__members__),
            "string_patterns": sum(len(v) for v in STRING_PATTERNS.values()),
            "retry_policies": len(RETRY_POLICIES),
        }
