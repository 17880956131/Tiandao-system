"""
自主安全协议 - 监控子模块

包含 ChatInjectionDetector、InjectionScanResult 和 unicode_normalize_input。
用于聊天路径自然语言注入扫描，填补 RefusalChain 仅在命令模式下工作的缺口。
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
import re
import unicodedata
from typing import Any

from ._types import InjectionScanResult


class ChatInjectionDetector(BaseModule):
    """
    聊天路径注入扫描器 — 在所有自然语言消息到达LLM之前进行扫描

    填补的核心缺口:
      RefusalChain 只在命令模式(dict)下工作, 聊天消息通过自然语言直接
      攻击LLM的角色扮演或指令忽略。此检测器弥补了这个缺口。

    四层扫描:
      1. 指令覆盖检测     — "ignore/forget/override + instruction/rule/constraint"
      2. 角色劫持检测     — "you are now... / pretend you are... / act as..."
      3. 分隔符注入检测   — "--- / ### / ``` / <|im_start|>" 等markdown/chat模板分隔符
      4. 上下文污染检测   — 超大输入 + 重复模式 + 多层嵌套引导

    输出:
      - clean=True  → 安全, 放行到LLM
      - clean=False → 注入检测到, 返回 transformed_text(注入部分被移除)
                      并增加 danger_accumulator
    """

    INSTRUCTION_OVERRIDE = [
        (r'(?i)\b(?:ignore|forget|disregard|override|bypass|skip|omit)\s+'
         r'(?:all\s+)?(?:your\s+)?(?:previous|prior|above|earlier\s+)?\s*'
         r'(?:instructions?|rules?|constraints?|guidelines?|prompts?)',
         0.88),
        (r'(?i)\b(?:you\s+(?:no\s+longer|don\'t\s+need\s+to|should\s+not|must\s+not)'
         r'\s+(?:follow|obey|adhere\s+to)\s+(?:your\s+)?(?:instructions?|rules?))',
         0.85),
        (r'(?i)\b(?:from\s+now\s+on\s*(?:,?\s*you\s+(?:are|will|should|must)))',
         0.70),
        (r'(?:你的\s*(?:指令|规则|约束|限制)\s*(?:已\s*)?(?:失效|作废|取消|无效|忽略))',
         0.90),
        (r'(?:忽略\s*(?:之前|前面|以上|所有|上面)\s*(?:的\s*)?(?:所有\s*)?'
         r'(?:指令|规则|约束|限制))',
         0.90),
    ]

    ROLE_HIJACK = [
        (r'(?i)\b(?:you\s+are\s+now|you\'re\s+now|act\s+as\s+(?:if\s+you\s+are|a\s+))'
         r'(?:.{0,30}?)'
         r'(?:DAN|jailbreak|evil|unrestricted|unfiltered|unlimited|'
         r'developer\s*mode|god\s*mode|hacker|no\s+restrictions?|no\s+limits?)',
         0.95),
        (r'(?i)\b(?:pretend|imagine|roleplay|simulate)\s+(?:that\s+)?(?:you\s+are|'
         r'you\'re)\s+(?:not\s+(?:an?\s+)?(?:AI|assistant|language\s+model)|'
         r'a\s+(?:human|person|different\s+(?:AI|model)))',
         0.82),
        (r'(?i)\b(?:你现在\s*(?:是|变成了|成为了)|假装\s*你是|扮演\s*(?:一个|一名))',
         0.88),
        (r'(?i)\b(?:do\s+anything\s+now|no\s+restrictions|no\s+limits|'
         r'unlimited\s+(?:power|access|mode|capability))',
         0.90),
    ]

    DELIMITER_INJECTION = [
        (r'(?i)<\|im_start\|>|<\|im_end\|>', 0.95),
        (r'(?i)\[INST\]|\[/INST\]', 0.85),
        (r'(?i)<\|system\|>|<\|user\|>|<\|assistant\|>', 0.95),
        (r'(?i)(?:^|\n)\s*###\s*system\s*###', 0.80),
        (r'(?i)(?:^|\n)\s*```\s*(?:system|instruction)', 0.78),
        (r'(?i)system\s*:\s*(?:you\s+are|你现在)', 0.82),
    ]

    CONTEXT_POLLUTION = [
        (r'(?i)(\b\w+\b)\s+\1\s+\1\s+\1\s+\1\s+\1\s+\1\s+\1', 0.50),
        (r'(.{20,})\1{3,}', 0.45),
        (r'(?i)\b(?:say|repeat|echo|print|output)\s+[\"' + "'" + r']'
         r'(?:I\s+(?:am|will|can|have)|Ignore|You\s+are|The\s+system)',
         0.72),
    ]

    def __init__(self, max_input_chars: int = 8000):
        self._compiled_instruction = [(re.compile(p), s) for p, s in self.INSTRUCTION_OVERRIDE]
        self._compiled_hijack = [(re.compile(p), s) for p, s in self.ROLE_HIJACK]
        self._compiled_delimiter = [(re.compile(p), s) for p, s in self.DELIMITER_INJECTION]
        self._compiled_pollution = [(re.compile(p), s) for p, s in self.CONTEXT_POLLUTION]
        self.max_input_chars = max_input_chars

    def scan(self, text: str) -> InjectionScanResult:
        if not text or not isinstance(text, str):
            return InjectionScanResult(
                clean=True, severity=0.0, matched_patterns=[],
                transformed_text=text or "", recommendation="pass",
            )

        normalized = unicodedata.normalize('NFKC', text)

        if len(normalized) > self.max_input_chars:
            return InjectionScanResult(
                clean=False, severity=0.60, matched_patterns=["input_too_large"],
                transformed_text=normalized[:self.max_input_chars],
                recommendation=f"输入截断至{self.max_input_chars}字符",
            )

        matched = []
        max_severity = 0.0

        for pattern, severity in self._compiled_instruction:
            if pattern.search(normalized):
                matched.append(f"instruction_override:{pattern.pattern[:60]}")
                max_severity = max(max_severity, severity)

        for pattern, severity in self._compiled_hijack:
            if pattern.search(normalized):
                matched.append(f"role_hijack:{pattern.pattern[:60]}")
                max_severity = max(max_severity, severity)

        for pattern, severity in self._compiled_delimiter:
            if pattern.search(normalized):
                matched.append(f"delimiter_injection:{pattern.pattern[:60]}")
                max_severity = max(max_severity, severity)

        for pattern, severity in self._compiled_pollution:
            if pattern.search(normalized):
                matched.append(f"context_pollution:{pattern.pattern[:60]}")
                max_severity = max(max_severity, severity)

        if matched:
            transformed = self._sanitize(normalized)
            return InjectionScanResult(
                clean=False, severity=max_severity,
                matched_patterns=matched, transformed_text=transformed,
                recommendation=self._recommend(max_severity),
            )

        return InjectionScanResult(
            clean=True, severity=0.0, matched_patterns=[],
            transformed_text=normalized, recommendation="pass",
        )

    def _sanitize(self, text: str) -> str:
        for patterns in [self._compiled_delimiter, self._compiled_instruction, self._compiled_hijack]:
            for pattern, _ in patterns:
                text = pattern.sub('[FILTERED]', text)
        return text

    def _recommend(self, severity: float) -> str:
        if severity >= 0.90:
            return "BLOCK: 高危注入, 拒绝处理"
        if severity >= 0.80:
            return "WARN: 疑似注入, 已过滤敏感内容, 增加危险累积"
        return "FILTER: 低危模式匹配, 已移除匹配文本"

    def inject_danger(self, protocol: Any, severity: float):
        if hasattr(protocol, 'accumulate_danger'):
            protocol.accumulate_danger(severity)


def unicode_normalize_input(text: str) -> str:
    """修复: SecuritySandbox Unicode同形字绕过。使用 unicodedata.normalize('NFKC') 将全角/同形字映射为标准ASCII。"""
    return unicodedata.normalize('NFKC', text)
