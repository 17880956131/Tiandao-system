# -*- coding: utf-8 -*-
"""会话压缩器 - SessionCompactor，管理对话历史的压缩与摘要生成"""

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.session.compactor_types import (
    CompactionConfig, MessageMetadata, CompactionResult,
)
import time
import re
from typing import Dict, Any, List, Optional


class SessionCompactor(BaseModule):
    """会话压缩器"""

    def __init__(self, config: Optional[CompactionConfig] = None):
        self.config = config or CompactionConfig()
        self.messages: List[Dict[str, Any]] = []
        self.metadata: List[MessageMetadata] = []
        self.total_tokens = 0
        self.compaction_count = 0

    def add_message(self, role: str, content: str):
        """添加消息到会话"""
        token_count = self._estimate_tokens(content)
        self.messages.append({
            'role': role,
            'content': content,
            'timestamp': time.time(),
        })
        self.metadata.append(MessageMetadata(
            timestamp=time.time(),
            role=role,
            token_count=token_count,
            importance=self._calculate_importance(content),
        ))
        self.total_tokens += token_count

    def should_compact(self) -> bool:
        """判断是否需要压缩"""
        threshold = self.config.max_tokens * self.config.compression_threshold
        return self.total_tokens > threshold and len(self.messages) > self.config.preserve_last_n

    def compact(self) -> CompactionResult:
        """执行压缩"""
        if not self.should_compact():
            return CompactionResult(
                compacted=False,
                original_tokens=self.total_tokens,
                compacted_tokens=self.total_tokens,
                summary="",
                messages_removed=0,
                processing_time=0,
            )

        start = time.time()

        preserve_count = self.config.preserve_last_n
        preserved = self.messages[-preserve_count:] if preserve_count > 0 else []
        to_compact = self.messages[:-
                                   preserve_count] if preserve_count > 0 else self.messages[:]

        summary = self._generate_summary(to_compact)

        self.messages = preserved
        self.metadata = self.metadata[-preserve_count:] if preserve_count > 0 else []
        self.total_tokens = sum(self._estimate_tokens(
            m['content']) for m in self.messages)
        self.total_tokens += self._estimate_tokens(summary)
        self.compaction_count += 1

        self.messages.insert(0, {
            'role': 'system',
            'content': f"[会话摘要 #{self.compaction_count}]: {summary}",
            'timestamp': time.time(),
        })

        return CompactionResult(
            compacted=True,
            original_tokens=sum(self._estimate_tokens(
                m['content']) for m in to_compact),
            compacted_tokens=self.total_tokens,
            summary=summary,
            messages_removed=len(to_compact),
            processing_time=time.time() - start,
        )

    def _estimate_tokens(self, text: str) -> int:
        """估算 token 数量"""
        words = len(re.findall(r'\w+', text))
        return int(words * 1.3)

    def _calculate_importance(self, content: str) -> float:
        """计算消息重要性"""
        importance = 0.5
        keywords_high = ['重要', '关键', '必须', '错误', 'error', 'bug', 'fix']
        keywords_low = ['好的', '嗯', 'ok', '知道了']
        for kw in keywords_high:
            if kw.lower() in content.lower():
                importance += 0.1
        for kw in keywords_low:
            if kw.lower() in content.lower():
                importance -= 0.05
        return max(0.1, min(1.0, importance))

    def _generate_summary(self, messages: List[Dict[str, Any]]) -> str:
        """生成会话摘要"""
        roles = {}
        for msg in messages:
            role = msg['role']
            if role not in roles:
                roles[role] = 0
            roles[role] += 1

        total = len(messages)
        summary_parts = [f"会话包含 {total} 条消息"]
        for role, count in roles.items():
            summary_parts.append(f"{role}: {count} 条")

        if messages:
            first = messages[0]['content'][:50]
            last = messages[-1]['content'][:50]
            summary_parts.append(f"首条: {first}...")
            summary_parts.append(f"末条: {last}...")

        return " | ".join(summary_parts)

    def get_status(self) -> Dict[str, Any]:
        """获取压缩器状态"""
        return {
            'total_messages': len(self.messages),
            'total_tokens': self.total_tokens,
            'compaction_count': self.compaction_count,
            'needs_compaction': self.should_compact(),
            'config': {
                'max_tokens': self.config.max_tokens,
                'threshold': self.config.compression_threshold,
            },
        }


def create_session_compactor(max_tokens: int = 4096) -> SessionCompactor:
    """创建会话压缩器"""
    config = CompactionConfig(max_tokens=max_tokens)
    return SessionCompactor(config)


def main():
    """测试会话压缩器"""
    compactor = SessionCompactor()

    test_messages = [
        ("user", "你好，我想了解天道系统"),
        ("assistant", "天道系统是一个先进的认知智能系统"),
        ("user", "它有什么特点？"),
        ("assistant", "天道系统采用多智能体协作架构"),
        ("user", "很好，请详细介绍"),
    ]

    for role, content in test_messages:
        compactor.add_message(role, content)

    status = compactor.get_status()
    print(f"压缩前: {status}")

    if compactor.should_compact():
        result = compactor.compact()
        print(
            f"压缩结果: compacted={result.compacted}, 移除 {result.messages_removed} 条")
        print(f"摘要: {result.summary[:100]}...")

    status = compactor.get_status()
    print(f"压缩后: {status}")
    print("\n会话压缩器测试完成!")


if __name__ == "__main__":
    main()
