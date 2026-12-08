# -*- coding: utf-8 -*-
"""通信管理器 — A类接线型（保留：消息调度）

接线模式: 消息调度
保留原因: async消息总线，需运行时动态订阅/分发

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from common.L1_0_definitions.types.system.communication_types import (
    ComponentType, MessageType,
)
from typing import Dict, Any
import asyncio


from common.L3_0_base import BaseModule

import logging
_logger = logging.getLogger(__name__)
class Message(BaseModule):
    """消息类"""

    def __init__(self, message_type: MessageType, sender: ComponentType,
                 receiver: ComponentType, content: Dict[str, Any]):
        self.type = message_type
        self.sender = sender
        self.receiver = receiver
        self.content = content
        self.timestamp = asyncio.get_event_loop().time()


class CommunicationManager(BaseModule):
    """通信管理器"""

    def __init__(self):
        self.message_queue = asyncio.Queue()
        self.subscribers = {}

    async def send_message(self, message: Message):
        """发送消息"""
        await self.message_queue.put(message)

    async def process_messages(self):
        """处理消息队列"""

        while True:
            message = await self.message_queue.get()
            await self._deliver_message(message)
            self.message_queue.task_done()

    async def _deliver_message(self, message: Message):
        """分发消息"""

        if message.receiver in self.subscribers:
            for callback in self.subscribers[message.receiver]:
                await callback(message)

    def subscribe(self, component_type: ComponentType, callback):
        """订阅消息"""

        if component_type not in self.subscribers:
            self.subscribers[component_type] = []
        self.subscribers[component_type].append(callback)

    def unsubscribe(self, component_type: ComponentType, callback):
        """取消订阅"""

        if component_type in self.subscribers:
            try:
                self.subscribers[component_type].remove(callback)
            except ValueError as e:
                _logger.debug("unsubscribe 操作失败: %s", e)


# 创建全局通信管理器实例
communication_manager = CommunicationManager()
