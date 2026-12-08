"""
感知订阅管理器 - 事件监控模块

包含监控线程和健康检查相关方法
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, List

from common.L4_0_engines.cognitive.perception.subscription import (
    SubscriberStatus,
    SubscriptionState,
)

_logger = get_logger("subscription_manager")


class PerceptionSubscriptionManagerMixin(BaseModule):
    """
    感知订阅管理器 - 事件监控混入类

    提供监控、健康检查和统计更新方法
    """

    # ═══════════════════════════════════════════════════════════════════════════
    # 监控和统计
    # ═══════════════════════════════════════════════════════════════════════════

    def _start_monitoring(self):
        """启动监控线程"""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return

        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="subscription-monitor"
        )
        self._monitor_thread.start()

    def _monitor_loop(self):
        """监控循环"""
        _logger.info("[SubscriptionManager] 监控线程启动")
        check_interval = self._config.get("global", {}).get("subscription_timeout", 30)

        while self._running:
            try:
                self._check_subscriptions_health()
                self._update_stats()
            except Exception as e:
                _logger.debug("[SubscriptionManager] 监控异常: %s", e)

            time.sleep(check_interval)

    def _check_subscriptions_health(self):
        """检查订阅健康状态"""
        recovery_config = self._config.get("recovery", {})
        auto_retry = recovery_config.get("auto_retry", True)
        max_retries = recovery_config.get("max_retries", 3)

        for name, status in self._subscribers.items():
            if status.state == SubscriptionState.ERROR:
                if auto_retry and status.retries < max_retries:
                    _logger.info("[SubscriptionManager] 尝试恢复订阅者: %s (重试 %d/%d)",
                                name, status.retries + 1, max_retries)
                    status.retries += 1
                    # 重新初始化
                    self._reinitialize_subscriber(name)

    def _reinitialize_subscriber(self, name: str):
        """重新初始化订阅者"""
        if name not in self._subscribers:
            return

        config = self._subscribers[name].config
        old_status = self._subscribers[name]

        try:
            # 清理旧订阅
            for channel, sub_info in old_status.subscriptions.items():
                if self._sensor_pool:
                    self._sensor_pool.unsubscribe(channel, sub_info.get("sub_id", name))

            # 重新创建组件
            component = self._create_subscriber_component(name, config)
            if component is None:
                old_status.state = SubscriptionState.FAILED
                return

            old_status.component = component

            # 重新订阅
            for sub_config in config.get("subscriptions", []):
                channel = sub_config.get("channel")
                callback_name = sub_config.get("callback")

                if not channel or not callback_name:
                    continue

                callback = getattr(component, callback_name, None)
                if callback is None:
                    continue

                sub_id = f"{name}.{channel}"
                success = self._sensor_pool.subscribe(channel, sub_id, callback)

                if channel in old_status.subscriptions:
                    old_status.subscriptions[channel]["active"] = success

            old_status.state = SubscriptionState.ACTIVE
            old_status.retries = 0
            _logger.info("[SubscriptionManager] ✅ 订阅者恢复成功: %s", name)

        except Exception as e:
            old_status.state = SubscriptionState.ERROR
            old_status.last_error = str(e)
            _logger.error("[SubscriptionManager] ❌ 订阅者恢复失败: %s - %s", name, e)

    def _update_stats(self):
        """更新统计信息"""
        total_injections = sum(s.inject_count + s.inject_fail_count for s in self._subscribers.values())
        successful_injections = sum(s.inject_count for s in self._subscribers.values())

        self._stats["total_subscriptions"] = sum(
            len(s.subscriptions) for s in self._subscribers.values()
        )
        self._stats["active_subscriptions"] = sum(
            sum(1 for sub in s.subscriptions.values() if sub.get("active", False))
            for s in self._subscribers.values()
        )
        self._stats["injection_success_rate"] = (
            successful_injections / total_injections if total_injections > 0 else 0
        )

    def _print_topology(self):
        """打印订阅拓扑图"""
        _logger.info("=" * 60)
        _logger.info("感知订阅拓扑图")
        _logger.info("=" * 60)

        # 按通道分组订阅者
        channel_subscribers: Dict[str, List[str]] = {}
        for name, status in self._subscribers.items():
            for channel in status.subscriptions.keys():
                if channel not in channel_subscribers:
                    channel_subscribers[channel] = []
                channel_subscribers[channel].append(name)

        # 打印
        for channel, subscribers in sorted(channel_subscribers.items()):
            _logger.info("📡 %s", channel)
            for sub in subscribers:
                sub_status = self._subscribers[sub]
                state_icon = {
                    SubscriptionState.ACTIVE: "✅",
                    SubscriptionState.ERROR: "❌",
                    SubscriptionState.PENDING: "⏳",
                    SubscriptionState.FAILED: "🔴",
                }.get(sub_status.state, "❓")
                _logger.info("   %s %s (%s)", state_icon, sub, sub_status.state)

        _logger.info("=" * 60)
