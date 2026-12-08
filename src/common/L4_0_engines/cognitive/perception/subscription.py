"""
感知订阅管理器 - 配置驱动的感知数据订阅核心

设计目标:
  1. 所有主模型组件必须通过此管理器进行订阅，禁止硬编码订阅
  2. 从 perception_subscriptions.yaml 加载订阅配置
  3. 管理订阅者组件的生命周期
  4. 建立订阅关系到 UnifiedSensorPool
  5. 提供订阅状态查询和监控

使用方式:
  from common.L5_0_core.perception_subscription_manager import PerceptionSubscriptionManager

  # 获取管理器实例
  mgr = PerceptionSubscriptionManager.get_instance()

  # 初始化所有订阅（通常在系统启动时调用）
  mgr.initialize()

  # 查询订阅状态
  status = mgr.get_subscription_status()

  # 获取某个订阅者的状态
  camera_status = mgr.get_subscriber_status("camera_eye")

  # 手动触发订阅（通常由配置自动完成）
  mgr.subscribe("camera_eye", "camera/rgb", callback)

架构:
  perception_subscriptions.yaml
           ↓
  PerceptionSubscriptionManager
           ↓
  ┌────────────────────────────────────────────────────────┐
  │                   UnifiedSensorPool                     │
  │  (camera/rgb, audio/raw, touch/coord, ...)             │
  └────────────────────────────────────────────────────────┘
           ↓
  ┌────────────────────────────────────────────────────────┐
  │                    订阅者们                            │
  │  CameraEye | PerceptionBridge | AudioPerception | ...  │
  └────────────────────────────────────────────────────────┘
           ↓
  ┌────────────────────────────────────────────────────────┐
  │              认知/学习系统                             │
  │  LearnOrchestrator | TrunkPipeline | CoreModel | ...  │
  └────────────────────────────────────────────────────────┘
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.strict_init import handle_init_error
import numpy as np
import yaml

from common.L1_0_definitions.constants.path_constants import (
    config_get as configuration_get,
    resolve
)

_logger = get_logger("subscription_manager")

# ─────────────────────────────────────────────────────────────────────────────
# 订阅状态枚举
# ─────────────────────────────────────────────────────────────────────────────
class SubscriptionState(BaseModule):
    """订阅状态枚举"""
    PENDING = "pending"       # 待订阅
    SUBSCRIBING = "subscribing"  # 正在订阅
    ACTIVE = "active"        # 活跃
    ERROR = "error"          # 错误
    DISABLED = "disabled"     # 已禁用
    FAILED = "failed"         # 订阅失败


# ─────────────────────────────────────────────────────────────────────────────
# 订阅者状态类
# ─────────────────────────────────────────────────────────────────────────────
class SubscriberStatus(BaseModule):
    """订阅者状态"""

    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config
        self.state = SubscriptionState.PENDING
        self.subscriptions: Dict[str, Dict[str, Any]] = {}
        self.component = None
        self.last_inject_time: float = 0
        self.last_inject_success: bool = False
        self.inject_count: int = 0
        self.inject_fail_count: int = 0
        self.messages_received: int = 0
        self.last_error: str = ""
        self.last_error_time: float = 0
        self.start_time: float = 0
        self.retries: int = 0
        # [P493] 最近收到的感知消息（数组），供 Hilbert 意识态注入桥读取
        self.last_message: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "enabled": self.config.get("enabled", True),
            "subscriptions": {
                channel: {
                    "layer": sub["layer"],
                    "active": sub.get("active", False),
                    "priority": sub.get("priority", 0),
                }
                for channel, sub in self.subscriptions.items()
            },
            "component": self.component.__class__.__name__ if self.component else None,
            "last_inject_time": self.last_inject_time,
            "last_inject_success": self.last_inject_success,
            "inject_count": self.inject_count,
            "inject_fail_count": self.inject_fail_count,
            "messages_received": self.messages_received,
            "last_message": self.last_message,
            "inject_success_rate": (
                self.inject_count / (self.inject_count + self.inject_fail_count)
                if (self.inject_count + self.inject_fail_count) > 0 else 0
            ),
            "last_error": self.last_error,
            "uptime": time.time() - self.start_time if self.start_time > 0 else 0,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 感知订阅管理器
# ─────────────────────────────────────────────────────────────────────────────
class PerceptionSubscriptionManager(BaseModule):
    """
    感知订阅管理器

    核心职责:
      1. 从 perception_subscriptions.yaml 加载订阅配置
      2. 管理订阅者组件的生命周期
      3. 建立订阅关系到 UnifiedSensorPool
      4. 提供订阅状态查询和监控
      5. 处理故障恢复

    使用单例模式确保全局唯一实例
    """

    _instance: Optional["PerceptionSubscriptionManager"] = None
    _instance_lock = threading.RLock()

    @classmethod
    def get_instance(cls) -> "PerceptionSubscriptionManager":
        """获取管理器单例（首次创建后触发延迟初始化 __post_init__——
        否则 object.__new__ 绕过 __init__ 后 _lock 等属性未定义，initialize() 直接 AttributeError）"""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    inst = object.__new__(cls)
                    inst._initialized = False
                    cls._instance = inst
        cls._instance.__post_init__()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """重置单例（用于测试或重新初始化）"""
        with cls._instance_lock:
            if cls._instance is not None:
                try:
                    cls._instance.shutdown()
                except Exception as e:
                    _logger.warning("reset_instance 执行失败: %s", e)
            cls._instance = None

    def __init__(self):
        raise RuntimeError("使用 PerceptionSubscriptionManager.get_instance() 获取实例")

    def __post_init__(self):
        """延迟初始化"""
        if self._initialized:
            return

        self._config: Dict[str, Any] = {}
        self._subscribers: Dict[str, SubscriberStatus] = {}
        self._sensor_pool = None
        self._lock = threading.RLock()
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._stats_collector_thread: Optional[threading.Thread] = None
        self._stats: Dict[str, Any] = {
            "total_subscriptions": 0,
            "active_subscriptions": 0,
            "failed_subscriptions": 0,
            "total_messages": 0,
            "total_injections": 0,
            "injection_success_rate": 0.0,
        }
        self._initialized = True

    # ═══════════════════════════════════════════════════════════════════════════
    # 核心方法
    # ═══════════════════════════════════════════════════════════════════════════

    def initialize(self, config_path: str = None) -> bool:
        """
        初始化订阅管理器

        Args:
            config_path: 配置文件路径，默认从 configs/model/sensory/perception_subscriptions.yaml 加载

        Returns:
            初始化是否成功
        """
        with self._lock:
            if self._running:
                _logger.warning("[SubscriptionManager] 已初始化，跳过")
                return True

            # 加载配置
            if not self._load_config(config_path):
                return False

            # 获取传感器池
            try:
                from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
                self._sensor_pool = UnifiedSensorPool.get_instance()
                _logger.info("[SubscriptionManager] 已连接 UnifiedSensorPool")
            except Exception as e:  # noqa: BLE001
                handle_init_error("perception_subscription", e, logger=_logger)
                _logger.error("[SubscriptionManager] 无法连接 UnifiedSensorPool: %s", e)
                return False

            # 初始化所有订阅者
            self._initialize_subscribers()

            # 启动监控线程
            self._start_monitoring()

            self._running = True

            # 打印拓扑图
            if self._config.get("global", {}).get("print_topology", True):
                self._print_topology()

            _logger.info(
                "[SubscriptionManager] ✅ 初始化完成 | 订阅者:%d 活跃:%d",
                len(self._subscribers),
                self._count_active_subscribers()
            )

            return True

    def shutdown(self):
        """关闭订阅管理器"""
        with self._lock:
            if not self._running:
                return

            self._running = False

            # 停止监控线程
            if self._monitor_thread and self._monitor_thread.is_alive():
                self._monitor_thread.join(timeout=3)

            # 停止所有订阅者
            for name, status in self._subscribers.items():
                try:
                    if status.component and hasattr(status.component, 'stop'):
                        status.component.stop()
                    _logger.info("[SubscriptionManager] 已停止订阅者: %s", name)
                except Exception as e:
                    _logger.warning("[SubscriptionManager] 停止订阅者 %s 失败: %s", name, e)

            _logger.info("[SubscriptionManager] 已关闭")

    # ═══════════════════════════════════════════════════════════════════════════
    # 配置加载
    # ═══════════════════════════════════════════════════════════════════════════

    def _load_config(self, config_path: str = None) -> bool:
        """加载订阅配置"""
        if config_path is None:
            config_path = "perception_subscriptions.yaml"

        # 尝试多种路径
        possible_paths = []
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为原路径序列（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            _routed = _get_cfg("perception_subscriptions", required=False)
            if _routed:
                possible_paths.append(Path(_routed))
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留原路径序列
            _logger.debug("_load_config 执行失败: %s", e)
        possible_paths.extend([
            Path(config_path),
            resolve("config_root") / config_path,
            Path("configs") / config_path,
        ])

        for path in possible_paths:
            if path.exists():
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        self._config = yaml.safe_load(f)
                    _logger.info("[SubscriptionManager] 已加载配置: %s", path)
                    return True
                except Exception as e:  # noqa: BLE001
                    handle_init_error("perception_subscription", e, logger=_logger)
                    _logger.error("[SubscriptionManager] 配置加载失败: %s", e)
                    return False

        _logger.warning("[SubscriptionManager] 配置文件不存在: %s", config_path)
        _logger.warning("[SubscriptionManager] 使用默认配置")
        self._config = self._get_default_config()
        return True

    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            "version": "1.0.0",
            "global": {"enabled": True, "print_topology": True},
            "subscribers": {},
            "topology": {},
            "injection_targets": {},
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # 订阅者初始化
    # ═══════════════════════════════════════════════════════════════════════════

    def _initialize_subscribers(self):
        """初始化所有订阅者"""
        subscribers_config = self._config.get("subscribers", {})

        for name, config in subscribers_config.items():
            if not config.get("enabled", True):
                _logger.info("[SubscriptionManager] 跳过禁用的订阅者: %s", name)
                continue

            status = SubscriberStatus(name, config)
            status.state = SubscriptionState.SUBSCRIBING

            try:
                # 实例化组件
                component = self._create_subscriber_component(name, config)
                if component is None:
                    status.state = SubscriptionState.FAILED
                    status.last_error = "组件实例化失败"
                    _logger.error("[SubscriptionManager] 无法实例化订阅者: %s", name)
                    continue

                status.component = component
                status.start_time = time.time()

                # 建立订阅
                for sub_config in config.get("subscriptions", []):
                    channel = sub_config.get("channel")
                    callback_name = sub_config.get("callback")

                    if not channel or not callback_name:
                        _logger.warning(
                            "[SubscriptionManager] 订阅者 %s 配置不完整: channel=%s callback=%s",
                            name, channel, callback_name
                        )
                        continue

                    # 获取回调方法
                    callback = getattr(component, callback_name, None)
                    if callback is None:
                        _logger.warning(
                            "[SubscriptionManager] 订阅者 %s 没有方法: %s",
                            name, callback_name
                        )
                        continue

                    # 订阅到传感器池
                    sub_id = f"{name}.{channel}"
                    success = self._sensor_pool.subscribe(
                        topic=channel,
                        subscriber_id=sub_id,
                        callback=callback
                    )

                    status.subscriptions[channel] = {
                        "layer": sub_config.get("layer", "raw"),
                        "priority": sub_config.get("priority", 0),
                        "buffer_size": sub_config.get("buffer_size", 1),
                        "active": success,
                        "callback": callback_name,
                        "sub_id": sub_id,
                    }

                    if success:
                        _logger.info(
                            "[SubscriptionManager] ✅ 订阅成功: %s → %s (callback=%s)",
                            name, channel, callback_name
                        )
                    else:
                        _logger.warning(
                            "[SubscriptionManager] ⚠️ 订阅失败: %s → %s",
                            name, channel
                        )

                # 启动组件（如果组件有 start 方法）
                if hasattr(component, 'start'):
                    try:
                        interval = config.get("processing", {}).get("interval_s", 2.0)
                        try:
                            component.start(interval_s=interval)
                            _logger.info("[SubscriptionManager] 已启动订阅者: %s (interval=%.1fs)", name, interval)
                        except TypeError as e:
                            _logger.debug("_initialize_subscribers 执行失败: %s", e)
                            # [P494] start 不接受 interval_s（如 BaseModule 默认 start）→ 回退无参启动
                            component.start()
                            _logger.info("[SubscriptionManager] 已启动订阅者: %s (无 interval)", name)
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("perception_subscription", e, logger=_logger)
                        _logger.warning("[SubscriptionManager] 启动订阅者 %s 失败: %s", name, e)

                status.state = SubscriptionState.ACTIVE
                self._subscribers[name] = status

            except Exception as e:  # noqa: BLE001
                handle_init_error("perception_subscription", e, logger=_logger)
                status.state = SubscriptionState.ERROR
                status.last_error = str(e)
                status.last_error_time = time.time()
                _logger.error(
                    "[SubscriptionManager] ❌ 初始化订阅者 %s 失败:\n%s",
                    name, traceback.format_exc()
                )

    def _create_subscriber_component(self, name: str, config: Dict[str, Any]):
        """创建订阅者组件实例"""
        component_path = config.get("component")
        if not component_path:
            # 尝试从已存在的单例获取
            return self._get_existing_singleton(name, config)

        try:
            # 动态导入组件
            module_path, class_name = component_path.rsplit('.', 1)
            import importlib
            module = importlib.import_module(module_path)

            # 获取类
            cls = getattr(module, class_name)
            if cls is None:
                _logger.error("[SubscriptionManager] 无法获取类: %s", component_path)
                return None

            # 获取单例
            singleton_name = config.get("singleton")
            if singleton_name:
                singleton = getattr(module, singleton_name, None)
                if singleton is not None:
                    _logger.info("[SubscriptionManager] 使用现有单例: %s", singleton_name)
                    return singleton

            # 创建新实例
            instance = cls()
            _logger.info("[SubscriptionManager] 创建新实例: %s", class_name)
            return instance

        except Exception as e:  # noqa: BLE001
            handle_init_error("perception_subscription", e, logger=_logger)
            _logger.error(
                "[SubscriptionManager] 无法实例化组件 %s: %s",
                component_path, e
            )
            # 回退到获取已存在的单例
            return self._get_existing_singleton(name, config)

    def _get_existing_singleton(self, name: str, config: Dict[str, Any]):
        """获取已存在的订阅者单例"""
        singleton_map = {
            "camera_eye": ("common.L4_0_engines.vision.sources.camera_eye", "CAMERA_EYE"),
            "perception_bridge": ("common.L4_0_engines.cognitive.integrations.variants.perception", "PERCEPTION_BRIDGE"),
            "audio_perception": ("common.L4_0_engines.cognitive.perception.loops.audio", "AUDIO_PERCEPTION"),
            "acoustic_perception": ("common.L4_0_engines.cognitive.perception.loops.audio", "ACOUSTIC_PERCEPTION"),
            "physical_data_trainer": ("common.L5_0_core.physical_data_trainer", "PHYSICAL_DATA_TRAINER"),
        }

        if name in singleton_map:
            module_path, singleton_name = singleton_map[name]
            try:
                import importlib
                module = importlib.import_module(module_path)
                singleton = getattr(module, singleton_name, None)
                if singleton is not None:
                    _logger.info("[SubscriptionManager] 获取已有单例: %s", singleton_name)
                    return singleton
            except Exception as e:  # noqa: BLE001
                handle_init_error("perception_subscription", e, logger=_logger)
                _logger.warning("[SubscriptionManager] 获取单例 %s 失败: %s", singleton_name, e)

        return None

    # ═══════════════════════════════════════════════════════════════════════════
    # 订阅管理
    # ═══════════════════════════════════════════════════════════════════════════

    def subscribe(self, subscriber_name: str, channel: str, callback: Callable) -> bool:
        """
        手动订阅到传感器通道

        Args:
            subscriber_name: 订阅者名称
            channel: 传感器通道
            callback: 回调函数

        Returns:
            订阅是否成功
        """
        if self._sensor_pool is None:
            _logger.error("[SubscriptionManager] 传感器池未初始化")
            return False

        sub_id = f"{subscriber_name}.manual.{channel}"
        success = self._sensor_pool.subscribe(channel, sub_id, callback)

        if success:
            _logger.info("[SubscriptionManager] 手动订阅成功: %s → %s", subscriber_name, channel)
            if subscriber_name in self._subscribers:
                self._subscribers[subscriber_name].subscriptions[channel] = {
                    "layer": "manual",
                    "active": True,
                    "callback": "manual",
                    "sub_id": sub_id,
                }
        else:
            _logger.warning("[SubscriptionManager] 手动订阅失败: %s → %s", subscriber_name, channel)

        return success

    def unsubscribe(self, subscriber_name: str, channel: str) -> bool:
        """
        取消订阅

        Args:
            subscriber_name: 订阅者名称
            channel: 传感器通道

        Returns:
            取消订阅是否成功
        """
        if self._sensor_pool is None:
            return False

        if subscriber_name not in self._subscribers:
            return False

        sub_id = f"{subscriber_name}.{channel}"
        self._sensor_pool.unsubscribe(channel, subscriber_name)

        if channel in self._subscribers[subscriber_name].subscriptions:
            del self._subscribers[subscriber_name].subscriptions[channel]

        _logger.info("[SubscriptionManager] 取消订阅: %s ← %s", subscriber_name, channel)
        return True

    # ═══════════════════════════════════════════════════════════════════════════
    # 注入追踪
    # ═══════════════════════════════════════════════════════════════════════════

    def record_injection(self, subscriber_name: str, success: bool):
        """记录注入结果"""
        if subscriber_name not in self._subscribers:
            return

        status = self._subscribers[subscriber_name]
        status.last_inject_time = time.time()
        status.last_inject_success = success

        if success:
            status.inject_count += 1
        else:
            status.inject_fail_count += 1

        self._stats["total_injections"] += 1

    def record_message(self, subscriber_name: str, message: Any = None):
        """记录接收到的消息；message 为最近感知数据（数组），缓存供 Hilbert 注入"""
        if subscriber_name in self._subscribers:
            status = self._subscribers[subscriber_name]
            status.messages_received += 1
            if message is not None:
                status.last_message = message
        self._stats["total_messages"] += 1

    # ═══════════════════════════════════════════════════════════════════════════
    # 状态查询
    # ═══════════════════════════════════════════════════════════════════════════

    def get_subscription_status(self) -> Dict[str, Any]:
        """获取所有订阅状态"""
        with self._lock:
            active_count = self._count_active_subscribers()
            total_subs = sum(len(s.subscriptions) for s in self._subscribers.values())
            active_subs = sum(
                sum(1 for sub in s.subscriptions.values() if sub.get("active", False))
                for s in self._subscribers.values()
            )

            return {
                "status": "running" if self._running else "stopped",
                "config_loaded": bool(self._config),
                "subscribers": {
                    name: status.to_dict()
                    for name, status in self._subscribers.items()
                },
                "summary": {
                    "total_subscribers": len(self._subscribers),
                    "active_subscribers": active_count,
                    "total_subscriptions": total_subs,
                    "active_subscriptions": active_subs,
                    "failed_subscriptions": total_subs - active_subs,
                },
                "stats": dict(self._stats),
            }

    def get_subscriber_status(self, name: str) -> Optional[Dict[str, Any]]:
        """获取指定订阅者状态"""
        if name in self._subscribers:
            return self._subscribers[name].to_dict()
        return None

    def get_sensors_status(self) -> Dict[str, Any]:
        """获取传感器通道状态"""
        if self._sensor_pool is None:
            return {"error": "传感器池未初始化"}

        return self._sensor_pool.get_status()

    def _count_active_subscribers(self) -> int:
        """统计活跃订阅者数量"""
        return sum(
            1 for s in self._subscribers.values()
            if s.state == SubscriptionState.ACTIVE
        )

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

    # ═══════════════════════════════════════════════════════════════════════════
    # 便捷方法
    # ═══════════════════════════════════════════════════════════════════════════

    def get_active_subscribers(self) -> List[str]:
        """获取所有活跃订阅者名称"""
        return [
            name for name, status in self._subscribers.items()
            if status.state == SubscriptionState.ACTIVE
        ]

    def is_channel_subscribed(self, channel: str) -> bool:
        """检查通道是否被订阅"""
        return any(
            channel in status.subscriptions
            for status in self._subscribers.values()
        )

    def get_channel_subscribers(self, channel: str) -> List[str]:
        """获取订阅指定通道的所有订阅者"""
        return [
            name for name, status in self._subscribers.items()
            if channel in status.subscriptions
        ]

    def enable_subscriber(self, name: str) -> bool:
        """启用订阅者"""
        if name not in self._subscribers:
            return False
        self._subscribers[name].state = SubscriptionState.ACTIVE
        return True

    def disable_subscriber(self, name: str) -> bool:
        """禁用订阅者"""
        if name not in self._subscribers:
            return False

        status = self._subscribers[name]
        status.state = SubscriptionState.DISABLED

        # 取消所有订阅
        for channel, sub_info in status.subscriptions.items():
            if self._sensor_pool:
                self._sensor_pool.unsubscribe(channel, sub_info.get("sub_id", name))

        return True

    def get_injection_targets(self) -> Dict[str, Any]:
        """获取注入目标配置"""
        return self._config.get("injection_targets", {})


# ─────────────────────────────────────────────────────────────────────────────
# 全局单例访问函数
# ─────────────────────────────────────────────────────────────────────────────
def get_subscription_manager() -> PerceptionSubscriptionManager:
    """获取订阅管理器实例"""
    return PerceptionSubscriptionManager.get_instance()


def initialize_perception_subscriptions() -> bool:
    """初始化感知订阅（便捷函数）"""
    mgr = PerceptionSubscriptionManager.get_instance()
    return mgr.initialize()


def get_perception_status() -> Dict[str, Any]:
    """获取感知订阅状态（便捷函数）"""
    mgr = PerceptionSubscriptionManager.get_instance()
    return mgr.get_subscription_status()
