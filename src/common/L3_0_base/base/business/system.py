"""
业务系统基类 — 所有 C4 独立业务系统的统一骨架

提炼天网、天书、天兵等系统的共同模式：
- 配置管理与目录初始化
- 子组件注册与绑定
- 生命周期管理（bootstrap/shutdown）
- 标准化统计报告
- 健康检查
- 线程安全

用法:
    class TianshuSystem(BaseBusinessSystem):
        def _init_components(self):
            self.collector = KnowledgeCollector()
            self.storage = GraphStorage()

        def _bind_components(self):
            self.sync.bind_storage(self.storage)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional


class BaseBusinessSystem:
    """业务系统基类

    所有 C4 同级独立系统的统一骨架，提供：
    - 配置管理
    - 子组件注册表
    - 生命周期（bootstrap / shutdown）
    - 标准化统计报告
    - 健康检查
    - 线程安全保护
    - 模型桥接器接入 (self.bridge)

    依赖模型的子类通过 self.bridge 访问 L4 模型层:
        self.bridge.infer(...)        # 推理
        self.bridge.train_step(...)   # 训练
        self.bridge.get_cognitive_state()  # 状态查询
    """

    def __init__(self, name: str = None, config: Optional[Dict[str, Any]] = None):
        self._name = name or self.__class__.__name__
        self._config = config or {}
        self._lock = threading.RLock()
        self._started_at: float = time.time()
        self._bootstrapped: bool = False
        self._shutting_down: bool = False
        self._components: Dict[str, Any] = {}
        self._health_status: Dict[str, Any] = {
            "healthy": True,
            "last_check": time.time(),
            "errors": [],
        }
        self.logger = logging.getLogger(self._name)
        # 模型-系统桥接器 (懒初始化，子类可通过 bridge 属性访问 L4 模型层)
        self._bridge = None
        self._init_components()
        self._bind_components()

    def _init_components(self) -> None:
        """初始化子组件 — 子类重写此方法创建所有子组件"""
        pass

    def _bind_components(self) -> None:
        """绑定子组件间的依赖关系 — 子类重写此方法"""
        pass

    def bootstrap(self, **kwargs) -> int:
        """启动系统，初始化所有组件

        Returns:
            初始化的条目数或状态码
        """
        with self._lock:
            if self._bootstrapped:
                self.logger.debug("系统已启动，跳过 bootstrap")
                return 0
            try:
                count = self._on_bootstrap(**kwargs)
                self._bootstrapped = True
                self._health_status["healthy"] = True
                self.logger.info("系统 %s 启动完成", self._name)
                return count
            except Exception as e:
                self.logger.error("系统 %s 启动失败: %s", self._name, e)
                self._health_status["healthy"] = False
                self._health_status["errors"].append(str(e))
                raise

    def _on_bootstrap(self, **kwargs) -> int:
        """bootstrap 具体逻辑 — 子类重写

        Returns:
            初始化的条目数
        """
        return 0

    def shutdown(self) -> None:
        """关闭系统，清理资源"""
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            try:
                self._on_shutdown()
                self._bootstrapped = False
                self.logger.info("系统 %s 已关闭", self._name)
            except Exception as e:
                self.logger.error("系统 %s 关闭异常: %s", self._name, e)

    def _on_shutdown(self) -> None:
        """shutdown 具体逻辑 — 子类重写"""
        pass

    def register_component(self, name: str, component: Any) -> None:
        """注册子组件

        Args:
            name: 组件名称
            component: 组件实例
        """
        with self._lock:
            self._components[name] = component

    def get_component(self, name: str) -> Optional[Any]:
        """获取子组件"""
        return self._components.get(name)

    def list_components(self) -> List[str]:
        """列出所有子组件名称"""
        return list(self._components.keys())

    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息

        Returns:
            包含各组件统计的字典
        """
        with self._lock:
            stats: Dict[str, Any] = {
                "system": self._name,
                "uptime_sec": round(time.time() - self._started_at, 1),
                "bootstrapped": self._bootstrapped,
                "components": list(self._components.keys()),
            }
            for name, comp in self._components.items():
                if hasattr(comp, "get_stats") and callable(comp.get_stats):
                    try:
                        stats[name] = comp.get_stats()
                    except Exception as e:
                        stats[name] = {"error": str(e)}
            extra = self._build_stats()
            stats.update(extra)
            return stats

    def _build_stats(self) -> Dict[str, Any]:
        """子类重写此方法添加额外统计字段

        Returns:
            额外的统计字段
        """
        return {}

    def check_health(self) -> Dict[str, Any]:
        """健康检查

        Returns:
            健康状态字典
        """
        with self._lock:
            self._health_status["last_check"] = time.time()
            self._health_status["healthy"] = True
            component_health = {}
            for name, comp in self._components.items():
                if hasattr(comp, "is_healthy") and callable(comp.is_healthy):
                    try:
                        ok = comp.is_healthy()
                        component_health[name] = ok
                        if not ok:
                            self._health_status["healthy"] = False
                    except Exception as e:
                        component_health[name] = False
                        self._health_status["healthy"] = False
            extra = self._on_health_check()
            self._health_status.update(extra)
            self._health_status["components"] = component_health
            return dict(self._health_status)

    def _on_health_check(self) -> Dict[str, Any]:
        """子类重写此方法添加自定义健康检查

        Returns:
            额外的健康检查字段
        """
        return {}

    def is_healthy(self) -> bool:
        """系统是否健康"""
        return self.check_health().get("healthy", False)

    @property
    def bridge(self):
        """获取模型-系统桥接器 (懒初始化)

        依赖模型的子类通过此属性访问 L4 模型层:
            result = self.bridge.infer("context")
            self.bridge.train_step("text")
        """
        if self._bridge is None:
            from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge
            self._bridge = get_model_system_bridge()
        return self._bridge

    @property
    def name(self) -> str:
        return self._name

    @property
    def bootstrapped(self) -> bool:
        return self._bootstrapped

    @property
    def uptime(self) -> float:
        return time.time() - self._started_at
