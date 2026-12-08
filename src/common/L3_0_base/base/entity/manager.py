"""
实体管理器基类 — 管理一组有状态实体的通用骨架

提炼天兵代理管理、天牢囚犯管理、天工任务管理等的共同模式：
- 实体创建/部署/销毁
- 实体查询与列表
- 状态统计聚合
- 批量清理
- 完成历史记录
- 便捷执行包装

用法:
    class TianbingArmy(BaseEntityManager[TianbingAgent]):
        def _create_entity(self, entity_id, **kwargs):
            return TianbingAgent(entity_id, kwargs.get('task'))
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

T = TypeVar('T')


_logger = logging.getLogger(__name__)
class BaseEntityManager(Generic[T]):
    """实体管理器基类

    管理一组有状态实体的通用能力。子类只需实现 _create_entity()。

    适用场景：
    - 代理池管理（天兵）
    - 任务队列管理（天工）
    - 囚犯关押管理（天牢）
    - 连接池管理
    - 任何一组有生命周期的实体
    """

    def __init__(
        self,
        name: str,
        max_history: int = 100,
        entity_id_prefix: str = "entity",
    ):
        self._name = name
        self._lock = threading.RLock()
        self._entities: Dict[str, T] = {}
        self._history: List[Dict[str, Any]] = []
        self._max_history = max_history
        self._entity_id_prefix = entity_id_prefix
        self._entity_counter = 0
        self._deployed_counter = 0
        self._completed_counter = 0
        self.logger = logging.getLogger(self._name)

    def _create_entity(self, entity_id: str, **kwargs) -> T:
        """创建实体实例 — 子类必须实现

        Args:
            entity_id: 实体ID
            **kwargs: 实体初始化参数

        Returns:
            新创建的实体实例
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement _create_entity"
        )

    def _generate_id(self, hint: str = "") -> str:
        """生成实体ID"""
        self._entity_counter += 1
        suffix = f"_{hint}" if hint else ""
        return f"{self._entity_id_prefix}_{self._entity_counter}{suffix}"

    def deploy(self, **kwargs) -> T:
        """部署一个新实体

        Args:
            **kwargs: 传递给 _create_entity 的参数

        Returns:
            新创建的实体
        """
        with self._lock:
            entity_id = kwargs.pop('entity_id', None) or self._generate_id(
                hint=kwargs.get('name', '')
            )
            entity = self._create_entity(entity_id, **kwargs)
            self._entities[entity_id] = entity
            self._deployed_counter += 1
            self.logger.debug("实体 %s 已部署", entity_id)
            return entity

    def destroy(self, entity_id: str, record_history: bool = True,
                success: bool = False) -> bool:
        """销毁一个实体

        Args:
            entity_id: 实体ID
            record_history: 是否记录完成历史
            success: 历史记录标记成功还是失败

        Returns:
            是否成功销毁
        """
        with self._lock:
            entity = self._entities.pop(entity_id, None)
            if entity is None:
                return False
            if hasattr(entity, 'status'):
                try:
                    entity.status = "destroyed"
                except Exception as e:
                    _logger.debug("destroy 操作失败: %s", e)
            if record_history:
                self._record_completion(entity, success=success)
            self.logger.debug("实体 %s 已销毁", entity_id)
            return True

    def record_completion(self, entity: T, success: bool = True) -> None:
        """记录实体完成历史（public 版本，供子类/调用方使用）"""
        self._record_completion(entity, success)

    def _record_completion(self, entity: T, success: bool = True) -> None:
        """记录实体完成历史"""
        record: Dict[str, Any] = {
            "id": getattr(entity, 'entity_id',
                         getattr(entity, '_entity_id', 'unknown')),
            "success": success,
            "time": time.time(),
        }
        started = getattr(entity, 'started_at',
                          getattr(entity, '_started_at', None))
        ended = getattr(entity, 'ended_at',
                        getattr(entity, '_ended_at', None))
        if started and ended:
            record["duration_s"] = round(ended - started, 3)
        errors = getattr(entity, 'errors',
                         getattr(entity, '_error_list', None))
        if errors:
            record["errors"] = list(errors)
        self._history.append(record)
        self._completed_counter += 1
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    def get(self, entity_id: str) -> Optional[T]:
        """获取实体"""
        return self._entities.get(entity_id)

    def list_all(self) -> List[T]:
        """列出所有实体"""
        return list(self._entities.values())

    def list_by_status(self, status: str) -> List[T]:
        """按状态列出实体"""
        result = []
        for entity in self._entities.values():
            s = getattr(entity, 'status',
                        getattr(entity, '_status', None))
            if s == status:
                result.append(entity)
        return result

    def count(self) -> int:
        """实体总数"""
        return len(self._entities)

    def count_by_status(self, status: str) -> int:
        """按状态计数"""
        return len(self.list_by_status(status))

    def get_status_stats(self) -> Dict[str, int]:
        """获取各状态的统计

        Returns:
            {状态: 数量} 的字典
        """
        stats: Dict[str, int] = {}
        for entity in self._entities.values():
            s = getattr(entity, 'status',
                        getattr(entity, '_status', 'unknown'))
            stats[s] = stats.get(s, 0) + 1
        return stats

    def destroy_completed(self) -> int:
        """销毁所有已结束的实体

        Returns:
            销毁的实体数量
        """
        destroyed = 0
        for eid in list(self._entities.keys()):
            entity = self._entities.get(eid)
            if entity:
                ended = getattr(entity, 'is_ended', None)
                if ended and callable(ended):
                    if ended():
                        self.destroy(eid)
                        destroyed += 1
                else:
                    s = getattr(entity, 'status',
                                getattr(entity, '_status', ''))
                    if s in ("completed", "failed", "done", "finished",
                             "skipped", "destroyed"):
                        self.destroy(eid)
                        destroyed += 1
        return destroyed

    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取最近的完成历史

        Args:
            limit: 返回的记录数

        Returns:
            历史记录列表
        """
        return self._history[-limit:]

    def get_manager_stats(self) -> Dict[str, Any]:
        """获取管理器统计

        Returns:
            管理器级别的统计信息
        """
        with self._lock:
            return {
                "name": self._name,
                "total_active": len(self._entities),
                "total_deployed": self._deployed_counter,
                "total_completed": self._completed_counter,
                "by_status": self.get_status_stats(),
                "history_size": len(self._history),
                "max_history": self._max_history,
            }

    def execute_on(
        self,
        entity_id: str,
        fn: Callable[..., Any],
        *args, **kwargs
    ) -> Optional[Any]:
        """在实体上执行一个函数，自动更新状态

        Args:
            entity_id: 实体ID
            fn: 要执行的函数
            *args, **kwargs: 函数参数

        Returns:
            函数返回值，实体不存在返回 None
        """
        entity = self.get(entity_id)
        if entity is None:
            return None
        if hasattr(entity, 'status'):
            try:
                entity.status = "running"
            except Exception as e:
                _logger.debug("execute_on 操作失败: %s", e)
        elif hasattr(entity, '_status'):
            try:
                entity.status = "running"
            except Exception as e:
                _logger.debug("execute_on 操作失败: %s", e)
        try:
            result = fn(*args, **kwargs)
            if hasattr(entity, 'status'):
                try:
                    entity.status = "completed"
                except Exception as e:
                    _logger.debug("execute_on 操作失败: %s", e)
            self._record_completion(entity, success=True)
            return result
        except Exception as e:
            if hasattr(entity, 'status'):
                try:
                    entity.status = "failed"
                except Exception as e:
                    _logger.debug("execute_on 操作失败: %s", e)
            if hasattr(entity, 'add_error'):
                entity.add_error(str(e))
            self._record_completion(entity, success=False)
            return None

    @property
    def name(self) -> str:
        return self._name

    def __len__(self) -> int:
        return len(self._entities)

    def __contains__(self, entity_id: str) -> bool:
        return entity_id in self._entities
