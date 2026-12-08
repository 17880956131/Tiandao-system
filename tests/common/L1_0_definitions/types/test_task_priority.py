# -*- coding: utf-8 -*-
"""T5 专项：TaskPriority 类型漂移导致的运行时崩溃回归测试
"""
from __future__ import annotations

import pytest

from common.L1_0_definitions.types.task_types import TaskPriority, StcTaskType


# ═══════════════════════════════════════════════════════════
#  TaskPriority 本身接口
# ═══════════════════════════════════════════════════════════


class TestTaskPriorityInterface:
    """TaskPriority 类常量 / value / 单参构造"""

    def test_constants_are_instances(self):
        assert isinstance(TaskPriority.NORMAL, TaskPriority)
        assert isinstance(TaskPriority.HIGH, TaskPriority)
        assert isinstance(TaskPriority.LOW, TaskPriority)
        assert isinstance(TaskPriority.CRITICAL, TaskPriority)
        assert isinstance(TaskPriority.URGENT, TaskPriority)

    def test_constants_value_levels(self):
        assert TaskPriority.LOW.value == 0
        assert TaskPriority.NORMAL.value == 1
        assert TaskPriority.HIGH.value == 2
        assert TaskPriority.CRITICAL.value == 3
        assert TaskPriority.URGENT.value == 3

    def test_single_arg_int(self):
        assert TaskPriority(0).value == 0
        assert TaskPriority(1).value == 1
        assert TaskPriority(2).value == 2
        assert TaskPriority(3).value == 3

    def test_single_arg_str(self):
        assert TaskPriority("low").value == 0
        assert TaskPriority("medium").value == 1
        assert TaskPriority("high").value == 2
        assert TaskPriority("critical").value == 3

    def test_single_arg_default(self):
        assert TaskPriority().value == 1
        assert TaskPriority(None).value == 1

    def test_full_constructor_preserves_scheduling(self):
        a = TaskPriority(task_id="a", priority="high", estimated_duration=1.0)
        b = TaskPriority(task_id="b", priority="low", estimated_duration=1.0)
        assert a.weight > b.weight
        assert a < b
        assert a.value == 2
        assert b.value == 0


# ═══════════════════════════════════════════════════════════
#  BrokerTask / TaskQueue（pipelines）
# ═══════════════════════════════════════════════════════════


class TestBrokerTask:
    """BrokerTask.to_dict/from_dict 不再因 .value 崩溃"""

    def test_to_dict_priority_is_int(self):
        from common.L4_0_engines.pipelines.tasks._types import BrokerTask, BrokerTaskType

        t = BrokerTask(task_id="t1", type=BrokerTaskType.GA_EVALUATE, payload={})
        d = t.to_dict()
        assert isinstance(d["priority"], int)

    def test_from_dict_priority_roundtrip(self):
        from common.L4_0_engines.pipelines.tasks._types import BrokerTask

        t = BrokerTask.from_dict(
            {"task_id": "t1", "type": "ga_evaluate", "payload": {}, "priority": 2}
        )
        assert t.priority.value == 2

    def test_default_priority_is_normal(self):
        from common.L4_0_engines.pipelines.tasks._types import BrokerTask, BrokerTaskType

        t = BrokerTask(task_id="t2", type=BrokerTaskType.KG_ANALYZE, payload={})
        assert isinstance(t.priority, TaskPriority)
        assert t.priority.value == 1


class TestTaskQueue:
    """TaskQueue 目录映射 / 排序 / 读取不再因 .value 崩溃"""

    def test_task_path_no_crash(self, tmp_path):
        from common.L4_0_engines.pipelines.tasks.task_broker import TaskQueue

        q = TaskQueue(queue_dir=tmp_path)
        p = q._task_path("task1", TaskPriority.NORMAL)
        assert p.name == "task1.json"
        assert "1_normal" in str(p)

    def test_push_and_list_no_crash(self, tmp_path):
        from common.L4_0_engines.pipelines.tasks._types import BrokerTask, BrokerTaskType
        from common.L4_0_engines.pipelines.tasks.task_broker import TaskQueue

        q = TaskQueue(queue_dir=tmp_path)
        q.push(BrokerTask(task_id="a", type=BrokerTaskType.KG_ANALYZE, payload={}))
        tasks = q.list_tasks()
        assert len(tasks) == 1
        assert isinstance(tasks[0].priority.value, int)


# ═══════════════════════════════════════════════════════════
#  STC Task / serializer
# ═══════════════════════════════════════════════════════════


class TestStcTask:
    """STC Task.to_dict 不再因 .value 崩溃"""

    def test_to_dict_priority_is_int(self):
        from common.L4_0_engines.stc.tasks._types import Task

        t = Task(task_id="t1", task_type=StcTaskType.SYSTEM_SCAN, data={}, priority=TaskPriority.NORMAL)
        d = t.to_dict()
        assert isinstance(d["priority"], int)


class TestSerializer:
    """serializer.deserialize_task 不再因单参构造崩溃"""

    def test_deserialize_roundtrip(self):
        from common.L4_0_engines.stc.utils.serializer import deserialize_task, serialize_task
        from common.L4_0_engines.stc.tasks._types import Task

        t = Task(task_id="t1", task_type=StcTaskType.SYSTEM_SCAN, data={}, priority=TaskPriority.NORMAL)
        raw = serialize_task(t)
        restored = deserialize_task(raw)
        assert restored.task_id == "t1"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
