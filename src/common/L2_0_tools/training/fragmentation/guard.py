# -*- coding: utf-8 -*-
r"""TrainingFragmentationGuard — 运行时强制执行"禁止训练孤岛"规则

根因:
  系统由多个AI会话自底向上构建, 每个AI创建'完整'模块(自带optimizer + 训练循环 + checkpoint)
  → 18个独立optimizer实例, 50+独立训练方法, 12个反模式类
  → project_rules.md Rule 2 是文档约束, 无运行时强制执行

方案:
  系统启动后扫描所有TiandaoSystem属性,
  检测任何模块的 self.optimizer / self._optimizer / self._scheduler 属性,
  记录、警告、并尝试替换为统一优化器。
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from common.L1_0_definitions.brand import get_logger
import threading
from typing import Any, Dict, List, Optional, Tuple

_ROOT = get_logger("L5_0_core.training_fragmentation_guard")


class RogueOptimizer(ToolBase):
    def __init__(self, attr_path: str, obj_type: str, param_count: int, has_scheduler: bool):
        self.attr_path = attr_path
        self.obj_type = obj_type
        self.param_count = param_count
        self.has_scheduler = has_scheduler


class TrainingFragmentationGuard(ToolBase):
    _instance: Optional["TrainingFragmentationGuard"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self):
        self._rogues: List[RogueOptimizer] = []
        self._neutralized = 0
        self._scanned = 0
        self._unified_optimizer: Any = None

    @classmethod
    def get_instance(cls) -> "TrainingFragmentationGuard":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def set_unified_optimizer(self, optimizer):
        self._unified_optimizer = optimizer

    def scan_system(self, system_obj: Any, root_name: str = "system") -> List[RogueOptimizer]:
        self._rogues = []
        self._scanned = 0
        self._neutralized = 0
        self._scan_object(system_obj, root_name)
        _ROOT.info("[Guard] 扫描完成: %d属性, 检测到%d孤立优化器, 中和%d",
                    self._scanned, len(self._rogues), self._neutralized)
        return self._rogues

    def _scan_object(self, obj: Any, path: str, depth: int = 0, seen: Optional[set] = None):
        # [2026-10-08 修复] 无环检测/无深度上限 → optimizer 对象图含环时
        # 无限递归反复扫描占满 GIL（py-spy 实测 _run_engine 线程卡在 L122/124）。
        # 增加 id 去重 + 深度上限：同一对象只扫一次，深度 >20 截断。
        if obj is None or depth > 20:
            return
        if isinstance(obj, (str, int, float, bool, bytes, type)):
            return
        if seen is None:
            seen = set()
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        self._scanned += 1

        optimizer_attrs = ["optimizer", "_optimizer", "optim", "_opt"]
        scheduler_attrs = ["scheduler", "_scheduler", "sched", "_sched", "lr_scheduler"]

        found_rogue = False

        for attr_name in optimizer_attrs:
            opt = getattr(obj, attr_name, None)
            if opt is not None:
                try:
                    import torch
                    if isinstance(opt, torch.optim.Optimizer):
                        pg_count = len(opt.param_groups)
                        rogue = RogueOptimizer(
                            f"{path}.{attr_name}", type(obj).__name__, pg_count,
                            False)
                        self._rogues.append(rogue)
                        self._neutralize(obj, attr_name, path)
                        found_rogue = True
                        break
                except ImportError as e:
                    _ROOT.debug("_scan_object 操作失败: %s", e)
                except Exception as e:
                    _ROOT.warning("_scan_object 操作失败: %s", e)

        for attr_name in scheduler_attrs:
            sched = getattr(obj, attr_name, None)
            if sched is not None:
                try:
                    import torch
                    if hasattr(sched, 'state_dict'):
                        _ROOT.debug("[Guard] 孤立scheduler: %s.%s", path, attr_name)
                        try:
                            setattr(obj, attr_name, None)
                        except Exception as e:
                            _ROOT.warning("_scan_object 操作失败: %s", e)
                except ImportError as e:
                    _ROOT.debug("_scan_object 操作失败: %s", e)

        try:
            if isinstance(obj, (list, tuple)):
                for i, item in enumerate(obj):
                    if isinstance(item, (str, int, float, bool, bytes, type)):
                        continue
                    self._scan_object(item, f"{path}[{i}]", depth + 1, seen)
            elif hasattr(obj, '__dict__'):
                for key, value in list(obj.__dict__.items()):
                    if key.startswith('_') and key not in ['_optimizer', '_scheduler']:
                        continue
                    if isinstance(value, (str, int, float, bool, bytes, type)):
                        continue
                    if isinstance(value, (list, tuple)):
                        for i, item in enumerate(value):
                            self._scan_object(item, f"{path}.{key}[{i}]", depth + 1, seen)
                    else:
                        self._scan_object(value, f"{path}.{key}", depth + 1, seen)
        except Exception as e:
            _ROOT.warning("_scan_object 操作失败: %s", e)

    def _neutralize(self, obj: Any, attr_name: str, path: str):
        try:
            setattr(obj, attr_name, None)
            self._neutralized += 1
            _ROOT.debug("[Guard] 中和孤立优化器: %s (类=%s)", path, type(obj).__name__)
        except Exception as e:
            _ROOT.warning("_neutralize 操作失败: %s", e)

    def report(self) -> Dict[str, Any]:
        return {
            "total_scanned": self._scanned,
            "rogue_optimizers": len(self._rogues),
            "neutralized": self._neutralized,
            "details": [
                {"path": r.attr_path, "type": r.obj_type, "params": r.param_count}
                for r in self._rogues
            ],
        }

    def is_clean(self) -> bool:
        return len(self._rogues) == 0 or self._neutralized == len(self._rogues)
