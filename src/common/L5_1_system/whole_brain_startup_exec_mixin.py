# -*- coding: utf-8 -*-
"""
WholeBrainSystemStartupExecMixin — 初始化步骤执行/启动健康日志 Mixin（P168 拆分）

功能:
  从 whole_brain_system.py 迁出的「初始化执行/启动健康」内聚方法组（零行为变化，
  方法体逐字搬迁，含注释/docstring；签名与 self.xxx 引用保持不变）:
    - _group_by_depth: 按依赖深度分组（同深度组内无相互依赖，可并行）
    - _exec_step: 执行单个初始化步骤（线程安全, 含进度追踪）
    - _phase1_elapsed: Phase1 已耗时
    - _log_startup_health: 启动健康日志（config enabled 对账 + 别名映射命中）

职责边界:
  本 mixin ≠ WholeBrainSystemInitMixin（装配编排 Phase1/2/PostInit 聚合入口）。
  本 mixin 只承载"步骤怎么执行/健康怎么记"这组被执行原语；
  调用方为 phase1_init_mixin / phase2_init_mixin（经 MRO self.xxx 解析）。

依赖:
  - importlib / time / typing：标准库
  - SystemInitializers（common.L5_1_system.initializer.initializers）：模块级导入，
    与主文件原导入一致（initializer 包不反向依赖主文件，无循环）
  - _load_system_config（common.L5_1_system.whole_brain_system 模块级函数）：
    方法内懒加载导入（防 L5_1 内部互引循环；与 phase1_init_mixin.py 对
    _read_system_mount 的懒加载既有手法一致）
  - 实例属性经 MRO 共享：_resolve_kwargs/_init_failed_steps/_init_progress/
    _init_completed_steps/_logger/_phase1_start/_name_map/_startup_executed/
    _startup_skipped/_pending_steps（定义于主类或装配 mixin，本文件不重复定义）

MRO 安全:
  插入位置 = WholeBrainSystemInitMixin 之后、WholeBrainSystemSchedulersMixin 之前；
  四个被迁方法全库唯一原定义在主文件，既有五个 mixin + BaseModule 均无同名定义，
  插入不改变任何既有方法解析顺序。

溯源（规则U）:
  创建日期: 2026-11-17
  生成方式: AI 助手（千问工作助理·终端实施线；具体模型版本对本会话不可见，如实标注）
  变更依据: 规则G ≤1000 红线存量治理 + P168 Mixin 扩展模式（零行为变化瘦身）
  回归探针: tmp/p1039_slim_regression_probe.py（改前副本 tmp/p1039_before/）
"""
from __future__ import annotations

import importlib
import time
from typing import Any, Dict, List, Set

from common.L5_1_system.initializer.initializers import SystemInitializers


class WholeBrainSystemStartupExecMixin:
    """初始化步骤执行/启动健康日志（方法体自 whole_brain_system.py 逐字迁出）"""

    def _group_by_depth(self, sorted_steps: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """按依赖深度分组：同深度组内无相互依赖，可并行"""
        # 建立 attr/target/sub → method 的索引
        attr_to_method: Dict[str, str] = {}
        for s in sorted_steps:
            method = s.get("method", "")
            if not method:
                continue
            if s.get("attr"):
                attr_to_method[s["attr"]] = method
            if s.get("target"):
                attr_to_method[s["target"]] = method
            for sub_attr in (s.get("sub") or {}).values():
                attr_to_method[sub_attr] = method

        # 计算每个步骤的依赖方法集合
        dep_graph: Dict[str, Set[str]] = {}
        for s in sorted_steps:
            method = s.get("method", "")
            if not method:
                continue
            deps = set()
            for d in s.get("depends_on", []):
                dm = attr_to_method.get(d, "")
                if dm and dm != method:
                    deps.add(dm)
            dep_graph[method] = deps

        # BFS 深度计算
        depth: Dict[str, int] = {}
        for s in sorted_steps:
            method = s.get("method", "")
            if not method:
                continue
            if not dep_graph.get(method):
                depth[method] = 0

        changed = True
        while changed:
            changed = False
            for s in sorted_steps:
                method = s.get("method", "")
                if not method or method in depth:
                    continue
                deps = dep_graph.get(method, set())
                if deps and all(d in depth for d in deps):
                    depth[method] = max((depth.get(d, 0) for d in deps), default=0) + 1
                    changed = True

        # 按深度分组
        if not depth:
            return [list(sorted_steps)]
        max_d = max(depth.values(), default=0)
        groups: List[List[Dict]] = [[] for _ in range(max_d + 1)]
        for s in sorted_steps:
            method = s.get("method", "")
            d = depth.get(method, 0)
            groups[d].append(s)
        return [g for g in groups if g]

    def _exec_step(self, step: Dict[str, Any]):
        """执行单个初始化步骤（线程安全, 含进度追踪）"""
        method_name = step.get("method", "")
        if not method_name:
            return

        attr_name = step.get("attr")
        target = step.get("target")
        sub_map = step.get("sub", {})
        init = step.get("init", {})

        kwargs = self._resolve_kwargs(init.get("args", {}))
        python_path = step.get("python_path", "")
        init_method_name = step.get("init_method", "")
        use_dynamic = bool(python_path and init_method_name)
        result = None

        try:
            if use_dynamic:
                mod = importlib.import_module(python_path)
                fn = getattr(mod, init_method_name, None)
                if fn is None:
                    fn = getattr(SystemInitializers, method_name, None)
                    use_dynamic = False
            else:
                fn = getattr(SystemInitializers, method_name, None)

            if fn is None:
                self._init_failed_steps.append(method_name)
                return

            if use_dynamic:
                clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
                if isinstance(fn, type):
                    result = fn(**clean_kwargs) if clean_kwargs else fn()
                else:
                    result = fn(**clean_kwargs) if clean_kwargs else fn()
            else:
                result = fn(self._logger, **{
                    k: v for k, v in kwargs.items() if v is not None
                })
        except Exception as e:
            self._init_failed_steps.append(f"{method_name}: {e}")
            self._init_progress[method_name] = f"failed: {e}"
            return

        if attr_name and result is not None:
            setattr(self, attr_name, result)
        if target and result is not None:
            setattr(self, target, result)
        if sub_map and isinstance(result, dict):
            for sub_key, sub_attr in sub_map.items():
                val = result.get(sub_key)
                if val is not None:
                    setattr(self, sub_attr, val)

        self._init_completed_steps.append(method_name)
        self._init_progress[method_name] = "ok"

    def _phase1_elapsed(self) -> float:
        if hasattr(self, '_phase1_start'):
            return time.time() - self._phase1_start
        return 0.0

    def _log_startup_health(self):
        from common.L5_1_system.whole_brain_system import _load_system_config  # 懒加载防循环
        cfg = _load_system_config()
        components = cfg.get("components", {})
        nm = self._name_map
        enabled_count = 0
        missing_enabled = []
        mapped_found = 0
        for tier_name, tier_comps in components.items():
            if not isinstance(tier_comps, dict):
                continue
            for comp_name, comp_cfg in tier_comps.items():
                if not isinstance(comp_cfg, dict):
                    continue
                if comp_cfg.get("enabled", False):
                    enabled_count += 1
                    attr_val = getattr(self, comp_name, None)
                    alias_used = False
                    if attr_val is None and comp_name in nm:
                        attr_val = getattr(self, nm[comp_name], None)
                        if attr_val is not None:
                            mapped_found += 1
                        alias_used = True
                    if attr_val is None:
                        if alias_used:
                            continue
                        missing_enabled.append(comp_name)
        self._health = {
            "steps_executed": self._startup_executed,
            "steps_skipped": self._startup_skipped,
            "pending": len(self._pending_steps),
            "config_enabled": enabled_count,
            "mapped_found": mapped_found,
            "enabled_but_missing": len(missing_enabled),
            "missing_names": missing_enabled[:10],
        }
        if missing_enabled:
            self._logger.debug("[健康] config中enabled=true但运行时None: %s",
                                 ", ".join(missing_enabled[:8]))
        self._logger.info("[健康] 启动完成: %d步骤/%d跳过, config: %d启用/%d缺失, %d别名映射命中",
                          self._startup_executed, self._startup_skipped,
                          enabled_count, len(missing_enabled), mapped_found)
