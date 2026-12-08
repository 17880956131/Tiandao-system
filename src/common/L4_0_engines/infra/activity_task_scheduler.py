# -*- coding: utf-8 -*-
"""
任务-活动分层调度器（引擎层，P515 专项）
========================================

三层模型（生物本能类比）：
  底座层：训练推理循环——持续数据吞吐→智能上升，保底资源（任务期间适度降频，不归零）
  活动层：本能循环——感知/自主探索/学习循环，可降频，不可杀
  任务层：用户/模型请求——有终态，闭环即释放，优先获取增量资源

判据（来源标签法）：source=user / source=model → 任务；source=internal → 活动。
不经过任何"请求-响应窗口"的内部循环一律活动；任务只在窗口（用户 API / 模型
决策出口）内创建。

与 SchedulerArbitration（P500 引擎层环节仲裁）的分工：
  - SchedulerArbitration 负责"本 tick 跑哪个环节"（train/service/decide/perceive/idle
    按 priority 裁决 winner + 状态机迁移合法性）；
  - 本组件提供"任务-活动"维度（来源标签分类 + 任务生命周期 + 活动降频档位 +
    底座保底），消费方（ServeTrainCoordinator/AutonomousLoop/learn_orchestrator）
    只读查询 interval_scale()/should_downshift()，不反向依赖仲裁器。

配置驱动：configs/systems/activity_task_scheduler.yaml → activity_task_scheduler 段。
默认关零回归（enabled:false 时所有接口返回安全默认值：不注册任务、不降频）。

典型流程：
  # 用户请求进入（brain.py /api/brain/think）
  sched = get_activity_task_scheduler()
  tid = sched.begin_task(source="user", name="think")
  try:
      resp = _execute_think(req)   # 推理期间：活动循环自动降频
  finally:
      sched.end_task(tid)          # 闭环即释放
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger("ActivityTaskScheduler")

_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

_LEGACY_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "systems",
                                   "activity_task_scheduler.yaml")

# P327：优先走配置路由（config_router 自动扫描注册 systems_activity_task_scheduler）；
# 短名 / 路由不可用 → 降级文件路径（L8 自护，不崩）
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _DEFAULT_CONFIG_PATH = (
        _get_cfg("systems_activity_task_scheduler", required=False)
        or _get_cfg("activity_task_scheduler", required=False)
        or _LEGACY_CONFIG_PATH
    )
except Exception as e:  # noqa: BLE001 — 路由不可用时保留降级路径
    logger.debug("activity_task_scheduler 执行失败: %s", e)
    _DEFAULT_CONFIG_PATH = _LEGACY_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("activity_task_scheduler", {}) or {})
    except Exception as e:
        logger.warning("任务-活动调度器配置加载失败（用缺省）: %s", e)
    return {}


class ActivityTaskScheduler:
    """任务-活动分层调度器（引擎层，配置驱动，默认关）

    来源标签分类（user/model → 任务；internal → 活动）
    + 任务生命周期（begin_task/end_task，超时自动失效）
    + 活动降频门控（interval_scale/should_downshift）
    + 底座保底（base_roles 任务期间适度降频，不归零）。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))
        if not self.enabled:
            self.failed_reason = "activity_task_scheduler.enabled=false（默认关闭，安全）"
            return

        # 角色分层（配置驱动）
        self.base_roles = set(cfg.get("base_roles", ["train"]))
        self.activity_roles = set(cfg.get("activity_roles",
                                           ["perceive", "decide", "learn", "autonomous"]))

        # 降频档位
        d = (cfg.get("downshift", {}) or {})
        self.downshift_enabled = bool(d.get("enabled", True))
        self.downshift_interval_scale = max(1.0, float(d.get("interval_scale", 4.0)))
        self.min_frequency = min(1.0, max(0.0, float(d.get("min_frequency", 0.25))))
        # 优先级联动降频：高优先级任务 → 活动降频更狠（level 0-3 → scale）
        _ps = (d.get("priority_scale", {}) or {})
        self.priority_scale = {
            str(k): max(1.0, float(v)) for k, v in _ps.items()}

        # 底座保底
        b = (cfg.get("base_floor", {}) or {})
        self.base_interval_scale = max(1.0, float(b.get("interval_scale", 2.0)))

        # 任务默认
        t = (cfg.get("task_defaults", {}) or {})
        self.task_max_duration_s = float(t.get("max_duration_s", 300))
        self.task_priority = int(t.get("priority", 2))
        # 资源预算（priority level -> {cpu_pct, mem_mb, duration_s}）
        _rb = (t.get("resource_budget", {}) or {})
        self.resource_budget: Dict[str, Dict[str, float]] = {}
        for _k, _v in _rb.items():
            if isinstance(_v, dict):
                self.resource_budget[str(_k)] = {
                    "cpu_pct": float(_v.get("cpu_pct", 0.5)),
                    "mem_mb": float(_v.get("mem_mb", 1024)),
                    "duration_s": float(_v.get("duration_s", self.task_max_duration_s)),
                }

        # 来源规则
        sr = (cfg.get("source_rules", {}) or {})
        self.source_rules = {"user": "task", "model": "task",
                             "internal": "activity", **sr}

        # 外部任务感知（task_broker 队列打通：未终结任务 → 视为任务存在）
        ext = (cfg.get("external_task_sources", {}) or {})
        self.ext_enabled = bool(ext.get("enabled", False))
        self.ext_backend = str(ext.get("backend", "file")).lower()
        self.ext_queue_dir = str(ext.get("queue_dir", "")) or str(
            Path.home() / ".tiandao" / "task_queue")
        self.ext_redis_url = str(ext.get("redis_url", ""))
        self.ext_poll_interval_s = max(0.5, float(ext.get("poll_interval_s", 2.0)))

        # [P515-A4] 本能注册表联动：activity_roles 从 instinct_registry 自动派生
        # （registry mechanisms 中 tier=instinct 的机制 key 按 role_map 映射 →
        #  并入活动角色。本能=活动恒定，修复手工配置漂移；读取失败保留配置 L8）。
        il = (cfg.get("instinct_registry_link", {}) or {})
        self.instinct_registry_link_enabled = bool(il.get("enabled", True))
        self.instinct_registry_config = str(il.get("config", "instinct_registry"))
        self.instinct_role_map = dict(il.get("role_map", {}) or {})
        self._derived_roles: set = set()
        self._instinct_registry_ok = False

        # [P515-A5] 任务内存预算服从 P485 内存水位（85% 物理；防任务预算超水位
        # 触发安全跳步）。psutil 不可用 → 不钳制。
        self.cap_budget_to_mem_waterline = bool(
            t.get("cap_budget_to_mem_waterline", True))

        # 运行态
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._seq = 0
        self._lock = threading.Lock()
        self._stats = {"tasks_begin": 0, "tasks_end": 0, "tasks_expired": 0,
                       "rejected_internal": 0}
        self._ext_last_poll = 0.0
        self._ext_has_pending = False
        self._ext_queue: Any = None
        self._ext_redis_client: Any = None
        self.ok = True
        self._derive_instinct_roles()
        logger.info("任务-活动分层调度器激活: base=%s activity=%s 降频x%.0f 底座x%.0f 外部任务=%s",
                    sorted(self.base_roles), sorted(self.activity_roles),
                    self.downshift_interval_scale, self.base_interval_scale,
                    self.ext_enabled)

    # ---------- ① 任务生命周期 ----------
    def _norm_priority(self, priority: Any) -> int:
        """归一化优先级 → level 0-3（int / 字符串 / TaskPriority dataclass）。

        None → 配置默认 task_defaults.priority。
        """
        if priority is None:
            return max(0, min(3, int(self.task_priority)))
        if isinstance(priority, int):
            return max(0, min(3, priority))
        if isinstance(priority, str):
            return max(0, min(3, {
                "low": 0, "normal": 1, "medium": 1,
                "high": 2, "critical": 3, "urgent": 3,
            }.get(priority.lower(), 1)))
        # TaskPriority dataclass（L1 层）
        v = getattr(priority, "value", None)
        if isinstance(v, int):
            return max(0, min(3, v))
        return max(0, min(3, {
            "low": 0, "normal": 1, "medium": 1,
            "high": 2, "critical": 3, "urgent": 3,
        }.get(str(getattr(priority, "priority", "")).lower(), 1)))

    def _budget_for(self, level: int) -> Dict[str, float]:
        """按优先级 level 取资源预算（cpu_pct / mem_mb / duration_s）。"""
        return self.resource_budget.get(str(level), {
            "cpu_pct": 0.5, "mem_mb": 1024,
            "duration_s": self.task_max_duration_s,
        })

    def _derive_instinct_roles(self) -> None:
        """[P515-A4] 从 instinct_registry 派生活动角色并入 activity_roles。

        registry mechanisms 中 tier=instinct 的机制 key 按 role_map 映射到
        ATS 角色 → 并集写入 activity_roles（本能=活动恒定，修复配置漂移）。
        读取失败/映射缺失 → 保留配置（L8 不阻断、不硬失败）。
        """
        if not self.instinct_registry_link_enabled:
            return
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            reg = load_yaml_config(self.instinct_registry_config) or {}
            mechs = reg.get("mechanisms", {}) or {}
            derived: set = set()
            for rkey, roles in (self.instinct_role_map or {}).items():
                m = mechs.get(rkey) or {}
                if isinstance(m, dict) and m.get("tier") == "instinct":
                    derived.update(str(x) for x in roles)
            if derived:
                self.activity_roles = self.activity_roles | derived
                self._derived_roles = derived
                self._instinct_registry_ok = True
                logger.info("instinct_registry 派生活动角色并入: %s",
                            sorted(derived))
        except Exception as e:  # noqa: BLE001 — L8：registry 不可用 → 保留配置
            logger.warning("instinct_registry 派生失败（保留配置 activity_roles）: %s", e)

    def _mem_waterline_mb(self) -> float:
        """[P515-A5] 物理内存 85% 水位（与 P485 跳步同口径）。

        [P515 修复] 去 psutil：psutil 查询在 Windows Job Object 环境下可触发
        进程静默退出（P490 实证）。Windows 用 ctypes GlobalMemoryStatusEx 直调；
        非 Windows 保留 psutil 降级；失败 → 不钳制（float("inf")）。
        """
        try:
            if sys.platform == "win32":
                import ctypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                m = MEMORYSTATUSEX()
                m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) \
                        and m.ullTotalPhys > 0:
                    return m.ullTotalPhys * 0.85 / 1024 / 1024
            else:
                import psutil
                _vm = psutil.virtual_memory()
                if _vm.total > 0:
                    return _vm.total * 0.85 / 1024 / 1024
        except Exception as e:  # noqa: BLE001 — 查询失败 → 不钳制
            logger.warning("_mem_waterline_mb 执行失败: %s", e)
        return float("inf")

    def begin_task(self, source: str = "user", name: Optional[str] = None,
                   max_duration_s: Optional[float] = None,
                   priority: Any = None) -> str:
        """注册任务（仅 user/model 来源）；internal 来源拒绝（返回空串）。

        priority：int(0-3) / "low..critical" / TaskPriority —— 按优先级取
        资源预算（cpu_pct/mem_mb/duration_s），高优先级任务活动降频更狠。
        """
        if not self.enabled:
            return ""
        if self.source_rules.get(source, "activity") != "task":
            self._stats["rejected_internal"] += 1
            return ""
        level = self._norm_priority(priority)
        budget = self._budget_for(level)
        mem_mb = float(budget.get("mem_mb", 1024))
        # [P515-A5] 预算服从 P485 内存水位（85% 物理）：任务 mem 预算不超水位，
        # 避免任务运行触发内存安全跳步（安全 > 优化）。
        if self.cap_budget_to_mem_waterline:
            mem_mb = min(mem_mb, self._mem_waterline_mb())
        with self._lock:
            self._seq += 1
            tid = f"task-{self._seq}"
            self._tasks[tid] = {
                "source": source,
                "name": name or "",
                "started_at": time.time(),
                "deadline": time.time() + float(
                    max_duration_s if max_duration_s is not None
                    else budget.get("duration_s", self.task_max_duration_s)),
                "priority": self.task_priority,
                "priority_level": level,
                "cpu_pct": float(budget.get("cpu_pct", 0.5)),
                "mem_mb": mem_mb,
            }
            self._stats["tasks_begin"] += 1
            return tid

    def end_task(self, task_id: str) -> bool:
        """任务闭环 → 释放（资源恢复）。"""
        if not self.enabled:
            return False
        with self._lock:
            if task_id in self._tasks:
                del self._tasks[task_id]
                self._stats["tasks_end"] += 1
                return True
            return False

    # ---------- ② 状态查询 ----------
    def task_active(self) -> bool:
        """是否存在任务（内部用户/模型任务 + 外部 task_broker 队列任务）。

        内部任务超时自动失效释放；外部任务节流轮询（PENDING/QUEUED → 存在）。
        """
        if not self.enabled:
            return False
        now = time.time()
        with self._lock:
            stale = [tid for tid, m in self._tasks.items()
                     if m["deadline"] < now]
            for tid in stale:
                del self._tasks[tid]
                self._stats["tasks_expired"] += 1
            if self._tasks:
                return True
        # 外部任务（task_broker 队列打通）
        if self.ext_enabled:
            return self._poll_external_tasks()
        return False

    def _poll_external_tasks(self) -> bool:
        """外部任务感知（节流缓存）：外部队列存在未终结任务 → 任务存在。

        backend 支持：
          - file（默认）：TaskQueue.list_tasks 状态判断（终结态 completed/failed/
            cancelled/skipped 不视为任务）；
          - redis：tiandao:queue:* 各 stream 长度求和 > 0（未消费任务存在）；
          - rabbitmq：TaskQueue 的 rabbitmq push 未实现完整（落 file），
            外部感知同 file 语义（文档注明依赖 task_broker 后端就绪）。
        """
        _TERMINAL = ("completed", "failed", "cancelled", "skipped")
        now = time.time()
        if now - self._ext_last_poll < self.ext_poll_interval_s:
            return self._ext_has_pending
        self._ext_last_poll = now
        try:
            if self.ext_backend == "redis":
                # Redis 后端：自持连接，不触碰 TaskQueue 内部状态（P438 O3）
                self._ext_has_pending = self._redis_has_tasks()
                return self._ext_has_pending
            if self._ext_queue is None:
                from pathlib import Path
                from common.L4_0_engines.pipelines.tasks._types import QueueBackend
                from common.L4_0_engines.pipelines.tasks.task_broker import TaskQueue
                self._ext_queue = TaskQueue(
                    backend=QueueBackend.FILE,
                    queue_dir=Path(self.ext_queue_dir),
                )
            # file（含 rabbitmq 降级）
            tasks = self._ext_queue.list_tasks() or []
            pending = False
            for t in tasks:
                st = getattr(t, "status", None)
                if isinstance(st, str):
                    st_l = st.lower()
                else:
                    st_l = str(getattr(st, "value", "")).lower()
                if st_l not in _TERMINAL:
                    pending = True
                    break
            self._ext_has_pending = pending
        except Exception as e:  # noqa: BLE001 — L8：外部队列不可用 → 无外部任务（不阻断）
            logger.warning("外部任务感知失败（降级无外部任务）: %s", e)
            self._ext_has_pending = False
        return self._ext_has_pending

    def _redis_has_tasks(self) -> bool:
        """Redis 后端：tiandao:queue:* 各 stream 长度求和 > 0（未消费任务存在）。

        自持连接（节流轮询 2s/次，连接可接受）；不访问 TaskQueue 内部（P438 O3）。
        """
        if not self.ext_redis_url:
            return False
        try:
            import redis as _redis
            if self._ext_redis_client is None:
                self._ext_redis_client = _redis.Redis.from_url(
                    self.ext_redis_url, decode_responses=True)
                self._ext_redis_client.ping()
            keys = self._ext_redis_client.keys("tiandao:queue:*")
            if not keys:
                return False
            total = 0
            for k in keys:
                total += int(self._ext_redis_client.xlen(k))
            return total > 0
        except Exception as e:  # noqa: BLE001 — L8：Redis 不可用 → 无外部任务
            logger.warning("Redis 外部任务感知失败: %s", e)
            return False

    def active_tasks(self) -> Dict[str, Dict[str, Any]]:
        """当前有效任务快照（含来源/名称/剩余时间/优先级/资源预算）。"""
        if not self.enabled:
            return {}
        now = time.time()
        with self._lock:
            return {tid: {
                "source": m["source"], "name": m["name"],
                "remaining_s": round(max(0.0, m["deadline"] - now), 1),
                "priority": m["priority"],
                "priority_level": m["priority_level"],
                "cpu_pct": m["cpu_pct"], "mem_mb": m["mem_mb"],
            } for tid, m in self._tasks.items() if m["deadline"] >= now}

    # ---------- ③ 活动降频门控（消费方只读查询） ----------
    def _active_priority_scale(self) -> float:
        """当前任务中最高优先级对应的活动降频强度（priority_scale[level]）。"""
        with self._lock:
            levels = [m.get("priority_level", 1)
                      for m in self._tasks.values()
                      if m.get("deadline", 0) >= time.time()]
        if not levels:
            return self.downshift_interval_scale
        top = max(levels)
        return float(self.priority_scale.get(str(top),
                                             self.downshift_interval_scale))

    def interval_scale(self, role: str) -> float:
        """活动角色在任务存在期间的间隔放大系数。

        - 无任务 / 未启用 / 降频关闭：恒 1.0（零回归）；
        - 底座角色（base_roles）：任务期间 base_interval_scale（保底，不归零）；
        - 活动角色（activity_roles）：任务期间按最高任务优先级取 priority_scale
          （无优先级档位时用 downshift_interval_scale）；
        - 其他角色：1.0（不参与分级，不误伤）。
        """
        if (not self.enabled) or (not self.downshift_enabled):
            return 1.0
        if not self.task_active():
            return 1.0
        if role in self.base_roles:
            return self.base_interval_scale
        if role in self.activity_roles:
            return self._active_priority_scale()
        return 1.0

    def should_downshift(self, role: str) -> bool:
        """任务存在且该角色应降频（interval_scale > 1）。"""
        return self.interval_scale(role) > 1.01

    # ---------- ④ 报告 ----------
    def status(self) -> Dict[str, Any]:
        """调度器激活报告：分层 / 降频档位 / 任务快照 / 统计。"""
        return {
            "enabled": self.enabled, "ok": self.ok,
            "failed_reason": self.failed_reason,
            "base_roles": sorted(self.base_roles),
            "activity_roles": sorted(self.activity_roles),
            "downshift_interval_scale": self.downshift_interval_scale,
            "priority_scale": {k: v for k, v in sorted(self.priority_scale.items())},
            "base_interval_scale": self.base_interval_scale,
            "resource_budget": {k: dict(v) for k, v in sorted(self.resource_budget.items())},
            "instinct_registry_ok": self._instinct_registry_ok,
            "derived_roles": sorted(self._derived_roles),
            "cap_budget_to_mem_waterline": self.cap_budget_to_mem_waterline,
            "task_active": self.task_active(),
            "active_tasks": self.active_tasks(),
            "stats": dict(self._stats),
        }


# ---------- 模块级单例（与 get_os_adapter / get_learn_orchestrator 同风格） ----------
_SINGLETON: Optional[ActivityTaskScheduler] = None
_SINGLETON_LOCK = threading.Lock()


def get_activity_task_scheduler(config: Optional[Dict[str, Any]] = None
                                ) -> ActivityTaskScheduler:
    """懒加载单例（进程内唯一，跨消费方共享任务状态）。"""
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = ActivityTaskScheduler(config)
    return _SINGLETON


# ---------- 统一打标工具（自动分配标签） ----------
@contextmanager
def task_scope(source: str = "user", name: Optional[str] = None,
               max_duration_s: Optional[float] = None):
    """统一打标上下文：进入自动 begin_task，退出自动 end_task（异常也释放）。

    这是"自动分配标签"的统一入口——所有用户/模型窗口请求用它包裹，
    自动注册任务（任务存在期间活动层降频），离开作用域自动闭环释放。

    用法：
      with task_scope(source="user", name="think"):
          resp = _execute_think(req)   # 活动层自动降频让资源
      # 退出即释放（含异常路径）
    """
    sched = get_activity_task_scheduler()
    tid = sched.begin_task(source=source, name=name,
                           max_duration_s=max_duration_s)
    try:
        yield tid
    finally:
        if tid:
            sched.end_task(tid)


def install_user_task_scope(app) -> bool:
    """自动分配标签：Flask 全局钩子——所有用户 HTTP 请求自动打标为任务。

    - before_request → begin_task(source="user", name="METHOD /path")
    - teardown_request → end_task（成功/异常均释放）
    安装后该 app 全部路由（含注册的 Blueprint）自动打标，零手工。
    L8：Flask 不可用 / 调度器未启用 → 返回 False 跳过，不阻断服务。
    """
    try:
        sched = get_activity_task_scheduler()
        if not sched.enabled:
            logger.info("用户任务打标中间件跳过（调度器未启用）")
            return False
        holder: Dict[str, str] = {}

        @app.before_request
        def _ats_begin():  # noqa: ANN001 — Flask 钩子签名
            try:
                from flask import request
                holder["tid"] = sched.begin_task(
                    source="user",
                    name=f"{request.method} {request.path}",
                )
            except Exception as e:  # noqa: BLE001 — L8：打标失败不阻断请求
                logger.warning("_ats_begin 执行失败: %s", e)
                holder["tid"] = ""

        @app.teardown_request
        def _ats_end(exc):  # noqa: ANN001 — Flask 钩子签名（exc 忽略）
            tid = holder.pop("tid", "")
            if tid:
                sched.end_task(tid)
            return None

        logger.info("用户任务打标中间件已安装（全部 HTTP 请求自动分配 source=user 标签）")
        return True
    except Exception as e:  # noqa: BLE001 — L8：中间件安装失败不阻断服务
        logger.warning("用户任务打标中间件安装失败: %s", e)
        return False
