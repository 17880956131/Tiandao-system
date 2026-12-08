# -*- coding: utf-8 -*-
"""统一组件生命周期管理器（生产实现）

负责：组件实例的引用计数、终态策略（destroy/offload）、依赖级联、内存闸门。
编排器角色——不重写实例化/存储/落盘，通过注入的 factory/releaser/offloader 组合现有机制。

注入缝（生产默认）：
  - factory(name) -> instance  : CognitiveComponentRegistry.create_instance
  - releaser(name) -> freed    : registry.unload + 清 RegionActivation.components + 可选 shutdown hook
  - offloader                  : 现有 OffloadScheduler 实例（黑盒注入 swap_out/swap_in/tick）
  - regions_getter() -> dict   : 获取 brain_region -> RegionActivation 映射，用于清 components

配置：config_router.load_yaml_config("lifecycle") → configs/systems/lifecycle.yaml
规则 W：工作集 > 65% 时退避/拒绝，禁止强加载。
规则 V：不删除任何现有类/方法；offloader 方法体不变，仅黑盒注入调用。

作者: AI 代理（Doubao）
日期: 2026-11-17
模型版本: 不可见（不编造）
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import psutil

logger = logging.getLogger(__name__)

_proc = psutil.Process()


def current_rss_mb() -> float:
    """当前进程 RSS（工作集）MB。"""
    return _proc.memory_info().rss / (1024 * 1024)


@dataclass
class _Entry:
    """单个组件的生命周期状态条目。"""
    component_id: str
    state: str = "absent"          # absent / resident / offloaded
    ref_count: int = 0
    instance: Any = None
    instance_id: Optional[int] = None
    bytes_estimate: int = 0
    policy: str = "destroy"        # destroy / offload
    pinned: bool = False
    depends_on: List[str] = field(default_factory=list)
    offload_meta: Dict[str, Any] = field(default_factory=dict)


class UnifiedLifecycleManager:
    """统一组件生命周期管理器。

    用法（生产，由 system_orchestrator 懒构造）：
        mgr = UnifiedLifecycleManager(
            registry=self._brain_registry,
            offloader=self._offload_scheduler,
            regions_getter=lambda: getattr(self._brain_soul.assembler, "_regions", {}),
        )
        inst = mgr.acquire("real_tts")
        mgr.release("real_tts")
    """

    def __init__(
        self,
        registry: Any = None,
        offloader: Any = None,
        regions_getter: Optional[Callable[[], Dict[str, Any]]] = None,
        config: Optional[dict] = None,
    ):
        # ── 配置加载（纯 config_router，生产路径）──
        self._cfg = self._load_config(config)
        self._enabled = bool(self._cfg.get("enabled", True))

        # ── 注入依赖 ──
        self._registry = registry
        self._offloader = offloader  # 黑盒：需有 swap_out/swap_in/tick 方法
        self._regions_getter = regions_getter

        # ── 内存闸门参数（规则 W）──
        gate_cfg = self._cfg.get("memory_gate", {})
        self._gate_threshold = float(gate_cfg.get("threshold_pct", 65.0))
        self._gate_backoff = float(gate_cfg.get("backoff_sec", 0.5))
        self._gate_max_retries = int(gate_cfg.get("max_backoff_retries", 3))

        # ── 组件状态表（从配置读取 lifecycle 元数据；实例化走 registry）──
        self._entries: Dict[str, _Entry] = {}
        comp_cfg = self._cfg.get("components", {}) or {}
        for cid, meta in comp_cfg.items():
            self._entries[cid] = _Entry(
                component_id=cid,
                policy=meta.get("policy", "destroy"),
                pinned=bool(meta.get("pinned", False)),
                depends_on=list(meta.get("depends_on", []) or []),
            )

        self._lock = threading.RLock()
        self._gate_events: List[dict] = []

    # ──────────────────────────────────────────────────────────
    # 配置
    # ──────────────────────────────────────────────────────────
    @staticmethod
    def _load_config(passed: Optional[dict]) -> dict:
        """生产路径：config_router.load_yaml_config("lifecycle")。传入 config 用于测试。"""
        if passed is not None:
            return passed.get("lifecycle", passed)
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("lifecycle")
            if cfg:
                return cfg.get("lifecycle", cfg)
        except Exception as e:
            logger.warning("[lifecycle] config_router 加载失败，降级空配置: %r", e)
        return {}

    # ──────────────────────────────────────────────────────────
    # 内存闸门（规则 W）
    # ──────────────────────────────────────────────────────────
    def _memory_gate(self, component_id: str) -> dict:
        """创建前查系统水位。超阈值退避；可用 < 500MB 拒绝。"""
        pct = psutil.virtual_memory().percent
        avail = psutil.virtual_memory().available / (1024 * 1024)
        if pct <= self._gate_threshold:
            return {"safe": True, "action": "proceed"}

        for attempt in range(self._gate_max_retries):
            self._gate_events.append({
                "component": component_id, "system_pct": pct,
                "avail_mb": avail, "attempt": attempt + 1,
            })
            logger.warning(
                "[lifecycle] 内存闸门: %s used=%.1f%% avail=%.0fMB backoff=%d/%d",
                component_id, pct, avail, attempt + 1, self._gate_max_retries,
            )
            time.sleep(self._gate_backoff)
            pct = psutil.virtual_memory().percent
            avail = psutil.virtual_memory().available / (1024 * 1024)
            if pct <= self._gate_threshold:
                return {"safe": True, "action": "proceed_after_backoff"}

        if avail < 500:
            logger.error("[lifecycle] 内存闸门拒绝: %s avail=%.0fMB < 500MB", component_id, avail)
            return {"safe": False, "action": "refuse", "avail_mb": avail}
        logger.warning(
            "[lifecycle] 内存闸门放行(警告): %s used=%.1f%% avail=%.0fMB > 500MB",
            component_id, pct, avail,
        )
        return {"safe": True, "action": "proceed_warning", "avail_mb": avail}

    # ──────────────────────────────────────────────────────────
    # factory / releaser 生产默认
    # ──────────────────────────────────────────────────────────
    def _default_factory(self, component_id: str) -> Any:
        """走 CognitiveComponentRegistry.create_instance。"""
        if self._registry is None:
            raise RuntimeError("[lifecycle] registry 未注入，无法 factory")
        inst = self._registry.create_instance(component_id)
        if inst is None:
            raise RuntimeError(f"[lifecycle] registry.create_instance('{component_id}') 返回 None")
        return inst

    def _default_releaser(self, entry: _Entry) -> int:
        """destroy 终态：registry.unload + 清 region.components + 可选 hook。

        不修改 OffloadScheduler/ComponentRegistry 的方法体；仅在管理器层面编排调用。
        """
        freed = 0
        # 1) 先保存局部引用（registry.unload 会把 info._instance 置 None）
        inst = entry.instance

        # 2) registry.unload（打回 P594 懒态）
        if self._registry is not None:
            try:
                freed = self._registry.unload(entry.component_id) or 0
            except Exception as e:
                logger.warning("[lifecycle] registry.unload(%s) 失败: %r", entry.component_id, e)

        # 3) 清 RegionActivation.components
        self._drop_from_regions(entry.component_id)

        # 4) 可选 hook：组件自带 shutdown/unload/cleanup/close（探测调用，不强制）
        if inst is not None:
            for hook_name in ("shutdown", "cleanup", "close"):
                fn = getattr(inst, hook_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception as e:
                        logger.debug("[lifecycle] %s.%s() 调用异常(忽略): %r",
                                     entry.component_id, hook_name, e)

        entry.instance = None
        entry.instance_id = None
        entry.bytes_estimate = 0
        return freed

    def _drop_from_regions(self, name: str) -> None:
        """从所有 RegionActivation.components 中删除 name（直接 dict 删除，不依赖外部私有方法）。"""
        if self._regions_getter is None:
            return
        try:
            regions = self._regions_getter() or {}
        except Exception as e:
            logger.warning("_drop_from_regions 执行失败: %s", e)
            return
        for act in regions.values():
            comps = getattr(act, "components", None)
            if comps and name in comps:
                try:
                    del comps[name]
                except Exception as e:
                    logger.warning("_drop_from_regions 执行失败: %s", e)

    @staticmethod
    def _estimate_bytes(inst: Any) -> int:
        try:
            return sum(p.numel() * p.element_size() for p in inst.parameters())
        except (AttributeError, TypeError) as e:
            logger.warning("_estimate_bytes 执行失败: %s", e)
            return 0

    # ──────────────────────────────────────────────────────────
    # acquire / release
    # ──────────────────────────────────────────────────────────
    def acquire(self, component_id: str) -> Any:
        """获取组件实例。同 id 多次 acquire 仅创建一次，ref+1。"""
        if not self._enabled:
            # 关闭时回退：直接走 registry（旧路径）
            if self._registry is not None:
                return self._registry.create_instance(component_id)
            raise RuntimeError("[lifecycle] disabled 且 registry 未注入")

        with self._lock:
            entry = self._entries.get(component_id)
            if entry is None:
                # 未在 lifecycle.yaml 声明的组件：自动创建条目（默认 destroy）
                entry = _Entry(component_id=component_id)
                self._entries[component_id] = entry

            # 已驻留：ref+1
            if entry.state == "resident" and entry.instance is not None:
                entry.ref_count += 1
                return entry.instance

            # offloaded：走 offloader.swap_in
            if entry.state == "offloaded":
                if self._offloader is not None and hasattr(self._offloader, "swap_in"):
                    ok = self._offloader.swap_in(component_id, tick=0)
                    if not ok:
                        logger.warning("[lifecycle] offloader.swap_in(%s) 失败，走 factory 重建",
                                       component_id)
                        entry.state = "absent"
                    else:
                        # swap_in 成功后从 registry 取回实例
                        inst = self._registry.peek_instance(component_id) if self._registry else None
                        entry.instance = inst
                        entry.instance_id = id(inst) if inst else None
                        entry.bytes_estimate = self._estimate_bytes(inst)
                        entry.state = "resident"
                        entry.ref_count = 1
                        for dep in entry.depends_on:
                            self.acquire(dep)
                        return inst
                else:
                    entry.state = "absent"

            # absent：内存闸门 → factory 创建
            gate = self._memory_gate(component_id)
            if not gate["safe"]:
                raise RuntimeError(
                    f"[lifecycle] 内存闸门拒绝 acquire {component_id}: avail={gate.get('avail_mb', 0):.0f}MB"
                )

            inst = self._default_factory(component_id)
            entry.instance = inst
            entry.instance_id = id(inst)
            entry.bytes_estimate = self._estimate_bytes(inst)
            entry.state = "resident"
            entry.ref_count = 1

            # 级联 acquire 依赖
            for dep in entry.depends_on:
                self.acquire(dep)

            return inst

    def release(self, component_id: str) -> None:
        """释放引用。ref−1；归零才执行终态策略。"""
        if not self._enabled:
            return

        with self._lock:
            entry = self._entries.get(component_id)
            if entry is None or entry.state != "resident":
                return

            entry.ref_count -= 1
            if entry.ref_count > 0:
                return

            if entry.pinned:
                logger.debug("[lifecycle] %s pinned at ref=0，保留驻留", component_id)
                return

            # 归零：终态策略
            if entry.policy == "destroy":
                # 先级联 release 子组件
                for dep in entry.depends_on:
                    self.release(dep)
                self._default_releaser(entry)
                entry.state = "absent"
            elif entry.policy == "offload":
                if self._offloader is not None and hasattr(self._offloader, "swap_out"):
                    freed = self._offloader.swap_out(component_id, tick=0, avail_mb=0.0)
                    entry.offload_meta = {"freed": freed}
                    entry.instance = None
                    entry.instance_id = None
                    entry.state = "offloaded"
                else:
                    # offloader 不可用：降级 destroy
                    for dep in entry.depends_on:
                        self.release(dep)
                    self._default_releaser(entry)
                    entry.state = "absent"

    # ──────────────────────────────────────────────────────────
    # tick（水位联动入口，由 system_orchestrator 调用）
    # ──────────────────────────────────────────────────────────
    def tick(self, avail_mb: float, tick: int = 0) -> dict:
        """水位 tick：始终委托 offloader.tick()（即使 lifecycle disabled）。

        管理器是 offloader 的包装层：enabled 只改变 acquire/release 语义，
        不抑制被包装 offloader 自身的周期 tick——禁用回退须等于旧行为，
        否则禁用后 offloader 静默停摆。offloader 不可用时返回空结果（不报错）。
        """
        if self._offloader is None or not hasattr(self._offloader, "tick"):
            return {"ticked": False, "degraded": "no_offloader"}
        try:
            return self._offloader.tick(avail_mb=avail_mb, tick=tick)
        except Exception as e:
            logger.warning("[lifecycle] offloader.tick() 异常: %r", e)
            return {"ticked": False, "error": str(e)}

    # ──────────────────────────────────────────────────────────
    # snapshot
    # ──────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        """返回组件状态快照。"""
        with self._lock:
            components = {}
            total_bytes = 0
            resident = 0
            offloaded = 0
            for cid, e in self._entries.items():
                components[cid] = {
                    "state": e.state,
                    "ref_count": e.ref_count,
                    "instance_id": e.instance_id,
                    "bytes_estimate": e.bytes_estimate,
                    "policy": e.policy,
                    "pinned": e.pinned,
                    "depends_on": list(e.depends_on),
                }
                total_bytes += e.bytes_estimate
                if e.state == "resident":
                    resident += 1
                elif e.state == "offloaded":
                    offloaded += 1
            return {
                "enabled": self._enabled,
                "components": components,
                "aggregate": {
                    "total": len(self._entries),
                    "resident": resident,
                    "offloaded": offloaded,
                    "absent": len(self._entries) - resident - offloaded,
                    "total_mb": round(total_bytes / (1024 * 1024), 2),
                },
                "gate_events": len(self._gate_events),
                "rss_mb": round(current_rss_mb(), 2),
            }

    # ──────────────────────────────────────────────────────────
    # 只读访问
    # ──────────────────────────────────────────────────────────
    def is_enabled(self) -> bool:
        return self._enabled

    def get_offloader(self) -> Any:
        return self._offloader
