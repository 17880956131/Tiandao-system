# -*- coding: utf-8 -*-
"""跨机通信最小闭环接线 Mixin（P751 C 档第一步）

职责（最小闭环：worker 心跳 + 单条任务分发/结果回传）：
  - boot 时按配置把补丁37 TCP 协议层（DistributedComputeOrchestrator）真正接通：
    load_config → boot ping 探活 → daemon 心跳线程（周期 ping_all）
  - 暴露 cross_machine_dispatch / cross_machine_status 入口：
    任务分发与结果回传走编排器既有路径（ping/execute/shutdown 帧协议）

硬约束：
  - enabled=false 默认关：零生效（不加载编排器配置、不启线程、不改原路径行为）
  - 不做（接口预留，仅文档标注）：任务分片路由、权重同步、分布式优化器——
    dispatch 通道即"按任务类型定向消息"的预留抽象，后续在此扩展。
  - P145 合规：不建独立模块/训练器，挂 WholeBrainSystem MRO（P168 扩展模式）。
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger("CrossMachineLinkMixin")


class CrossMachineLinkMixin:
    """WholeBrainSystem 侧跨机接线 Mixin（≤500 行，P168）。"""

    _cross_machine_thread: Optional[threading.Thread] = None
    _cross_machine_stop: Optional[threading.Event] = None

    # ── 配置（P363：走路由，不硬编码路径）──

    def _cross_machine_cfg(self) -> Dict[str, Any]:
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("cross_machine") or {}
            return cfg.get("cross_machine", cfg) or {}
        except Exception:
            return {}

    # ── boot 入口（WholeBrainSystem.__init__ 末尾调用，独立 try 包裹）──

    def _start_cross_machine_link(self) -> bool:
        """启动跨机链路。enabled=false 时直接返回 False（零生效）。"""
        cfg = self._cross_machine_cfg()
        if not cfg.get("enabled", False):
            logger.debug("[跨机] enabled=false，零生效（P751 C档默认关）")
            return False
        try:
            from common.L4_0_engines.infra.distributed.compute.orchestrator import (
                DistributedComputeOrchestrator,
            )
            orch = DistributedComputeOrchestrator.get_instance()
            orch.load_config()
            # [C2] 消费 cross_machine.yaml 两 key，透传覆盖编排器自有配置
            # （C1 偏差①：此前声明未消费；现以 cross_machine 为 operator 单一入口）
            orch._config["timeout"] = float(cfg.get("dispatch_timeout_sec", 30.0))
            orch._config["local_fallback"] = bool(cfg.get("local_fallback", True))
            orch._config["busy_smoothing"] = float(cfg.get("busy_smoothing", 1.0))
            # C2：加权路由+忙判定默认启用（能力匹配×负载感知选优）
            orch._config["weighted_routing"] = True
            self._cross_machine_ttl = float(cfg.get("evict_ttl_sec", 60.0))
            alive = []
            if cfg.get("boot_ping", True):
                alive = orch.ping_all(ttl=0.0)  # boot 立即探活一次
            interval = float(cfg.get("heartbeat_interval_sec", 30.0))
            if interval > 0:
                self._cross_machine_stop = threading.Event()
                self._cross_machine_thread = threading.Thread(
                    target=self._cross_machine_heartbeat_loop,
                    args=(interval,), daemon=True, name="cross_machine_heartbeat")
                self._cross_machine_thread.start()
            logger.info("[跨机] C档链路启动: 已配置 worker=%d, 存活=%d, 心跳间隔=%.1fs",
                        len(orch._workers), len(alive), interval)
            return True
        except Exception as e:
            logger.exception("[跨机] boot 接线失败（显式暴露，不静默吞掉，L6）: %s", e)
            return False

    # ── 心跳 daemon（周期 ping，刷新存活缓存；断连不阻断本地训练，L8）──

    def _cross_machine_heartbeat_loop(self, interval: float) -> None:
        from common.L4_0_engines.infra.distributed.compute.orchestrator import (
            DistributedComputeOrchestrator,
        )
        orch = DistributedComputeOrchestrator.get_instance()
        stop = self._cross_machine_stop
        ttl = float(getattr(self, "_cross_machine_ttl", 60.0))
        while not stop.wait(interval):
            try:
                alive = orch.ping_all(ttl=0.0)
                # [C2] 心跳后扫一次超期剔除（动态 worker 出池；静态配置不剔除）
                evicted = orch.sweep_evictions(ttl)
                logger.debug("[跨机] 心跳: 存活 worker=%d, 超期剔除=%d",
                             len(alive), len(evicted))
            except Exception as e:
                logger.debug("[跨机] 心跳异常(L8不阻断训练): %s", str(e)[:100])

    # ── 任务分发入口（结果回传=编排器返回结构：success/node_id/data/mode）──

    def cross_machine_dispatch(self, task_type, payload: Dict[str, Any],
                               partition_key: Optional[str] = None) -> Dict[str, Any]:
        """单条任务分发/结果回传入口。无存活 worker 时本地兜底（L8）。

        接口预留：后续权重同步/分布式优化器按 task_type 扩展定向消息通道，
        不改本签名（payload 扩展即可）。
        """
        from common.L4_0_engines.infra.distributed.compute.orchestrator import (
            DistributedComputeOrchestrator,
        )
        return DistributedComputeOrchestrator.get_instance().dispatch(
            task_type, payload, partition_key=partition_key)

    def cross_machine_status(self) -> Dict[str, Any]:
        """L13 激活报告入口（与 activation_tracking_mixin 同源）。"""
        from common.L4_0_engines.infra.distributed.compute.orchestrator import (
            DistributedComputeOrchestrator,
        )
        return DistributedComputeOrchestrator.get_instance().get_activation_report()


__all__ = ["CrossMachineLinkMixin"]
