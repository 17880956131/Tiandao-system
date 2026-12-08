# -*- coding: utf-8 -*-
"""
记忆联通协调器（引擎层，P500）— 跨进程记忆状态同步

解决"多个进程的信息共享和记忆联通"：记忆内容（权重/世代/意识状态）属模型层（已有
CognitiveWeightStack 世代/checkpoint 文件级持久化），本协调器是引擎层行为——跨进程
同步记忆**状态**：谁持最新版本、何时同步、冲突如何裁决；跨进程通信承载复用系统层
AgentCommunicationAdapter（UDP/消息队列，L8 降级内存内模式）。

三层归属（P500）：
  机制主体 = 引擎（本类，状态协调）——引擎分离时应随引擎搬出
  操作对象 = 模型（记忆内容，CognitiveWeightStack/checkpoint，版本化 gen/ts）
  通信承载 = 系统（AgentCommunicationAdapter）

用法（配置驱动，装配 _run_post_init 启动，默认 enabled:false 防跨进程副作用）：
    from common.L4_0_engines.infra.memory_link.memory_link_coordinator import (
        MemoryLinkCoordinator)
    ml = MemoryLinkCoordinator.get_instance()
    ml.register_memory_source("cognitive_stack", lambda: core.get_current_generation())
    ml.start()
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L4_0_engines.infra.memory_link.data_recovery_chain import (
    DataRecoveryChain,
)

logger = logging.getLogger("MemoryLinkCoordinator")

# P327: 优先走配置路由；路由返回绝对路径，不存在时降级为旧相对路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
except Exception as e:  # pragma: no cover
    logger.warning("memory_link_coordinator 执行失败: %s", e)
    _get_cfg = None

_DEFAULT_CONFIG = os.path.join(
    "configs", "common", "infra", "memory_link.yaml",
)


class MemoryLinkCoordinator(BaseSingleton):
    """记忆联通协调器（引擎层单例）— 跨进程记忆状态同步 / 版本协商 / 冲突裁决

    - 版本化：各记忆源按 version_fields（generation/checkpoint_ts/timestamp）取版本，
      跨进程比对"谁持最新记忆"
    - 协商：广播本地版本（INFO_SHARE），收集对端版本，比对落后
    - 同步：增量/全量同步记忆状态（跨进程真实同步需对端提供状态源）
    - 裁决：master_slave=权威方裁决；pubsub=最新版本胜
    - 承载：复用 AgentCommunicationAdapter（UDP/队列，L8 降级内存内）
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else self._load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))
        self.agent_id = str(cfg.get("agent_id", "tiandao_core"))
        self.strategy = str(cfg.get("strategy", "master_slave"))
        self.authoritative = bool(cfg.get("authoritative", True))
        self.sync_interval_s = float(cfg.get("sync_interval_s", 5))

        # 运行态
        self._memory_sources: Dict[str, Dict[str, Any]] = {}
        self._local_version: Dict[str, Any] = dict(cfg.get("version_fields", {}) or {})
        self._peer_versions: Dict[str, Dict[str, Any]] = {}
        self._comm: Any = None
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._call_stats: Dict[str, int] = {
            "negotiate": 0, "sync": 0, "resolve": 0, "broadcast": 0,
        }

        # 数据回收链（P500 扩展，配置驱动默认关；协调器持有，四机制回收-清洗-沉淀）
        # 与记忆联通"聚合骨架"互补：记忆联通跨进程聚合版本/状态，数据回收链统一回收
        # 分散推理痕迹 → 去噪去重 → 字段压缩 → 沉淀为可回流训练语料源。
        try:
            self._recovery = DataRecoveryChain(cfg.get("data_recovery_chain", {}) or {})
            if self._recovery.enabled:
                logger.info("[数据回收链] 已装配: classes=%s history_max=%s",
                            len(self._recovery.ledger_classes), self._recovery.history_max)
        except Exception as e:
            self._recovery = None
            logger.debug("[数据回收链] 装配降级: %s", e)

        if not self.enabled:
            self.failed_reason = "memory_link.enabled=false（默认关闭，安全）"
            logger.warning("记忆联通协调器未启用（默认关闭）")
            return

        # 通讯承载（系统层复用，L8 降级不崩）
        self._init_comm(cfg.get("comm", {}) or {})
        self.ok = True
        logger.info("记忆联通协调器激活（引擎层）: strategy=%s 权威=%s interval=%.0fs",
                    self.strategy, self.authoritative, self.sync_interval_s)

    # ── 配置 ──────────────────────────────────────────
    def _load_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        try:
            p = None
            if _get_cfg is not None:
                p = _get_cfg("memory_link", required=False)
            if not p:
                p = _DEFAULT_CONFIG
            if p and os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    cfg = (yaml.safe_load(f) or {}).get("memory_link", {}) or {}
        except Exception as e:
            logger.warning("记忆联通配置加载失败（用缺省）: %s", e)
        return cfg or {}

    # ── 通讯承载（系统层） ─────────────────────────────
    def _init_comm(self, comm_cfg: Dict[str, Any]) -> None:
        try:
            from common.L3_0_base.inter_system_communication.agent_communication import (
                AgentCommunicationAdapter,
            )
            self._comm = AgentCommunicationAdapter(
                agent_id=self.agent_id,
                agent_name=self.agent_id,
                capabilities={"memory_link": True},
                enable_udp=bool(comm_cfg.get("enable_udp", False)),
                udp_port=int(comm_cfg.get("udp_port", 8765)),
                message_callback=self._on_message,
            )
            self._comm.connect()
            logger.info("[记忆联通] 通讯承载已连接 (agent_id=%s, udp=%s)",
                        self.agent_id, bool(comm_cfg.get("enable_udp", False)))
        except Exception as e:
            logger.warning("[记忆联通] 通讯承载启动失败（降级内存内模式）: %s", e)
            self._comm = None

    # ── 记忆源注册（引擎层） ───────────────────────────
    def register_memory_source(
        self,
        source_id: str,
        get_version: Optional[Callable[[], Any]] = None,
        get_state: Optional[Callable[[], Any]] = None,
    ) -> None:
        """登记引擎层记忆源（版本读取 + 可选状态读取）

        Args:
            source_id: 记忆源标识（如 cognitive_stack / checkpoint）
            get_version: 返回该记忆源版本号的可调用（无返回 None）
            get_state: 返回该记忆源状态的可调用（同步内容，可选）
        """
        self._memory_sources[source_id] = {
            "get_version": get_version, "get_state": get_state,
        }
        try:
            if get_version is not None:
                self._local_version[source_id] = get_version()
        except Exception as e:
            logger.debug("[记忆联通] 记忆源 %s 版本读取失败: %s", source_id, e)
        logger.info("[记忆联通] 登记记忆源: %s（本地版本 %s）",
                    source_id, self._local_version.get(source_id))

    def refresh_local_version(self) -> None:
        """刷新本地各记忆源版本（引擎在记忆变更后调用）"""
        for sid, src in self._memory_sources.items():
            try:
                if src["get_version"] is not None:
                    self._local_version[sid] = src["get_version"]()
            except Exception as e:
                logger.debug("refresh_local_version 执行失败: %s", e)
        self._local_version["timestamp"] = time.time()

    # ── 版本协商 ──────────────────────────────────────
    def version_negotiate(self) -> Dict[str, Any]:
        """版本协商——刷新本地版本 + 广播（INFO_SHARE），比对对端版本"""
        self.refresh_local_version()
        if self._comm is not None:
            self._broadcast("version_broadcast", self._local_version)
        self._call_stats["negotiate"] += 1
        return dict(self._local_version)

    def _broadcast(self, msg_type: str, payload: Any) -> None:
        """构造 AgentMessage（INFO_SHARE 承载记忆消息）并经通讯承载广播"""
        try:
            from common.L1_0_definitions.types.agent.communication import (
                AgentMessage, AgentMessageType,
            )
            msg = AgentMessage(
                from_agent=self.agent_id,
                to_agent="*",  # 广播给所有监听者
                msg_type=AgentMessageType.INFO_SHARE,
                content={"memory_link_type": msg_type, "payload": payload},
            )
            self._comm.send_message(msg)
            self._call_stats["broadcast"] += 1
        except Exception as e:
            logger.debug("[记忆联通] 广播失败（内存内继续）: %s", e)

    # ── 同步与裁决 ────────────────────────────────────
    def sync(self) -> Dict[str, Any]:
        """记忆同步——比对对端版本，落后则登记同步意图

        跨进程真实同步需对端提供记忆状态源（get_state）；本协调器记录同步意图 +
        版本比对结果，供引擎按需拉取（增量/全量）。
        """
        behind: Dict[str, Any] = {}
        for peer, pv in self._peer_versions.items():
            # 简单比对：本进程版本号 < 对端 → 落后（需同步）
            if self._is_behind(pv):
                behind[peer] = pv
        self._call_stats["sync"] += 1
        if behind:
            logger.info("[记忆联通] 落后对端 %s 个（待同步）: %s",
                        len(behind), list(behind.keys()))
        return behind

    def _is_behind(self, peer_version: Dict[str, Any]) -> bool:
        """版本落后判定（master_slave 权威方不落后；否则按 generation/ts 比较）"""
        if self.strategy == "master_slave" and self.authoritative:
            return False
        for key in ("generation", "checkpoint_ts", "timestamp"):
            mine = self._local_version.get(key, 0)
            theirs = peer_version.get(key, 0)
            try:
                if float(theirs) > float(mine):
                    return True
            except Exception as e:
                logger.warning("_is_behind 执行失败: %s", e)
        return False

    def conflict_resolve(self) -> Dict[str, Any]:
        """冲突裁决——master_slave：权威方版本为准；pubsub：最新版本胜"""
        resolved: Dict[str, Any] = {}
        if self.strategy == "master_slave":
            # 权威方（authoritative）版本为全局准绳，非权威方记录需对齐
            if not self.authoritative:
                resolved["align_to"] = "authoritative"
        else:
            resolved["rule"] = "latest_wins"
        self._call_stats["resolve"] += 1
        return resolved

    # ── 消息接收 ──────────────────────────────────────
    def _on_message(self, msg: Any) -> None:
        """收到记忆消息（AgentCommunication message_callback）"""
        try:
            content = getattr(msg, "content", None) or {}
            if not isinstance(content, dict):
                return
            mtype = content.get("memory_link_type", "")
            payload = content.get("payload", {}) or {}
            from_agent = getattr(msg, "from_agent", "?")
            if mtype == "version_broadcast":
                self._peer_versions[from_agent] = payload
                logger.debug("[记忆联通] 收到 %s 版本广播: %s", from_agent, payload)
        except Exception as e:
            logger.debug("[记忆联通] 消息处理异常: %s", e)

    # ── 生命周期 ──────────────────────────────────────
    def start(self) -> Dict[str, Any]:
        """启动记忆同步循环（后台线程）"""
        if not self.ok:
            return {"ok": False, "reason": self.failed_reason}
        if self._thread and self._thread.is_alive():
            return {"ok": True, "already_running": True}
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="memory-link-sync",
        )
        self._thread.start()
        logger.info("[记忆联通] 同步循环已启动 (interval=%.0fs)", self.sync_interval_s)
        return {"ok": True, "thread": self._thread.name}

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.version_negotiate()
                self.sync()
                self.conflict_resolve()
            except Exception as e:
                logger.debug("[记忆联通] 同步循环异常（不中断）: %s", e)
            self._stop_evt.wait(self.sync_interval_s)

    def stop(self) -> None:
        """停止同步循环并断开通讯承载"""
        self._stop_evt.set()
        if self._comm is not None:
            try:
                self._comm.disconnect()
            except Exception as e:
                logger.warning("stop 执行失败: %s", e)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

    # ── 报告 ──────────────────────────────────────────
    def get_activation_report(self) -> Dict[str, Any]:
        """激活报告（L13）"""
        return {
            "ok": self.ok,
            "enabled": self.enabled,
            "strategy": self.strategy,
            "authoritative": self.authoritative,
            "sources": list(self._memory_sources.keys()),
            "local_version": dict(self._local_version),
            "peers": dict(self._peer_versions),
            "stats": dict(self._call_stats),
            "recovery": self.get_recovery_report(),
            "failed_reason": self.failed_reason,
        }

    # ── 数据回收链（P500 扩展，代理给 DataRecoveryChain）──────────
    # 记忆联通（聚合骨架）＋数据回收链（回收-清洗-沉淀）= 分散推理数据真实闭环
    def ledger_record(self, event_class: str, payload: Optional[Dict[str, Any]] = None) -> bool:
        """事件分类记账（accounting/decision/evidence/state/work，24h/7d 计数）"""
        return self._recovery.ledger_record(event_class, payload) if self._recovery else False

    def history_append(self, run_trace: Dict[str, Any]) -> bool:
        """运行痕迹沉淀（append-only，去重）"""
        return self._recovery.history_append(run_trace) if self._recovery else False

    def hygiene(self, traces: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """轨迹去噪/去重/清洗"""
        return self._recovery.hygiene(traces) if self._recovery else []

    def run_compact(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """运行记录字段级压缩"""
        return self._recovery.run_compact(record) if self._recovery else dict(record or {})

    def get_recovery_report(self) -> Dict[str, Any]:
        """数据回收链激活报告（ledger/history/hygiene/compact 统计）"""
        return self._recovery.get_recovery_report() if self._recovery else {
            "enabled": False, "ok": False, "failed_reason": "data_recovery_chain 未装配",
        }
