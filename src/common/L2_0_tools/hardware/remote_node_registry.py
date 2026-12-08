# -*- coding: utf-8 -*-
"""
远端节点注册表（RemoteNodeRegistry）— 跨设备算力池 V2 · L2 设备管理

用户关切（设计 §2.2/L2）："移动端的设备（手机）、其他联网的电脑、网线连接的
其他设备，同样可以进行算力调用"——远端仅作算力核心，控制核心恒本机 CPU。

复用不重造：
  - GossipPeerDiscovery（PING/GOSSIP 动态发现、心跳超时移除）——委托复用
  - ProofOfContribution（reputation/effective_capacity 天然"能者上"）——读其字段

本层职责（配置驱动 device_manager.yaml `remote:` 段）：
  - enabled=false 默认关（防裸奔零回归）；开启才接入 Gossip 发现
  - 节点注册/心跳/离线检查 → 委托 GossipPeerDiscovery
  - get_best_peers(op, top_n)：按 allowed_ops 匹配 + 手机门槛筛选
    （battery < min_battery_pct 或 ram 占用 > max_ram_pct 剔除）+ 加权排序
    （effective_capacity × device_type 权重 × reputation）
  - 训练主图永不指向 remote（数据不出机）；只卸载轻算子（sense/search/matmul_small）

L8：配置缺失/异常 → disabled；Gossip 不可用 → 空池（零回归不 crash）。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("RemoteNodeRegistry")


class RemoteNodeRegistry:
    """远端节点注册表（单例，配置驱动，默认关）"""

    _instance: Optional["RemoteNodeRegistry"] = None

    @classmethod
    def get_instance(cls, config_path: Optional[str] = None) -> "RemoteNodeRegistry":
        if cls._instance is None:
            cls._instance = cls(config_path=config_path)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = self._default_path()
        self._config_path = config_path
        self._enabled = False
        self._auth_token = ""
        self._gossip_cfg: Dict[str, Any] = {}
        self._phone: Dict[str, Any] = {}
        self._desktop_weight = 1.0
        self._allowed_ops: List[str] = []
        self._discovery: Any = None
        self._poc: Any = None  # ProofOfContribution（信誉/积分经济层，懒加载）
        self._activation = {"ok": False, "loaded": False, "enabled": False,
                            "path": config_path, "error": None, "peers": 0}
        self.load()

    @staticmethod
    def _default_path() -> str:
        try:
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            return str(PROJECT_ROOT / "configs" / "device_manager.yaml")
        except Exception:  # noqa: BLE001 — L8
            _base = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            return os.path.join(_base, "configs", "device_manager.yaml")

    def load(self) -> bool:
        """加载 remote 段配置。L8：失败 → disabled（不 crash）。"""
        try:
            import yaml
            with open(self._config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            remote = data.get("remote") or {}
            self._enabled = bool(remote.get("enabled", False))
            self._auth_token = str(remote.get("auth_token", "") or "")
            self._gossip_cfg = remote.get("gossip") or {}
            self._phone = remote.get("phone") or {}
            self._desktop_weight = float(remote.get("desktop", {}).get("weight", 1.0) or 1.0)
            self._allowed_ops = [str(x) for x in (remote.get("allowed_ops") or [])]
            self._activation.update({
                "ok": True, "loaded": True, "enabled": self._enabled,
                "auth_token_set": bool(self._auth_token),
                "allowed_ops": self._allowed_ops,
            })
            if not self._enabled:
                logger.info("远端算力池 disabled（默认关，防裸奔零回归）")
            return True
        except Exception as e:  # noqa: BLE001 — L8
            self._enabled = False
            self._activation.update({"ok": False, "loaded": False,
                                     "error": f"{type(e).__name__}: {e}"})
            logger.warning("远端节点注册表配置加载失败(%s)，保持 disabled", e)
            return False

    # ── 状态 ──

    def is_enabled(self) -> bool:
        return self._enabled

    def _ensure_discovery(self) -> Any:
        """懒加载 GossipPeerDiscovery（复用不重造；L8：不可用 → None → 空池）。"""
        if self._discovery is not None:
            return self._discovery
        try:
            from common.L4_0_engines.infra.distributed.global_compute import (
                GossipPeerDiscovery)
            self._discovery = GossipPeerDiscovery(
                heartbeat_interval=float(self._gossip_cfg.get("heartbeat_interval", 5.0)),
                gossip_interval=float(self._gossip_cfg.get("gossip_interval", 10.0)),
                offline_timeout=float(self._gossip_cfg.get("offline_timeout", 15.0)),
                remove_timeout=float(self._gossip_cfg.get("remove_timeout", 300.0)),
                max_neighbors=int(self._gossip_cfg.get("max_neighbors", 20)),
            )
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("Gossip 发现层不可用(空池): %s", str(e)[:100])
            self._discovery = None
        return self._discovery

    # ── 节点管理（委托 Gossip） ──

    def register(self, peer_id: str, capabilities: Optional[Dict[str, Any]] = None) -> bool:
        if not self._enabled:
            return False
        disc = self._ensure_discovery()
        if disc is None:
            return False
        try:
            disc.register_peer(peer_id, capabilities or {})
            self._activation["peers"] = len(self.get_peer_ids())
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("远端节点注册失败(%s): %s", peer_id, str(e)[:100])
            return False

    def heartbeat(self, peer_id: str, status: str = "online",
                  metrics: Optional[Dict[str, Any]] = None) -> bool:
        if not self._enabled:
            return False
        disc = self._ensure_discovery()
        if disc is None:
            return False
        try:
            from common.L4_0_engines.infra.distributed._types import PeerStatus
            st = {"online": PeerStatus.ONLINE, "idle": PeerStatus.IDLE,
                  "busy": PeerStatus.BUSY, "offline": PeerStatus.OFFLINE}.get(
                      str(status).lower(), PeerStatus.ONLINE)
            return bool(disc.heartbeat(peer_id, status=st, metrics=metrics))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("远端节点心跳失败(%s): %s", peer_id, str(e)[:100])
            return False

    def check_offline(self) -> List[str]:
        disc = self._ensure_discovery()
        if disc is None:
            return []
        try:
            return list(disc.check_offline())
        except Exception:  # noqa: BLE001 — L8
            return []

    def get_peer_ids(self) -> List[str]:
        disc = self._ensure_discovery()
        if disc is None:
            return []
        try:
            return list(disc.get_peer_ids())
        except Exception:  # noqa: BLE001 — L8
            return []

    # ── 筛选与排序 ──

    def _passes_gate(self, peer: Any) -> bool:
        """手机门槛：battery 低于 min / ram 占用高于 max → 剔除。"""
        caps = getattr(peer, "capabilities", {}) or {}
        if caps.get("device_type") == "phone":
            min_bat = float(self._phone.get("min_battery_pct", 0) or 0)
            max_ram = float(self._phone.get("max_ram_pct", 100) or 100)
            bat = caps.get("battery_pct")
            if bat is not None and float(bat) < min_bat:
                return False
            ram = caps.get("ram_pct")
            if ram is not None and float(ram) > max_ram:
                return False
        return True

    def _op_allowed(self, peer: Any, op: Optional[str]) -> bool:
        caps = getattr(peer, "capabilities", {}) or {}
        if op and op not in self._allowed_ops:
            return False
        node_ops = caps.get("allowed_ops") or []
        if node_ops and op and op not in node_ops:
            return False
        return True

    def _ensure_poc(self) -> Any:
        """懒加载 ProofOfContribution（复用不重造；L8：不可用 → None）。"""
        if self._poc is not None:
            return self._poc
        try:
            from common.L4_0_engines.infra.distributed.global_compute import (
                ProofOfContribution)
            self._poc = ProofOfContribution()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("ProofOfContribution 不可用: %s", str(e)[:100])
            self._poc = None
        return self._poc

    def _score(self, peer: Any) -> float:
        caps = getattr(peer, "capabilities", {}) or {}
        weight = (float(self._phone.get("weight", 0.3) or 0.3)
                  if caps.get("device_type") == "phone" else self._desktop_weight)
        try:
            # V2 §3.5：effective_capacity × 信誉(PoC) × 权重（能者上庸者下）
            # PoC 信誉默认 1.0 → 未注册/不可用不影响原排序（零回归）
            poc_rep = 1.0
            poc = self._ensure_poc()
            if poc is not None:
                poc_rep = float(
                    poc.get_peer_stats(peer.peer_id).get("reputation", 1.0))
            return float(peer.effective_capacity) * poc_rep * weight
        except Exception:  # noqa: BLE001 — L8
            return 0.0

    # ── 激励委托（ProofOfContribution 经济层） ──

    def reward_success(self, peer_id: str, compute_s: float,
                       ram_gb: float, verified: bool = False) -> float:
        poc = self._ensure_poc()
        if poc is None:
            return 0.0
        return float(poc.reward_success(peer_id, compute_s, ram_gb, verified))

    def apply_penalty(self, peer_id: str, reason: str, severity: float = 0.1):
        poc = self._ensure_poc()
        if poc is not None:
            poc.apply_penalty(peer_id, reason, severity)

    def get_leaderboard(self, top_n: int = 5) -> List[Dict[str, Any]]:
        poc = self._ensure_poc()
        if poc is None:
            return []
        return list(poc.get_leaderboard(top_n))

    def get_peer_stats(self, peer_id: str) -> Dict[str, Any]:
        poc = self._ensure_poc()
        if poc is None:
            return {}
        return dict(poc.get_peer_stats(peer_id))

    def get_best_peers(self, op: Optional[str] = None, top_n: int = 5) -> List[str]:
        """按 op 匹配 + 手机门槛 + 加权（capacity×weight×reputation）排序的节点 id 列表。"""
        if not self._enabled:
            return []
        disc = self._ensure_discovery()
        if disc is None:
            return []
        try:
            online = disc.get_best_peers(top_n=10 ** 6, min_reputation=0.0)
        except Exception:  # noqa: BLE001 — L8
            return []
        cands = [p for p in online if self._passes_gate(p) and self._op_allowed(p, op)]
        cands.sort(key=self._score, reverse=True)
        return [p.peer_id for p in cands[:max(1, int(top_n))]]

    def get_network_view(self) -> Dict[str, Any]:
        disc = self._ensure_discovery()
        if disc is None:
            return {"enabled": self._enabled, "peers": 0, "online": 0, "offline": 0}
        try:
            view = disc.get_network_view()
        except Exception:  # noqa: BLE001 — L8
            view = {}
        return {"enabled": self._enabled, **(view or {})}

    def get_activation_report(self) -> Dict[str, Any]:
        rep = dict(self._activation)
        rep["peers"] = len(self.get_peer_ids())
        return rep


__all__ = ["RemoteNodeRegistry"]
