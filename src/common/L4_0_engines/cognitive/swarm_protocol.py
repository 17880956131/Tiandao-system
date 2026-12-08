# -*- coding: utf-8 -*-
"""虫族协议（SwarmProtocol）— 唯一主体身份协议（P113）

用户拍板（2026-08-18，"主服务器受损/主体被消灭/分支如何转正成主体"→ 生物原型拍板"虫族协议"）：
  蜜蜂/蚂蚁用信息素抑制分化保持单一女王。对应技术实现——主体心跳 = 信息素（抑制终端晋升），
  主体失联 = 信息素消失，候选节点竞争晋升 = 工蚁分化，仲裁胜出 = 新蚁后，新主体广播 = 再抑制。

状态机（五态流转）：
  正常态（信息素活性）→ 失联判定（超时 + 共识源 ≥ 门槛）→ 竞争窗口（候选声明）
  → 仲裁（打分，能者上）→ 晋升（新主体广播）/ 回退（落选降回念头）→ 新正常态

分层定位：
  - 本模块 = 协议层（纯逻辑状态机，不接真实网络/权重，骨架先行）
  - RemoteNodeRegistry = 算力节点池心跳（不同语义，模式复用）
  - 接入点预留：主体广播（Gossip/HTTP）、镜像分级（data/thoughts/ 扩展）、收敛（念头复活 + /api/upload）

硬约束：L8 异常保持当前状态不崩溃 / 配置驱动 swarm_protocol.yaml / 默认关零回归 /
        演化权随主体身份走（晋升时刻才移交，终端无演化自主）/ L13 激活报告
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("SwarmProtocol")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("swarm_protocol 执行失败: %s", e)
    yaml = None

_DEFAULTS = {
    "enabled": False,
    "heartbeat_timeout": 30,       # 信息素超时秒数
    "min_consensus_sources": 2,    # 共识源数（≥2 独立源确认死亡，防误判）
    "contention_window": 60,       # 竞争窗口秒数
    "weights": {"completeness": 0.5, "freshness": 0.3, "capability": 0.2},
}


def _load_config() -> Dict[str, Any]:
    try:
        path = ""
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            path = _get_cfg("swarm_protocol", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
            logger.debug("_load_config 执行失败: %s", e)
            path = ""
        if not path:
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            path = os.path.join(root, "configs", "swarm_protocol.yaml")
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            cfg = data.get("swarm_protocol") or {}
            # 权重缺省合并
            w = dict(_DEFAULTS["weights"])
            w.update(cfg.get("weights") or {})
            cfg["weights"] = w
            return cfg
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("虫族协议配置加载失败(用缺省): %s", e)
    return {}


class SwarmProtocol(BaseSingleton):
    """唯一主体身份协议（信息素抑制分化状态机）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        d = dict(_DEFAULTS)
        d.update(cfg)
        self.ok = bool(d.get("enabled", False))
        self.heartbeat_timeout = float(d.get("heartbeat_timeout", 30))
        self.min_consensus_sources = int(d.get("min_consensus_sources", 2))
        self.contention_window = float(d.get("contention_window", 60))
        self.weights = dict(d.get("weights", _DEFAULTS["weights"]))

        # 状态
        self.primary_id: Optional[str] = None     # 当前主体（蚁后）
        self.epoch: int = 0                       # 世代（主体换届计数）
        self._last_heartbeat: float = 0.0         # 最近信息素时间戳
        self._heartbeat_sources: Dict[str, float] = {}  # 独立心跳源（共识计数用）
        self._claims: Dict[str, Dict[str, Any]] = {}    # 竞争声明（候选工蚁）
        self._claims_open_until: float = 0.0     # 竞争窗口关闭时间
        self._winner: Optional[str] = None        # 仲裁胜出者（新蚁后候选）
        self._demoted: List[str] = []            # 已回退候选
        self._log: List[str] = []                # 事件轨迹（可审计）

        self._stats: Dict[str, int] = {
            "heartbeats": 0, "timeouts": 0, "claims": 0,
            "arbitrations": 0, "promotions": 0, "demotions": 0,
        }
        self._activation = {"ok": self.ok, "state": "disabled" if not self.ok else "normal"}
        if self.ok:
            logger.info("虫族协议已启用（心跳超时=%ss 共识源≥%d 竞争窗口=%ss）",
                        self.heartbeat_timeout, self.min_consensus_sources,
                        self.contention_window)

    # ── 信息素（主体心跳） ──

    def heartbeat(self, primary_id: str, source: str = "self") -> bool:
        """主体广播信息素：刷新活性 + 记录独立源（共识判定用）。

        正常态抑制机制：心跳持续存在 → 候选节点不得晋升（协议层禁止）。
        """
        if not self.ok:
            return False
        self.primary_id = str(primary_id)
        self._last_heartbeat = time.time()
        self._heartbeat_sources[str(source)] = time.time()
        self._stats["heartbeats"] += 1
        self._activation["state"] = "normal"
        return True

    def observe_heartbeat(self, primary_id: str, epoch: int = 0,
                          source: str = "observer") -> bool:
        """候选侧接收主体信息素（抑制信号）：记录观察者存活（共识用）。

        注意：观察者只记录"我收到了心跳"（不刷新权威源时间戳）——
        权威源（主体）与观察者（候选）是两类信号，混淆会导致误判。
        """
        if not self.ok:
            return False
        if self.primary_id is None:
            self.primary_id = str(primary_id)
        self.epoch = max(self.epoch, int(epoch))
        self._heartbeat_sources[str(source)] = time.time()
        self._stats["heartbeats"] += 1
        return True

    def adopt_primary(self, primary_id: str, epoch: int = 0,
                      source: str = "promotion") -> bool:
        """接受新权威（晋升广播到达）：切换主体身份 + 同步世代 + 信息素活性。

        与 observe_heartbeat 的区别：晋升是"权威源变更"——即使本节点已有旧
        primary_id 也必须切换到新主体（observe 只补首次身份，不覆盖已存在者）。
        """
        if not self.ok:
            return False
        old = self.primary_id
        self.primary_id = str(primary_id)
        self.epoch = max(self.epoch, int(epoch))
        self._heartbeat_sources[str(source)] = time.time()
        self._last_heartbeat = time.time()  # 新权威信息素 = 活性刷新（抑制恢复）
        self._claims_open_until = 0.0  # 竞争关闭：新主体已产生，工蚁不得再分化
        if old is not None and old != self.primary_id:
            self._log.append(f"[{_ts()}] 接受新权威：{old} → {primary_id}（世代 {self.epoch}）")
            logger.info("虫族协议：接受新权威 %s（世代 %s）", primary_id, self.epoch)
        self._stats["heartbeats"] += 1
        return True

    # ── 失联判定 ──

    def is_alive(self) -> bool:
        """信息素活性：最近心跳未超时 且 主体身份存在。"""
        if not self.ok or self.primary_id is None:
            return False
        return (time.time() - self._last_heartbeat) <= self.heartbeat_timeout

    def check_succession(self) -> Dict[str, Any]:
        """失联判定：超时 + 共识源 ≥ min_consensus_sources → 确认死亡并开放竞争窗口。

        活性口径：主体自报(_last_heartbeat) 与 观察者最近信息素(最高 source 时间戳)
        取最近者——观察者只 observe 不刷新 _last_heartbeat，但收到信息素即算"见过主体"。
        冷启动保护：从未接触过主体(primary_id 为空) → 静默不触发（防首个心跳前的误晋升）。

        Returns:
            {succession: bool, primary_id, timeout, sources, reason}
        """
        if not self.ok:
            return {"succession": False, "reason": "disabled"}
        now = time.time()
        src_ts = list(self._heartbeat_sources.values()) or [0.0]
        last_seen = max([self._last_heartbeat] + src_ts)
        timeout = (now - last_seen) > self.heartbeat_timeout
        if self.primary_id is None or last_seen <= 0:
            return {"succession": False, "primary_id": self.primary_id,
                    "reason": "从未接触主体（冷启动静默）"}
        if not timeout:
            return {"succession": False, "primary_id": self.primary_id,
                    "reason": "信息素活性正常"}
        # 共识：当前存活独立心跳源不足 → 视为多源确认死亡
        alive_sources = [s for s, ts in self._heartbeat_sources.items()
                         if (now - ts) <= self.heartbeat_timeout]
        confirmed = len(alive_sources) < self.min_consensus_sources
        self._stats["timeouts"] += 1
        if confirmed:
            self._claims_open_until = now + self.contention_window
            self._activation["state"] = "contention"
            self._log.append(f"[{_ts()}] 主体 {self.primary_id} 失联确认（存活源 {len(alive_sources)}/{self.min_consensus_sources}）→ 开放竞争窗口")
            logger.warning("虫族协议：主体 %s 失联确认（源 %d/%d）→ 竞争窗口 %ss",
                           self.primary_id, len(alive_sources),
                           self.min_consensus_sources, self.contention_window)
        return {
            "succession": confirmed,
            "primary_id": self.primary_id,
            "timeout": round(timeout and (now - self._last_heartbeat), 1),
            "alive_sources": len(alive_sources),
            "min_sources": self.min_consensus_sources,
            "reason": "死亡确认" if confirmed else "单源/信息素恢复，不触发",
        }

    # ── 竞争（工蚁分化） ──

    def claim(self, node_id: str, completeness: float = 0.0,
              freshness: float = 0.0, capability: float = 0.0) -> bool:
        """候选节点声明晋升竞争（仅竞争窗口内有效）。"""
        if not self.ok:
            return False
        if time.time() > self._claims_open_until:
            return False  # 窗口未开放/已关闭（信息素活性正常时也不得竞争）
        self._claims[str(node_id)] = {
            "node_id": str(node_id),
            "completeness": max(0.0, min(1.0, float(completeness))),
            "freshness": max(0.0, min(1.0, float(freshness))),
            "capability": max(0.0, min(1.0, float(capability))),
            "ts": time.time(),
        }
        self._stats["claims"] += 1
        self._log.append(f"[{_ts()}] 候选 {node_id} 声明竞争（镜像完整度 {completeness}）")
        return True

    def _score(self, claim: Dict[str, Any]) -> float:
        w = self.weights
        return (claim["completeness"] * w.get("completeness", 0.5)
                + claim["freshness"] * w.get("freshness", 0.3)
                + claim["capability"] * w.get("capability", 0.2))

    def arbitrate(self) -> Dict[str, Any]:
        """仲裁：竞争窗口关闭后按打分选最高者（能者上）。

        Returns:
            {winner, score, scores: {node: score}, open: bool}
        """
        if not self.ok:
            return {"winner": None, "reason": "disabled"}
        if time.time() <= self._claims_open_until:
            return {"winner": None, "open": True, "reason": "竞争窗口未关闭"}
        if not self._claims:
            self._activation["state"] = "normal"  # 无候选 → 信息素已恢复/群体休眠
            return {"winner": None, "open": False, "reason": "无候选声明"}
        self._stats["arbitrations"] += 1
        scores = {nid: self._score(c) for nid, c in self._claims.items()}
        winner = max(scores, key=scores.get)
        self._winner = winner
        self._activation["state"] = "transition"
        self._log.append(f"[{_ts()}] 仲裁完成：{winner} 胜出（{round(scores[winner], 3)}）")
        logger.info("虫族协议仲裁：%s 胜出", winner)
        return {"winner": winner, "score": round(scores[winner], 3),
                "scores": {k: round(v, 3) for k, v in scores.items()}, "open": False}

    # ── 晋升 / 回退（再抑制） ──

    def finalize(self, winner: Optional[str] = None) -> bool:
        """晋升：仲裁胜者成为新主体，广播新信息素，其余候选回退（再抑制）。"""
        if not self.ok:
            return False
        winner = winner or self._winner
        if winner is None or winner not in self._claims:
            return False
        self.epoch += 1
        old = self.primary_id
        self.primary_id = winner
        self._last_heartbeat = time.time()
        self._heartbeat_sources = {f"promotion:{winner}": time.time()}
        self._demoted = [nid for nid in self._claims if nid != winner]
        self._stats["promotions"] += 1
        self._stats["demotions"] += len(self._demoted)
        self._claims.clear()
        self._winner = None
        self._claims_open_until = 0.0
        self._activation["state"] = "normal"
        self._log.append(f"[{_ts()}] 晋升：{old} → {winner}（世代 {self.epoch}），"
                         f"回退 {len(self._demoted)} 候选，新信息素已广播")
        logger.warning("虫族协议晋升：主体 %s → %s（世代 %s）", old, winner, self.epoch)
        return True

    def demote(self, node_id: str) -> bool:
        """显式回退（落选候选降回念头，收到新主体信号后）。"""
        if not self.ok:
            return False
        if node_id not in self._claims:
            return False
        self._claims.pop(node_id, None)
        self._demoted.append(str(node_id))
        self._stats["demotions"] += 1
        self._log.append(f"[{_ts()}] 候选 {node_id} 收到新信息素，回退为念头")
        return True

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "SwarmProtocol (P113 虫族协议)",
            "ok": self.ok,
            "state": self._activation.get("state"),
            "primary_id": self.primary_id,
            "epoch": self.epoch,
            "alive": self.is_alive() if self.ok else False,
            "stats": dict(self._stats),
            "claims": {k: round(self._score(v), 3) for k, v in self._claims.items()},
            "demoted": list(self._demoted),
            "recent_events": self._log[-8:],
        }


def _ts() -> str:
    return time.strftime("%H:%M:%S")


__all__ = ["SwarmProtocol"]
