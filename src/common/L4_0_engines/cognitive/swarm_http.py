# -*- coding: utf-8 -*-
"""虫族协议真实心跳通道（SwarmHttpNode）— L0 文件占位的真实化（P113 接入）

用户拍板（2026-08-18，"先把虫族心跳做完…手机不在身边根本测试不了后面这些做法"
→ 选定"虫族心跳真实化 + 本地多节点验证"）：把 L0 文件事件通道升级为真实 HTTP 心跳，
localhost 多节点完整模拟：心跳 → 失联 → 竞争 → 仲裁晋升 → 新主体收敛，全程无需手机。

复用不重造：
  - SwarmProtocol = 协议状态机（信息素/失联/竞争/仲裁/晋升/回退），本层只做 IO 搬运
  - 标准库 http.server + urllib.request（零新增依赖，轻量节点服务）
  - Gossip 语义（RemoteNodeRegistry 同源）：心跳超时移除 / 多源共识

端点设计（每节点一个轻量 HTTP 服务）：
  POST /heartbeat  主体广播信息素 → 观察者 observe_heartbeat + 向其他 peer 转发 /watch
  POST /watch      观察者共识传播（"我观察到主体"）→ 收方 observe(source=观察者)，不再转发（防环）
  POST /claim      候选竞争声明 → 收方 protocol.claim（多节点 claims 一致 → 仲裁一致）
  POST /promote    新主体广播 → 收方 observe(新信息素) + 若自己曾声明则 demote 回退
  POST /ops        本地协议操作（check_succession/claim/arbitrate/finalize/heartbeat）—
                   供验证脚本/运维驱动，时序可控
  GET  /status     激活报告（协议状态 + 节点信息）

共识机制（防单链路断/信号伪造误判）：
  主体心跳广播 → 每个观察者向邻居转发 /watch（独立观察源）→ 每个节点 _heartbeat_sources
  ≥ min_consensus_sources 才算"主体活着"；主体失联后 watch 自然消失 → 源数归零 → 确认死亡。

硬约束：默认关零回归 / 配置驱动 swarm_runtime.yaml `http:` 段 / L8 单 peer 失败跳过不崩 /
        协议/IO 分离（真实 Gossip 只替换本层，状态机不动）。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib import request as _ureq
from urllib.error import URLError

logger = logging.getLogger("SwarmHttpNode")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("swarm_http 执行失败: %s", e)
    yaml = None


def _load_config() -> Dict[str, Any]:
    try:
        import os
        path = ""
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            path = _get_cfg("swarm_runtime", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
            logger.debug("_load_config 执行失败: %s", e)
            path = ""
        if not path:
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            path = os.path.join(root, "configs", "swarm_runtime.yaml")
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            rt = data.get("swarm_runtime") or {}
            return rt.get("http") or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("虫族 HTTP 通道配置加载失败(用缺省): %s", e)
    return {}


class SwarmHttpNode:
    """虫族协议节点：真实 HTTP 心跳通道（服务端 + 广播客户端，默认关）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 protocol: Any = None, node_id: str = "node"):
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", False))
        self.node_id = str(node_id)
        self.protocol = protocol  # SwarmProtocol 实例（注入，单例）
        self.host = str(cfg.get("host", "127.0.0.1"))
        self.port = int(cfg.get("port", 0) or 0)
        self.peers: List[str] = [str(p).rstrip("/") for p in (cfg.get("peers") or [])]
        self.timeout = float(cfg.get("request_timeout", 1.0) or 1.0)
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._watch_seen: set = set()  # (primary, epoch) 去重（防 /watch 环路）
        # peer 健康状态：连续失败≥2 → 标记 offline 跳过广播（Gossip 超时移除语义），
        # 周期性探测恢复——失联节点不拖慢整组广播（真实网络必要）。
        self._peer_fails: Dict[str, int] = {}
        self._peer_offline_until: Dict[str, float] = {}
        self.offline_skip = int(cfg.get("offline_skip", 2) or 2)
        self.probe_interval = float(cfg.get("probe_interval", 5.0) or 5.0)
        self._stats = {"hb_recv": 0, "watch_sent": 0, "claim_recv": 0, "promote_recv": 0}

    # ── 服务端 ──

    def start(self) -> bool:
        """启动本节点 HTTP 服务（默认关零回归：disabled 不启动）。"""
        if not self.ok:
            return False
        if self._server is not None:
            return True

        class _Handler(BaseHTTPRequestHandler):
            node = self  # 闭包引用

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                try:
                    n = int(self.headers.get("Content-Length", "0") or 0)
                    raw = self.rfile.read(n) if n else b"{}"
                    return json.loads(raw.decode("utf-8") or "{}") or {}
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("_read_json 执行失败: %s", e)
                    return {}

            def do_POST(self) -> None:
                try:
                    self._route_post()
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("节点 %s 处理 %s 失败: %s",
                                   self.node.node_id, self.path, str(e)[:80])
                    self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

            def _route_post(self) -> None:
                payload = self._read_json()
                if self.path == "/heartbeat":
                    r = self.node._on_heartbeat(payload)
                elif self.path == "/watch":
                    r = self.node._on_watch(payload)
                elif self.path == "/claim":
                    r = self.node._on_claim(payload)
                elif self.path == "/promote":
                    r = self.node._on_promote(payload)
                elif self.path == "/ops":
                    r = self.node._on_ops(payload)
                else:
                    self._send_json(404, {"ok": False, "error": "no such endpoint"})
                    return
                self._send_json(200, r)

            def do_GET(self) -> None:
                if self.path == "/status":
                    self._send_json(200, self.node.get_status())
                else:
                    self._send_json(404, {"ok": False, "error": "no such endpoint"})

            def log_message(self, *args: Any) -> None:  # 静默访问日志
                pass

        try:
            self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
            self.port = int(self._server.server_address[1])  # port=0 自动分配后回读
            self._thread = threading.Thread(target=self._server.serve_forever,
                                            daemon=True, name=f"swarm-http-{self.node_id}")
            self._thread.start()
            logger.info("虫族节点 %s HTTP 通道就绪: http://%s:%d (peers=%d)",
                        self.node_id, self.host, self.port, len(self.peers))
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("虫族节点 %s HTTP 服务启动失败(保持关闭): %s",
                           self.node_id, str(e)[:100])
            self._server = None
            return False

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("stop 执行失败: %s", e)
            self._server = None
            self._thread = None

    # ── 端点处理 ──

    def _on_heartbeat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """主体广播到达：观察者记录 + 向其他 peer 转发 /watch（观察者共识源）。"""
        self._stats["hb_recv"] += 1
        primary = str(payload.get("primary_id", ""))
        epoch = int(payload.get("epoch", 0))
        sender = str(payload.get("sender", ""))
        if not primary:
            return {"ok": False, "error": "缺 primary_id"}
        if self.protocol is not None:
            # 自己作为独立观察源（source=本节点）
            self.protocol.observe_heartbeat(primary, epoch, source=self.node_id)
        # 向其他 peer 转发 /watch（除发送者外，防环：watch 不再转发）
        key = (primary, epoch)
        if key not in self._watch_seen and self.protocol is not None and self.protocol.ok:
            self._watch_seen.add(key)
            n = self._broadcast("/watch", {"primary_id": primary, "epoch": epoch,
                                           "source": self.node_id},
                                skip=[sender or self.node_id])
            self._stats["watch_sent"] += n
        return {"ok": True, "node": self.node_id, "primary_id": primary, "epoch": epoch}

    def _on_watch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """观察者共识：记录 source 为独立心跳源（不刷新权威源时间戳，防环不转发）。"""
        primary = str(payload.get("primary_id", ""))
        epoch = int(payload.get("epoch", 0))
        source = str(payload.get("source", "")) or self.node_id
        if not primary:
            return {"ok": False, "error": "缺 primary_id"}
        if self.protocol is not None:
            self.protocol.observe_heartbeat(primary, epoch, source=source)
        return {"ok": True, "node": self.node_id, "source": source}

    def _on_claim(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """竞争声明到达：登记进协议（多节点 claims 一致 → 仲裁一致）。"""
        self._stats["claim_recv"] += 1
        if self.protocol is None:
            return {"ok": False, "error": "无协议实例"}
        ok = self.protocol.claim(
            str(payload.get("node_id", "")),
            float(payload.get("completeness", 0.0)),
            float(payload.get("freshness", 0.0)),
            float(payload.get("capability", 0.0)),
        )
        if not ok:
            logger.warning("节点 %s 拒绝声明 %s（窗口至 %.1f，now=%.1f）",
                           self.node_id, payload.get("node_id"),
                           getattr(self.protocol, "_claims_open_until", -1), time.time())
        return {"ok": bool(ok), "node": self.node_id, "accepted": bool(ok),
                "reason": "" if ok else "窗口未开/已关"}

    def _on_promote(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """新主体广播到达：接受新权威（adopt_primary）+ 落选候选回退。"""
        self._stats["promote_recv"] += 1
        winner = str(payload.get("winner", ""))
        epoch = int(payload.get("epoch", 0))
        if not winner:
            return {"ok": False, "error": "缺 winner"}
        if self.protocol is not None:
            # 晋升=权威源变更：即使已有旧 primary_id 也切换到新主体（adopt 而非 observe）
            self.protocol.adopt_primary(winner, epoch, source=f"promotion:{self.node_id}")
            # 若本节点曾声明竞争且非胜者 → 显式回退
            if self.node_id != winner and self.node_id in getattr(self.protocol, "_claims", {}):
                self.protocol.demote(self.node_id)
        return {"ok": True, "node": self.node_id, "winner": winner, "epoch": epoch}

    def _on_ops(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """本地协议操作（验证/运维驱动，时序可控）。"""
        op = str(payload.get("op", ""))
        proto = self.protocol
        if proto is None:
            return {"ok": False, "error": "无协议实例"}
        if op == "check_succession":
            return {"ok": True, "result": proto.check_succession()}
        if op == "claim":
            ok = proto.claim(
                str(payload.get("node_id", self.node_id)),
                float(payload.get("completeness", 0.0)),
                float(payload.get("freshness", 0.0)),
                float(payload.get("capability", 0.0)),
            )
            # 广播声明给 peers（多节点 claims 一致 → 仲裁一致）
            if ok:
                self.broadcast_claim(self.node_id, float(payload.get("completeness", 0.0)),
                                     float(payload.get("freshness", 0.0)),
                                     float(payload.get("capability", 0.0)))
            return {"ok": bool(ok), "result": "窗口内已登记并广播" if ok else "窗口未开/已关"}
        if op == "arbitrate":
            return {"ok": True, "result": proto.arbitrate()}
        if op == "finalize":
            winner = str(payload.get("winner", "")) or proto._winner
            ok = proto.finalize(winner or None)
            if ok:
                self.broadcast_promote(proto.primary_id, proto.epoch)
            return {"ok": bool(ok), "result": {"winner": proto.primary_id,
                                               "epoch": proto.epoch} if ok else "finalize 失败"}
        if op == "heartbeat":
            ok = proto.heartbeat(str(payload.get("primary_id", self.node_id)),
                                 source=self.node_id)
            return {"ok": bool(ok)}
        return {"ok": False, "error": f"未知 op: {op}"}

    # ── 广播客户端 ──

    def _post(self, url: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """单 peer POST（L8：失败跳过返回 None，不崩）+ 健康跟踪。

        连续失败 offline_skip 次 → 标记 offline（跳过广播，防失联节点拖慢整组）；
        周期性（probe_interval）恢复探测。
        """
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = _ureq.Request(url, data=data, method="POST",
                                headers={"Content-Type": "application/json"})
            with _ureq.urlopen(req, timeout=self.timeout) as resp:
                self._peer_fails[url] = 0
                return json.loads(resp.read().decode("utf-8") or "{}")
        except Exception as e:  # noqa: BLE001 — L8（含 URLError 连接拒绝/超时）
            self._peer_fails[url] = self._peer_fails.get(url, 0) + 1
            if self._peer_fails[url] >= self.offline_skip:
                self._peer_offline_until[url] = time.time() + self.probe_interval
            logger.warning("虫族广播 %s 失败(跳过): %s", url, str(e)[:80])
            return None

    def _is_peer_online(self, url: str) -> bool:
        """离线阈值内跳过广播；探测窗口到期后放行重试。"""
        until = self._peer_offline_until.get(url, 0.0)
        return time.time() >= until

    def _broadcast(self, path: str, payload: Dict[str, Any],
                   skip: Optional[List[str]] = None) -> int:
        """向所有 peer 并行广播（skip=发送者排除；offline peer 跳过防拖慢）。

        并行 = 慢/失联 peer 不阻塞其他节点（死节点超时不再拖慢声明传播）。
        返回成功数。
        """
        targets = []
        for p in self.peers:
            if self._url_of(p) in (skip or []):
                continue
            if not self._is_peer_online(p):
                continue  # 失联阈值内跳过（周期探测恢复）
            targets.append(p)
        if not targets:
            return 0
        results: list = []
        threads = []
        for p in targets:
            t = threading.Thread(target=lambda u=p: results.append(self._post(f"{u}{path}", payload)),
                                 daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=self.timeout + 0.5)
        return sum(1 for r in results if r is not None)

    def _url_of(self, peer: str) -> str:
        return peer.rstrip("/")

    def broadcast_heartbeat(self, primary_id: str, epoch: int = 0) -> int:
        """主体广播信息素（sender=本节点，peer 收到后转发 watch）。"""
        if not self.ok:
            return 0
        return self._broadcast("/heartbeat", {"primary_id": str(primary_id),
                                              "epoch": int(epoch),
                                              "sender": self.node_id})

    def broadcast_claim(self, node_id: str, completeness: float = 0.0,
                        freshness: float = 0.0, capability: float = 0.0) -> int:
        if not self.ok:
            return 0
        return self._broadcast("/claim", {"node_id": str(node_id),
                                          "completeness": float(completeness),
                                          "freshness": float(freshness),
                                          "capability": float(capability)})

    def broadcast_promote(self, winner: str, epoch: int) -> int:
        if not self.ok:
            return 0
        return self._broadcast("/promote", {"winner": str(winner), "epoch": int(epoch)})

    # ── L13 激活报告 ──

    def get_status(self) -> Dict[str, Any]:
        proto_rep = {}
        if self.protocol is not None:
            try:
                proto_rep = self.protocol.get_activation_report()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("get_status 执行失败: %s", e)
        return {
            "module": "SwarmHttpNode (P113 真实心跳通道)",
            "ok": self.ok, "node_id": self.node_id,
            "listening": self._server is not None,
            "host": self.host, "port": self.port,
            "peers": self.peers,
            "stats": dict(self._stats),
            "protocol": proto_rep,
        }


__all__ = ["SwarmHttpNode"]
