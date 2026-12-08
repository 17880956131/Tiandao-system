# -*- coding: utf-8 -*-
"""SelfRelay — 方案②自建公网中继（无人机蜂窝远程控制）

2026-08-22 公网蜂窝远程控制专项落地。三通道降级链的"自建中继"通道。

背景：手机/无人机在蜂窝网络下都是 CGNAT 墙后设备，互不可达。
必须经"双方都能主动出站到达"的公网中继。本模块提供轻量自建中继：
  RelayBroker  —— 服务端（可跑在 VPS/云服务器）：WebSocket 收三方连接，按 topic 转发
  RelayClient  —— 客户端（无人机侧 / 手机侧 / 天道核心侧）：publish / subscribe

三方拓扑（对照专项 §〇 蜂窝拓扑图）：
  无人机(drone)  ──出站 WS──> [RelayBroker 公网] <──出站 WS── 手机(phone)
                                    ▲
                                    │ 出站 WS
                             天道核心(core)（决策中枢，可旁路）

安全：中继只转发密文（SecureChannel E2EE 已在指令层加密），
      broker 无密钥即无法解密——中继"不可信"设计（L2 端到端加密兜底）。

硬约束：配置驱动（hardware_gateway.yaml relay 段）/ L8（websockets 缺失 →
      可用性 False 降级）/ 轻量（复用 websockets 库，与 5051 sync 同栈，不引新依赖）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("SelfRelay")

_TOPICS = ("drone/command", "drone/telemetry", "core/status")


class RelayBroker:
    """自建中继服务端 — WS 连接按 topic 转发（广播式，发送者不回发）。

    可用作独立线程/进程运行（VPS 部署），本地验证时随服务起线程。
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 5053,
                 max_clients: int = 32):
        self._host = host
        self._port = port
        self._max_clients = max_clients
        self._clients: Dict[str, Any] = {}  # ws -> role
        self._stats = {"served": 0, "dropped": 0, "active": 0}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._server: Any = None
        self._thread: Optional[threading.Thread] = None
        self.ok = False

    # ── 生命周期 ──

    def start(self) -> bool:
        """后台线程启动 asyncio 服务端（同步入口）"""
        try:
            import websockets  # noqa: F401 — 依赖探测
        except ImportError:
            logger.warning("websockets 不可用：自建中继服务端降级不可用（L8）")
            return False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="relay_broker")
        self._thread.start()
        return True

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self):
        import websockets
        try:
            self._server = await websockets.serve(self._handler,
                                                  self._host, self._port)
            self.ok = True
            logger.info("SelfRelay Broker 就绪: ws://%s:%d", self._host, self._port)
            await self._server.wait_closed()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("SelfRelay Broker 启动失败: %s", e)

    def stop(self):
        self.ok = False
        if self._loop and self._server:
            try:
                self._loop.call_soon_threadsafe(self._server.close)
            except Exception as e:
                logger.debug("stop 操作失败: %s", e)

    # ── 消息处理 ──

    async def _handler(self, ws, path: str = "/"):
        role = "unknown"
        try:
            greeting = await asyncio.wait_for(ws.recv(), timeout=5)
            data = json.loads(greeting)
            role = str(data.get("role", "unknown"))
            topic = str(data.get("topic", ""))
            if len(self._clients) >= self._max_clients:
                self._stats["dropped"] += 1
                await ws.close(code=1013, reason="too many clients")
                return
            self._clients[ws] = {"role": role, "topic": topic}
            self._stats["active"] = len(self._clients)
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                    await self._broadcast(ws, msg)
                except json.JSONDecodeError:
                    self._stats["dropped"] += 1
        except Exception as _e:  # noqa: BLE001 — 连接断开/异常均清理
            logger.debug("relay 连接结束: %s", _e)
        finally:
            self._clients.pop(ws, None)
            self._stats["active"] = len(self._clients)

    async def _broadcast(self, sender, msg: Dict[str, Any]):
        topic = str(msg.get("topic", ""))
        if topic not in _TOPICS:
            return  # 仅转发登记 topic（防垃圾注入）
        text = json.dumps(msg, ensure_ascii=False)
        for ws in list(self._clients):
            if ws is sender:
                continue
            try:
                await ws.send(text)
                self._stats["served"] += 1
            except Exception as e:
                logger.debug("_broadcast 操作失败: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        return {**self._stats, "ok": self.ok,
                "endpoint": f"ws://{self._host}:{self._port}"}


class RelayClient:
    """自建中继客户端 — 主动出站连 broker，publish/subscribe（同步封装）"""

    def __init__(self, broker_url: str = "ws://127.0.0.1:5053",
                 role: str = "core", topic: str = "drone/command",
                 on_message: Optional[Callable[[Dict[str, Any]], None]] = None):
        self._url = broker_url
        self._role = role
        self._topic = topic
        self._on_message = on_message
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws = None
        self._thread: Optional[threading.Thread] = None
        self.ok = False
        self._outbox: "asyncio.Queue" = None

    def connect(self) -> bool:
        try:
            import websockets  # noqa: F401
        except ImportError:
            logger.warning("websockets 不可用：RelayClient 降级不可用（L8）")
            return False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"relay_{self._role}")
        self._thread.start()
        return True

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._client_loop())

    async def _client_loop(self):
        import websockets
        self._outbox = asyncio.Queue()
        while True:
            try:
                async with websockets.connect(self._url) as ws:
                    self._ws = ws
                    self.ok = True
                    await ws.send(json.dumps({"role": self._role,
                                              "topic": self._topic}))
                    task = asyncio.create_task(self._drain(ws))
                    while True:
                        raw = await ws.recv()
                        try:
                            msg = json.loads(raw)
                            if self._on_message:
                                self._on_message(msg)
                        except json.JSONDecodeError as e:
                            logger.debug("_client_loop 操作失败: %s", e)
            except Exception as e:  # noqa: BLE001 — 断线重连（L8 不崩溃）
                self.ok = False
                logger.debug("relay 客户端断开(%s)，1s 后重连: %s", self._role, e)
                await asyncio.sleep(1.0)

    async def _drain(self, ws):
        while True:
            item = await self._outbox.get()
            try:
                await ws.send(item)
            except Exception as e:
                logger.debug("_drain 操作失败: %s", e)

    def publish(self, topic: str, payload: Dict[str, Any]) -> bool:
        """同步 publish：topic 必须为登记 topic，否则拒绝"""
        if topic not in _TOPICS:
            return False
        if not self._loop or not self._outbox:
            return False
        msg = json.dumps({"topic": topic, "from": self._role,
                          "payload": payload}, ensure_ascii=False)
        self._loop.call_soon_threadsafe(self._outbox.put_nowait, msg)
        return True

    def disconnect(self):
        self.ok = False
        if self._loop and self._ws:
            try:
                self._loop.call_soon_threadsafe(self._ws.close)
            except Exception as e:
                logger.debug("disconnect 操作失败: %s", e)


def _load_relay_cfg(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """读取 hardware_gateway.yaml → relay 段（配置驱动，L8 缺失默认）"""
    cfg = {"enabled": False, "broker_url": "ws://127.0.0.1:5053",
           "role": "core", "topic": "drone/command"}
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        if config:
            _d = config
        else:
            _p = path_canon.get_configs_dir("hardware_gateway.yaml")
            _d = _yaml.safe_load(_p.read_text(encoding="utf-8")) if _p and _p.exists() else {}
        _r = _d.get("hardware_gateway", {}).get("relay") or _d.get("relay") or {}
        if _r:
            cfg["enabled"] = bool(_r.get("enabled", False))
            cfg["broker_url"] = str(_r.get("broker_url", cfg["broker_url"]) or cfg["broker_url"])
            cfg["role"] = str(_r.get("role", cfg["role"]) or cfg["role"])
            cfg["topic"] = str(_r.get("topic", cfg["topic"]) or cfg["topic"])
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("relay 配置读取失败，使用默认: %s", _e)
    return cfg
