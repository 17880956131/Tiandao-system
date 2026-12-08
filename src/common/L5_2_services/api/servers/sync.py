# -*- coding: utf-8 -*-
"""天道双端互通 — WebSocket 实时同步 + 远程控制

架构:
  PC端(chrome) ──WebSocket──┐
                             ├── 状态广播() ──→ 所有已配对设备
  手机端(app) ──WebSocket──┘

每台设备有唯一ID, 配对后即可互通:
  - 认知状态(energy/attention/entropy/clarity)实时广播
  - 一端发送聊天消息 → 另一端也显示
  - 一端触发操作 → 另一端可见
  - 远程控制: 手机可触发PC的模块执行
"""


import asyncio, json, time, uuid, logging, threading, os, yaml
from typing import Any, Dict, List, Optional, Set
import websockets
from websockets.server import serve, WebSocketServerProtocol

# 从 configs/services/server_ports.yaml 读取端口（禁止硬编码）
from common.L2_0_tools.path.canon import path_canon
from common.L1_0_definitions.types.system.api_sync_types import Device
from common.L5_2_services.api.user_auth import UserAuth
_ports_cfg = {}
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _ports_path = _get_cfg("server_ports", required=False)
except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
    _ports_path = None
if not _ports_path:
    _ports_path = str(path_canon.get_configs_dir("server_ports.yaml"))
if os.path.exists(_ports_path):
    with open(_ports_path, "r", encoding="utf-8") as f:
        _ports_cfg = yaml.safe_load(f) or {}

_sync_cfg = _ports_cfg.get("sync_server", {})
SYNC_HOST = _sync_cfg.get("host", "0.0.0.0")
SYNC_PORT = _sync_cfg.get("port", 5051)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TiandaoSync")

# ═══════════════════════════════════════════
# 设备管理
# ═══════════════════════════════════════════
class DeviceHub:
    def __init__(self):
        self._devices: Dict[str, Device] = {}
        self._lock = threading.Lock()

    def register(self, ws, info: dict) -> Device:
        did = info.get("device_id", str(uuid.uuid4())[:8])
        dtype = info.get("device_type", "pc")
        dname = info.get("device_name", dtype)
        uid = info.get("user_id", 0)
        uname = info.get("username", "")
        token = info.get("token", "")

        # 验证token（跨用户隔离的关键）
        if token:
            user = UserAuth.verify_token(token)
            if user:
                uid = user["id"]
                uname = user["username"]

        with self._lock:
            if did in self._devices:
                dev = self._devices[did]
                dev.ws = ws
                dev.connected_at = time.time()
                dev.paired = True
                dev.user_id = uid
                dev.username = uname
            else:
                dev = Device(
                    device_id=did, device_type=dtype,
                    device_name=dname, ws=ws,
                    user_id=uid, username=uname,
                    connected_at=time.time(), paired=True
                )
                self._devices[did] = dev
            dev.last_seen = time.time()
        return dev

    def unregister(self, ws):
        with self._lock:
            for d in self._devices.values():
                if d.ws is ws:
                    d.ws = None
                    d.paired = False
                    return d.device_id
        return None

    def get_all(self) -> List[Device]:
        with self._lock:
            return [d for d in self._devices.values() if d.paired and d.ws]

    def get_others(self, exclude_ws) -> List[Device]:
        with self._lock:
            return [d for d in self._devices.values()
                    if d.paired and d.ws and d.ws is not exclude_ws]

    def get_others_same_user(self, ws, user_id: int) -> List[Device]:
        """获取同一用户的其他设备（用户隔离的关键）"""
        with self._lock:
            return [d for d in self._devices.values()
                    if d.user_id == user_id and d.paired and d.ws and d.ws is not ws]

    def list_devices(self) -> list:
        with self._lock:
            return [{
                "device_id": d.device_id,
                "device_type": d.device_type,
                "device_name": d.device_name,
                "paired": d.paired,
                "online": d.ws is not None,
                "connected_at": d.connected_at,
            } for d in self._devices.values()]

    def get_by_id(self, did: str) -> Optional[Device]:
        with self._lock:
            return self._devices.get(did)

    def get_user_id_for_ws(self, ws) -> int:
        with self._lock:
            for d in self._devices.values():
                if d.ws is ws:
                    return d.user_id
        return 0

hub = DeviceHub()

# 全局认知状态（所有配对设备共享）
shared_cognitive = {
    "energy": 0.65, "attention": 0.55, "entropy": 0.25,
    "clarity": 0.60, "painting_gap": 0.70, "intent": ""
}

# 全局消息历史(最近50条, 新设备加入时同步)
message_history: List[dict] = []

# ═══════════════════════════════════════════
# WebSocket 处理器
# ═══════════════════════════════════════════
async def handle_connection(ws: WebSocketServerProtocol, path: str = "/"):
    did = None
    try:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type", "")
            sender_info = msg.get("sender", {})

            # ── 设备注册 ──
            if msg_type == "register":
                device = hub.register(ws, sender_info)
                did = device.device_id
                logger.info("[注册] %s(%s) id=%s 已配对", device.device_name, device.device_type, did)

                # 告诉设备它的ID
                await ws.send(json.dumps({
                    "type": "registered",
                    "device_id": did,
                    "devices": hub.list_devices(),
                    "cognitive": shared_cognitive,
                    "history": message_history[-10:],
                }, ensure_ascii=False))

                # 告诉其他设备有新设备加入
                await broadcast_to_others(ws, {
                    "type": "device_joined",
                    "device": {
                        "device_id": did, "device_type": device.device_type,
                        "device_name": device.device_name,
                    },
                    "devices": hub.list_devices(),
                })
                continue

            # ── 心跳 ──
            if msg_type == "ping":
                await ws.send(json.dumps({"type": "pong"}))
                continue

            # ── 认知状态广播 ──
            if msg_type == "cognitive_update":
                old_state = shared_cognitive.copy()
                shared_cognitive.update(msg.get("state", {}))
                # 广播给其他设备
                await broadcast_to_others(ws, {
                    "type": "cognitive_sync",
                    "state": shared_cognitive,
                    "from_device": did,
                    "delta": {k: shared_cognitive[k] for k in shared_cognitive
                              if shared_cognitive[k] != old_state.get(k)},
                })
                continue

            # ── 聊天消息广播 ──
            if msg_type == "chat_user":
                chat = {
                    "role": "user",
                    "text": msg.get("text", ""),
                    "sender_device": did,
                    "sender_name": sender_info.get("device_name", ""),
                    "time": time.time(),
                }
                message_history.append(chat)
                if len(message_history) > 50: message_history.pop(0)
                await broadcast_to_others(ws, {
                    "type": "chat_sync", **chat
                })
                continue

            # ── 系统回复广播 ──
            if msg_type == "chat_system":
                chat = {
                    "role": "system",
                    "type": msg.get("chat_type", "general"),
                    "text": msg.get("text", ""),
                    "badge": msg.get("badge", ""),
                    "time": time.time(),
                }
                message_history.append(chat)
                if len(message_history) > 50: message_history.pop(0)
                await broadcast_to_others(ws, {
                    "type": "chat_sync", **chat
                })
                continue

            # ── 远程控制: 触发PC执行 ──
            if msg_type == "remote_command":
                cmd = msg.get("command", "")
                target = msg.get("target_device")  # 指定目标, 不指定则广播
                payload = {
                    "type": "remote_command",
                    "command": cmd,
                    "text": msg.get("text", ""),
                    "from_device": did,
                    "from_name": sender_info.get("device_name", ""),
                }
                if target:
                    target_dev = hub.get_by_id(target)
                    if target_dev and target_dev.ws:
                        await target_dev.ws.send(json.dumps(payload, ensure_ascii=False))
                else:
                    await broadcast_to_others(ws, payload)
                continue

    except websockets.exceptions.ConnectionClosed as e:
        logger.debug("handle_connection 操作失败: %s", e)
    finally:
        unreg_did = hub.unregister(ws) if did else None
        if unreg_did:
            logger.info("[断开] device=%s", unreg_did)
            await broadcast_all({
                "type": "device_left",
                "device_id": unreg_did,
                "devices": hub.list_devices(),
            })

async def broadcast_to_others(ws, msg: dict):
    """广播给同一用户的其他设备（用户隔离）"""
    user_id = hub.get_user_id_for_ws(ws)
    if user_id > 0:
        devices = hub.get_others_same_user(ws, user_id)
    else:
        devices = hub.get_others(ws)  # fallback 未登录用户
    if not devices:
        return
    payload = json.dumps(msg, ensure_ascii=False)
    await asyncio.gather(
        *(d.ws.send(payload) for d in devices if d.ws),
        return_exceptions=True
    )

async def broadcast_all(msg: dict):
    payload = json.dumps(msg, ensure_ascii=False)
    await asyncio.gather(
        *(d.ws.send(payload) for d in hub.get_all()),
        return_exceptions=True
    )

# ═══════════════════════════════════════════
# 启动
# ═══════════════════════════════════════════

def start_sync_server():
    logger.info("双端互通服务启动在 ws://%s:%d", SYNC_HOST, SYNC_PORT)
    async def main():
        async with serve(handle_connection, SYNC_HOST, SYNC_PORT):
            await asyncio.Future()  # run forever
    asyncio.run(main())

def run_in_thread():
    t = threading.Thread(target=start_sync_server, daemon=True)
    t.start()
    return t

if __name__ == "__main__":
    print(f"天道双端互通服务 → ws://{SYNC_HOST}:{SYNC_PORT}")
    start_sync_server()
