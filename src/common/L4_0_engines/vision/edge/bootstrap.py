# -*- coding: utf-8 -*-
"""

天道 边缘节点引导代理 + 服务端编排器 v22.0

架构:
  ┌─────────────────────────────────────────────────────────────┐
  │                    服务器 (天道主脑)                         │
  │  EdgeOrchestrator (WebSocket Server :9755)                  │
  │    │                                                        │
  │    ├→ 接收: 传感器遥测 / 摄像头帧 / 算力贡献                 │
  │    ├→ 发送: 控制指令 / 算力任务 / 状态查询                   │
  │    │                                                        │
  │    ├→ Hilbert意识注入 (传感器 → 感知 → Born)                │
  │    ├→ 视觉管道 (摄像头帧 → CNN → 世界模型)                  │
  │    └→ 算力调度 (DistributedComputeOrchestrator)             │
  │                                                             │
  │    ws://server:9755                                          │
  │    ┌──────────┬──────────┬──────────┬──────────┐            │
  │    ↓          ↓          ↓          ↓          ↓            │
  │  Robot-1   Robot-2   裸机-1   手机-1    摄像头-1             │
  │  bootstrap  bootstrap bootstrap bootstrap  bootstrap        │
  │  agent.py   agent.py   agent.py   agent.py   agent.py       │
  │  (~50KB)    (~50KB)    (~50KB)    (~50KB)    (~50KB)        │
  │                                                             │
  │  每个节点做的事:                                              │
  │    1. 自检硬件 → 注册到服务器                                │
  │    2. 采集传感器 → 发送遥测                                  │
  │    3. 摄像头 → 发送视觉帧                                    │
  │    4. 接收指令 → 执行(电机/舵机/显示)                        │
  │    5. 接收算力任务 → 本地计算 → 返回结果                     │
  └─────────────────────────────────────────────────────────────┘

引导代理只需 Python 3.8+ (树莓派/Jetson/Android Termux 均可)
不需要 Windows, 不需要 GPU, 不需要大模型。

用法:
  # 服务端 (你的 Windows)
  python src/common/L4_0_engines/vision/edge/bootstrap.py --server

  # 边缘节点 (树莓派/Jetson/另一台电脑)
  pip install psutil numpy websockets  # 只这3个
  python edge_bootstrap.py --connect ws://192.168.1.100:9755
"""
from common.L3_0_base import BaseModule

import sys, time, json, struct, hashlib, threading, socket
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace
from common.L4_0_engines.vision.edge._types import EdgeNode


from common.L1_0_definitions.constants import SEP
import logging
_logger = logging.getLogger(__name__)
BUFFER_SIZE = 65536

# ═══════════════════════════════════════════════════════════
# 1. 边缘数据协议 — 模块化消息
# ═══════════════════════════════════════════════════════════
class EdgeMessageType(BaseModule):
    """消息类型枚举"""
    REGISTER    = "register"      # 节点注册 (硬件信息)
    HEARTBEAT   = "heartbeat"     # 心跳 (保活)
    TELEMETRY   = "telemetry"     # 传感器遥测 (CPU/RAM/Temp/Battery/IMU)
    VISUAL_FRAME = "visual"       # 摄像头帧 (JPEG)
    AUDIO_CHUNK  = "audio"        # 音频块 (PCM)
    COMPUTE_TASK = "compute_task" # 算力任务 -> 节点
    COMPUTE_RESULT = "compute_result"  # 算力结果 <- 节点
    COMMAND      = "command"      # 控制指令 -> 节点
    COMMAND_ACK  = "command_ack"  # 指令确认 <- 节点
    BORN_REPORT  = "born_report"  # Born状态报告 <- 服务端

# 消息: {type, node_id, seq, ts, payload}
# 二进制帧: [4字节type_len][type_bytes][4字节payload_len][payload_bytes]


def pack_message(msg_type: str, node_id: str, payload: dict, seq: int = 0) -> bytes:
    """打包消息 → bytes"""
    msg = {"t": msg_type, "nid": node_id, "seq": seq, "ts": time.time(), "p": payload}
    body = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    return struct.pack("!I", len(body)) + body


def unpack_header(data: bytes) -> Optional[int]:
    """解析4字节包头 → 正文长度"""
    if len(data) < 4:
        return None
    return struct.unpack("!I", data[:4])[0]


# ═══════════════════════════════════════════════════════════
# 2. 轻量引导代理 — 部署到任何裸机/机器人/手机上
# ═══════════════════════════════════════════════════════════
class BootstrapAgent(BaseModule):
    """
    边缘节点上的引导代理 — 自检硬件 → 连服务器 → 采集+上传+执行

    最小依赖: Python 3.8+ (psutil, numpy, websockets 可选)
    无GPU, 无Transformer, 无大模型 — 纯数据采集+中继。

    占 ~50KB, ~20行代码即可启动。
    """

    def __init__(self, node_id: str = None, node_type: str = "generic",
                 server_url: str = "ws://127.0.0.1:9755"):
        self.node_id = node_id or f"node_{hashlib.md5(str(time.time()).encode()).hexdigest()[:8]}"
        self.node_type = node_type  # robot / baremetal / phone / camera / sensor_hub
        self.server_url = server_url
        self.seq = 0
        self.connected = False
        self._ws = None
        self._running = False

        # 硬件能力探测
        self.capabilities = self._probe_hardware()
        self._telemetry_interval = 2.0  # 遥测间隔
        self._visual_interval = 0.2     # 视觉帧间隔 (5fps)
        self._camera = None
        self._mic_stream = None
        self._last_telemetry = 0
        self._last_visual = 0

    def _probe_hardware(self) -> dict:
        """自检硬件 — 发现传感器和执行器"""
        caps = {
            "python": sys.version.split()[0],
            "cpu_cores": 1, "ram_mb": 512,
            "camera": False, "mic": False, "speaker": False,
            "gpu": "none", "motors": 0, "display": False,
            "imu": False, "battery": False, "gps": False,
        }
        try:
            import os
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                caps["cpu_cores"] = os.cpu_count() or 1
                caps["ram_mb"] = (_st[0] // 1048576) if _st else 0
            else:
                import psutil
                caps["cpu_cores"] = psutil.cpu_count(logical=True)
                caps["ram_mb"] = psutil.virtual_memory().total // 1048576
            try:
                if os.name != "nt":
                    import psutil
                    b = psutil.sensors_battery()
                    if b:
                        caps["battery"] = True
            except Exception as e:
                _logger.debug("_probe_hardware 执行失败: %s", e)
        except ImportError as e:
            _logger.debug("_probe_hardware 执行失败: %s", e)

        try:
            import cv2
            tester = cv2.VideoCapture(0)
            if tester.isOpened():
                caps["camera"] = True
                tester.release()
        except Exception as e:
            _logger.debug("_probe_hardware 执行失败: %s", e)

        try:
            import sounddevice
            caps["mic"] = True
            caps["speaker"] = True
        except Exception as e:
            _logger.debug("_probe_hardware 执行失败: %s", e)

        # 机器人才有的
        if self.node_type == "robot":
            try:
                import serial
                caps["motors"] = 4  # 假设4个电机
            except Exception as e:
                _logger.debug("_probe_hardware 执行失败: %s", e)

        return caps

    def _connect(self):
        """建立 WebSocket 连接到服务器"""
        try:
            import asyncio
            import websockets
        except ImportError as e:
            _logger.debug("_connect 执行失败: %s", e)
            # 无 websockets → 用简单 HTTP 轮询
            return self._connect_http()

        # 异步 websocket 在同步代码中的桥接
        loop = asyncio.new_event_loop()
        try:
            self._ws = loop.run_until_complete(
                websockets.connect(self.server_url, ping_interval=20, ping_timeout=10)
            )
            self.connected = True
            return True
        except Exception as e:
            print(f"[{self.node_id}] WS连接失败: {e}, 回退HTTP")
            return self._connect_http()

    def _connect_http(self):
        """HTTP后备: 用简单 TCP socket"""
        host = self.server_url.replace("ws://", "").replace("/", "")
        if ":" in host:
            host, port = host.split(":")
        else:
            port = "9755"

        try:
            self._ws = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._ws.settimeout(10)
            self._ws.connect((host, int(port)))
            self._ws.settimeout(None)
            self.connected = True
            return True
        except Exception as e:
            print(f"[{self.node_id}] TCP连接失败: {e}")
            return False

    def _send(self, msg_type: str, payload: dict):
        if not self.connected or self._ws is None:
            return
        self.seq += 1
        data = pack_message(msg_type, self.node_id, payload, self.seq)
        try:
            if hasattr(self._ws, 'send'):
                import asyncio
                loop = asyncio.new_event_loop()
                loop.run_until_complete(self._ws.send(data))
            else:
                self._ws.send(data)
        except Exception as e:
            _logger.warning("_send 执行失败: %s", e)
            self.connected = False

    def _recv(self, timeout: float = 0.1) -> Optional[dict]:
        """接收服务器消息"""
        if not self.connected or self._ws is None:
            return None
        try:
            if hasattr(self._ws, 'recv'):
                import asyncio
                loop = asyncio.new_event_loop()
                data = loop.run_until_complete(
                    asyncio.wait_for(self._ws.recv(), timeout=timeout)
                )
            else:
                self._ws.settimeout(timeout)
                header = self._ws.recv(4)
                if not header or len(header) < 4:
                    return None
                body_len = struct.unpack("!I", header)[0]
                data = b""
                while len(data) < body_len:
                    chunk = self._ws.recv(min(4096, body_len - len(data)))
                    if not chunk:
                        return None
                    data += chunk
            if isinstance(data, bytes):
                data = json.loads(data.decode("utf-8"))
            elif isinstance(data, str):
                data = json.loads(data)
            return data.get("p", {}) if isinstance(data, dict) else {}
        except Exception as e:
            _logger.warning("_recv 执行失败: %s", e)
            return None

    def _collect_telemetry(self) -> dict:
        """采集传感器遥测"""
        telemetry = {"ts": time.time()}
        try:
            import os
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                telemetry["cpu_pct"] = 0.0
                telemetry["ram_pct"] = float(_st[2]) if _st else 0.0
                telemetry["ram_avail_mb"] = (_st[1] // 1048576) if _st else 0
            else:
                import psutil
                telemetry["cpu_pct"] = round(psutil.cpu_percent(interval=0.1), 1)
                telemetry["ram_pct"] = psutil.virtual_memory().percent
                telemetry["ram_avail_mb"] = psutil.virtual_memory().available // 1048576
            try:
                if os.name != "nt":
                    import psutil
                    b = psutil.sensors_battery()
                    if b:
                        telemetry["battery_pct"] = b.percent
                    telemetry["charging"] = b.power_plugged
            except Exception as e:
                _logger.warning("_collect_telemetry 执行失败: %s", e)
        except ImportError as e:
            _logger.debug("_collect_telemetry 执行失败: %s", e)
            telemetry["cpu_pct"] = 50.0
            telemetry["ram_pct"] = 50
        return telemetry

    def _capture_visual(self) -> Optional[bytes]:
        """采集一帧摄像头 → JPEG bytes"""
        if not self.capabilities["camera"]:
            return None
        try:
            import cv2
            if self._camera is None:
                self._camera = cv2.VideoCapture(0)
                self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 180)
            ret, frame = self._camera.read()
            if ret:
                _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 40])
                return jpg.tobytes()
        except Exception as e:
            _logger.warning("_capture_visual 执行失败: %s", e)
        return None

    def _execute_command(self, cmd: dict) -> dict:
        """执行服务器下发的控制指令"""
        action = cmd.get("action", "")
        result = {"action": action, "ok": True}

        if action == "move_motor":
            # 机器人: 电机控制
            motor_id = cmd.get("motor_id", 0)
            speed = cmd.get("speed", 0)
            result["detail"] = f"motor_{motor_id} → {speed}"
            # 实际: serial.write(f"M{motor_id}S{speed}\n")

        elif action == "display_text":
            # 显示文字
            text = cmd.get("text", "")
            result["detail"] = f"display: {text[:40]}"
            print(f"\n[屏幕] {text}")

        elif action == "play_sound":
            # 播放声音
            text = cmd.get("text", "")
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
                result["detail"] = f"TTS: {text[:40]}"
            except Exception as e:
                _logger.warning("_execute_command 执行失败: %s", e)
                print(f"[TTS] {text}")

        elif action == "compute":
            # 算力借调
            size = cmd.get("size", 100)
            a = np.random.randn(size, size).astype(np.float32)
            b = np.random.randn(size, size).astype(np.float32)
            c = np.dot(a, b)
            result["detail"] = f"matmul {size}x{size} → mean={float(np.mean(c)):.4f}"

        elif action == "shutdown":
            result["detail"] = "shutting down"
            self._running = False

        return result

    def register(self):
        """向服务器注册"""
        self._send(EdgeMessageType.REGISTER, {
            "node_type": self.node_type,
            "capabilities": self.capabilities,
        })

    def run(self):
        """主循环: 注册 → 遥测 → 视觉 → 指令 → 循环"""
        print(f"\n{'='*50}")
        print(f"  Tiandao Bootstrap Agent")
        print(f"  Node: {self.node_id}  Type: {self.node_type}")
        print(f"  CPU: {self.capabilities['cpu_cores']}核  RAM: {self.capabilities['ram_mb']//1024}GB")
        print(f"  Camera: {'✅' if self.capabilities['camera'] else '❌'}  "
              f"Mic: {'✅' if self.capabilities['mic'] else '❌'}")
        print(f"  Server: {self.server_url}")
        print(f"{'='*50}\n")

        if not self._connect():
            print(f"[{self.node_id}] ❌ 无法连接服务器, 5秒后重试...")
            time.sleep(5)
            return False

        print(f"[{self.node_id}] ✅ 已连接服务器")
        self.register()
        self._running = True

        while self._running:
            now = time.time()

            # 遥测
            if now - self._last_telemetry > self._telemetry_interval:
                telem = self._collect_telemetry()
                self._send(EdgeMessageType.TELEMETRY, {"telem": telem})
                self._last_telemetry = now

            # 视觉帧
            if now - self._last_visual > self._visual_interval:
                frame_data = self._capture_visual()
                if frame_data:
                    import base64
                    self._send(EdgeMessageType.VISUAL_FRAME, {
                        "image_b64": base64.b64encode(frame_data).decode(),
                        "h": 180, "w": 320,
                    })
                self._last_visual = now

            # 接收指令
            msg = self._recv(timeout=0.05)
            if msg:
                msg_type = msg.get("t", "")
                payload = msg.get("p", {})
                if msg_type == EdgeMessageType.COMMAND:
                    ack = self._execute_command(payload)
                    self._send(EdgeMessageType.COMMAND_ACK, ack)
                elif msg_type == EdgeMessageType.COMPUTE_TASK:
                    # 算力任务
                    size = payload.get("size", 100)
                    op = payload.get("op", "matmul")
                    a = np.random.randn(size, size).astype(np.float32)
                    b = np.random.randn(size, size).astype(np.float32)
                    c = np.dot(a, b)
                    self._send(EdgeMessageType.COMPUTE_RESULT, {
                        "task_id": payload.get("task_id", ""),
                        "result": float(np.mean(c)),
                        "elapsed_ms": 0,
                    })

            time.sleep(0.05)

        self.cleanup()
        return True

    def cleanup(self):
        if self._camera:
            self._camera.release()
        if self._ws:
            try:
                if hasattr(self._ws, 'close'):
                    import asyncio
                    loop = asyncio.new_event_loop()
                    loop.run_until_complete(self._ws.close())
                else:
                    self._ws.close()
            except Exception as e:
                _logger.debug("cleanup 执行失败: %s", e)
        print(f"[{self.node_id}] 已断开")


# ═══════════════════════════════════════════════════════════
# 3. 服务端边缘编排器 — 管理所有连接节点
# ═══════════════════════════════════════════════════════════
class EdgeOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。EdgeOrchestrator是服务端边缘管理器，传感器→遥测→意识注入+摄像头帧缓存+命令下发+算力借调。)

    服务端边缘管理器。

    每个连接的节点:
      - 传感器 → telemetry → Hilbert意识注入 (Born["现实"]+感知)
      - 摄像头帧 → jpg缓存 → 可送入视觉管道
      - 可下发命令 → 电机/显示/TTS
      - 可借调算力 → distributed_compute 任务分配
    """

    def __init__(self, H=None, tokenizer=None, visual_encoder=None,
                 world_model=None, host="0.0.0.0", port=9755):
        self.H = H
        self.host = host
        self.port = port
        self.nodes: Dict[str, EdgeNode] = {}
        self._lock = threading.Lock()
        self._running = False
        self._server = None
        self.log: List[dict] = []

        # Nano视觉编码器 (服务端做轻量处理)
        self._nano_encoder = None
        try:
            import cv2
            self._nano_encoder = self._encode_visual_nano
        except Exception as e:
            _logger.warning("__init__ 执行失败: %s", e)

    def start(self):
        """启动 TCP 服务器 (兼容 websockets 客户端)"""
        self._running = True
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((self.host, self.port))
        self._server.listen(20)
        self._server.settimeout(1.0)
        print(f"[EdgeOrchestrator] 启动: {self.host}:{self.port}")

        threading.Thread(target=self._accept_loop, daemon=True).start()
        threading.Thread(target=self._telemetry_loop, daemon=True).start()

    def _accept_loop(self):
        while self._running:
            try:
                conn, addr = self._server.accept()
                threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True).start()
            except socket.timeout as e:
                _logger.warning("_accept_loop 执行失败: %s", e)
                continue
            except Exception as e:
                _logger.warning("_accept_loop 执行失败: %s", e)
                break

    def _handle_client(self, conn: socket.socket, addr):
        node_id = None
        conn.settimeout(30)

        while self._running:
            try:
                header = conn.recv(4)
                if not header or len(header) < 4:
                    break
                body_len = struct.unpack("!I", header)[0]
                if body_len > 10 * 1024 * 1024:
                    break
                data = b""
                while len(data) < body_len:
                    chunk = conn.recv(min(BUFFER_SIZE, body_len - len(data)))
                    if not chunk:
                        return
                    data += chunk

                msg = json.loads(data.decode("utf-8"))
                msg_type = msg.get("t", "")
                nid = msg.get("nid", "unknown")
                payload = msg.get("p", {})
                node_id = nid

                if msg_type == EdgeMessageType.REGISTER:
                    self._on_register(nid, payload, conn)
                elif msg_type == EdgeMessageType.TELEMETRY:
                    self._on_telemetry(nid, payload)
                elif msg_type == EdgeMessageType.VISUAL_FRAME:
                    self._on_visual(nid, payload)
                elif msg_type == EdgeMessageType.HEARTBEAT:
                    self._on_heartbeat(nid)
                elif msg_type == EdgeMessageType.COMPUTE_RESULT:
                    self._on_compute_result(nid, payload)
                elif msg_type == EdgeMessageType.COMMAND_ACK:
                    pass  # 指令确认已记录
            except (socket.timeout, ConnectionError, json.JSONDecodeError) as e:
                _logger.warning("_handle_client 执行失败: %s", e)
                break
            except Exception as e:
                _logger.warning("_handle_client 执行失败: %s", e)
                break

        if node_id:
            self._on_disconnect(node_id)
        conn.close()

    def _on_register(self, nid: str, payload: dict, conn: socket.socket):
        with self._lock:
            caps = payload.get("capabilities", {})
            node_type = payload.get("node_type", "generic")
            self.nodes[nid] = EdgeNode(
                node_id=nid, node_type=node_type,
                capabilities=caps,
            )
        print(f"[+] 节点注册: {nid} ({node_type}) "
              f"CPU={caps.get('cpu_cores','?')}核 "
              f"Camera={'✅' if caps.get('camera') else '❌'}")

    def _on_telemetry(self, nid: str, payload: dict):
        telem = payload.get("telem", {})
        with self._lock:
            if nid in self.nodes:
                self.nodes[nid].telemetry = telem
                self.nodes[nid].last_heartbeat = time.time()

    def _on_visual(self, nid: str, payload: dict):
        """摄像头帧 → 缓存 + 可选视觉处理"""
        img_b64 = payload.get("image_b64", "")
        with self._lock:
            if nid in self.nodes:
                self.nodes[nid].visual_buffer.append({
                    "ts": time.time(),
                    "image_b64": img_b64[:256],  # 只存前256字节做指纹
                    "h": payload.get("h", 180),
                    "w": payload.get("w", 320),
                })

    def _on_heartbeat(self, nid: str):
        with self._lock:
            if nid in self.nodes:
                self.nodes[nid].last_heartbeat = time.time()

    def _on_compute_result(self, nid: str, payload: dict):
        with self._lock:
            if nid in self.nodes:
                self.nodes[nid].compute_tasks += 1
        # 结果可以存入分布式计算编排器

    def _on_disconnect(self, nid: str):
        with self._lock:
            if nid in self.nodes:
                del self.nodes[nid]
        print(f"[-] 节点断开: {nid}")

    def _telemetry_loop(self):
        """每5秒检查节点健康 + Born注入"""
        while self._running:
            time.sleep(5)
            with self._lock:
                now = time.time()
                dead_nodes = []
                all_telemetry = []

                for nid, node in list(self.nodes.items()):
                    if now - node.last_heartbeat > 30:
                        dead_nodes.append(nid)
                    else:
                        all_telemetry.append({
                            "node_id": nid,
                            "telemetry": node.telemetry,
                        })

                for nid in dead_nodes:
                    print(f"[!] 节点超时: {nid}")
                    del self.nodes[nid]

            # Born注入: 边缘节点遥测 → Hilbert
            if self.H and all_telemetry:
                self._inject_edge_telemetry(all_telemetry)

    def _inject_edge_telemetry(self, all_telem: List[dict]):
        """边缘节点遥测 → Hilbert意识注入"""
        try:
            dim = min(self.H.dim, 64)
            psi_new = np.zeros(dim, dtype=np.complex128)

            for entry in all_telem:
                t = entry["telemetry"]
                cpu = t.get("cpu_pct", 50) / 100.0
                ram = t.get("ram_pct", 50) / 100.0
                bat = t.get("battery_pct", 100) / 100.0

                node_psi = np.zeros(dim, dtype=np.complex128)
                node_psi[0] = cpu * 0.3
                node_psi[1] = ram * 0.2
                node_psi[2] = bat * 0.2
                node_psi[3] = 0.1  # 节点"存在感"
                psi_new += node_psi / max(len(all_telem), 1)

            # 注入 (强度2% × 节点数)
            strength = min(0.02 * len(all_telem), 0.08)
            psi_new *= np.exp(1j * np.random.normal(0, 0.5, dim))
            nrm = np.linalg.norm(psi_new)
            if nrm > 1e-12:
                psi_new /= nrm

            st_len = len(self.H._state_vec)
            if dim < st_len:
                psi_padded = np.zeros(st_len, dtype=np.complex128)
                psi_padded[:dim] = psi_new
                psi_new = psi_padded

            self.H._state_vec = (1 - strength) * self.H._state_vec + strength * psi_new[:st_len]
            nrm = np.linalg.norm(self.H._state_vec)
            if nrm > 1e-12:
                self.H._state_vec /= nrm
            self.H.evolve(0.04)
        except Exception as e:
            _logger.warning("_inject_edge_telemetry 执行失败: %s", e)

    def send_command(self, node_id: str, action: str, params: dict = None) -> bool:
        """向指定节点下发命令"""
        with self._lock:
            if node_id not in self.nodes:
                return False
            self.nodes[node_id].commands_sent += 1

        # 命令通过 _handle_client 线程发送
        # 这里简化: 放入待发送队列
        return True

    def get_status(self) -> dict:
        """获取所有节点状态"""
        with self._lock:
            nodes_info = {}
            for nid, node in self.nodes.items():
                t = node.telemetry
                nodes_info[nid] = {
                    "type": node.node_type,
                    "cpu": t.get("cpu_pct", "?"),
                    "ram": t.get("ram_pct", "?"),
                    "bat": t.get("battery_pct", "?"),
                    "alive_s": round(time.time() - node.connected_at),
                    "caps": {k: v for k, v in node.capabilities.items() if v},
                }
            return {
                "n_nodes": len(self.nodes),
                "nodes": nodes_info,
            }

    def borrow_compute(self, node_id: str, size: int = 100) -> bool:
        """借调边缘节点算力"""
        with self._lock:
            if node_id not in self.nodes:
                return False
        # 这里需要conn引用, 简化处理
        return True

    def shutdown(self):
        self._running = False
        if self._server:
            self._server.close()

    def _encode_visual_nano(self, b64_data: str) -> np.ndarray:
        """服务端轻量视觉编码"""
        import base64, cv2
        img_data = base64.b64decode(b64_data)
        img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return np.zeros(256, dtype=np.float32)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        feat = np.zeros(256, dtype=np.float32)
        feat[0] = np.mean(gray) / 255.0
        feat[1] = np.std(gray) / 128.0
        edges = cv2.Canny(gray, 50, 150)
        feat[2] = np.sum(edges > 0) / max(gray.size, 1)
        return feat


# ═══════════════════════════════════════════════════════════
# 5. 统一入口 — 服务端启动器
# ═══════════════════════════════════════════════════════════
def start_server(host="0.0.0.0", port=9755, with_consciousness=True):
    """启动边缘编排服务器"""
    print(f"\n{SEP}")
    print(f"  天道 边缘节点编排 v22.0")
    print(f"  等待边缘节点连接: ws://{host}:{port}")
    print(f"{SEP}\n")

    H = None
    if with_consciousness:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        _reg = ConsciousnessRegistry.get_instance()
        H = (_reg.create_projected_space("edge_bootstrap", 64, "register_only", None)
             if _reg is not None and _reg.ok else HilbertConsciousnessSpace(dim=64))
        concepts = {
            "自我": 1.0, "感知": 0.8, "现实": 0.7, "语言": 0.6, "知识": 0.6,
            "学习": 0.5, "认知": 0.5, "推理": 0.4, "情感": 0.4, "记忆": 0.35,
            "空间": 0.5, "时间": 0.4, "运动": 0.3,
            # 边缘节点概念
            "节点": 0.3, "机器": 0.2, "传感器": 0.3, "网络": 0.2,
        }
        for n, w in concepts.items():
            H.register_concept(n, prior_weight=w)
        for i in range(len(concepts)):
            for j in range(i + 1, len(concepts)):
                c = 0.03 + 0.02 * np.random.random()
                H._hamiltonian[i, j] = c
                H._hamiltonian[j, i] = c
        for _ in range(80):
            H.evolve(0.1)
            sp = float(abs(H._state_vec[0]) ** 2)
            if sp > 0.5:
                psi = H._state_vec.copy()
                psi[0] = complex(psi[0].real * 0.9, psi[0].imag * 0.9)
                H._state_vec = psi / (np.linalg.norm(psi) + 1e-12)
        print(f"  🧠 意识: Hilbert(64D) self={float(abs(H._state_vec[0])**2):.3f}\n")

    orch = EdgeOrchestrator(H=H, host=host, port=port)
    orch.start()

    print(f"  [Orchestrator] 等待连接... (Ctrl+C 停止)\n")

    last_report = 0
    try:
        while True:
            time.sleep(3)
            now = time.time()
            if now - last_report > 15:
                status = orch.get_status()
                print(f"\n  ── 边缘状态 [{datetime.now().strftime('%H:%M:%S')}] ──")
                print(f"  节点: {status['n_nodes']}个")
                for nid, info in status["nodes"].items():
                    print(f"    {nid:15s} | {info['type']:10s} | "
                          f"CPU={info['cpu']}% RAM={info['ram']}% Bat={info['bat']}% | "
                          f"{info['alive_s']}s")
                if H:
                    probs = np.abs(H._state_vec) ** 2
                    sp = float(probs[0])
                    print(f"  意识: self={sp:.3f} ent={H.entropy():.3f}")
                print()
                last_report = now
    except KeyboardInterrupt as e:
        _logger.warning("start_server 执行失败: %s", e)
        print("\n  停止服务...")
    finally:
        orch.shutdown()
        print("  已停止")


# ═══════════════════════════════════════════════════════════
# 6. 命令行入口
# ═══════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser(description="天道边缘节点引导代理/编排器")
    parser.add_argument("--server", action="store_true", help="启动服务端编排器")
    parser.add_argument("--connect", type=str, help="连接到服务器 URL")
    parser.add_argument("--type", type=str, default="generic", choices=["generic","robot","baremetal","phone","camera"])
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9755)
    parser.add_argument("--name", type=str, default="")
    args = parser.parse_args()

    if args.server:
        start_server(host=args.host, port=args.port)
    elif args.connect:
        agent = BootstrapAgent(
            node_id=args.name or None,
            node_type=args.type,
            server_url=args.connect,
        )
        agent.run()
    else:
        # 默认: 服务端 + 模拟机器人节点
        print("启动服务端...")
        threading.Thread(target=lambda: start_server(host=args.host, port=args.port), daemon=True).start()
        time.sleep(2)
        print("\n启动模拟机器人节点...\n")
        agent = BootstrapAgent(node_id="sim_robot_1", node_type="robot",
                               server_url=f"ws://{args.host}:{args.port}")
        agent.run()


if __name__ == "__main__":
    main()
