# -*- coding: utf-8 -*-
"""
系统间通讯帧投递 — 真实传输通道（L3 传输层，本地回环 TCP）

P144 断链修复：补齐「投递」一段。FrameCodec 负责把帧编成字节，但字节往哪送、
怎么收、收上来怎么分给业务，此前没有。本模块用本地回环 TCP（127.0.0.1）
打通真实往返闭环：

    构造(Frame) -> 编码(FrameCodec.encode) -> 投递(sendall over TCP)
      -> 接收(recv 线程) -> 流分帧(StreamFramer) -> 解析(FrameCodec.decode)
      -> 按 frame_type 分发到已注册 handler（消费回调）

一个 TcpFrameNode 可同时当：
  - 服务端：start_server() 监听，accept 对端连接
  - 客户端：connect() 主动连到对端
便于在同一进程内构造「发送方节点 <-> 接收方节点」回环验证，也便于跨进程部署。

配置化（P363）：默认 host/port/max_frame_size 通过 config_router 读
"inter_system_frame" 配置段（可选；缺失则用内置默认，L8 降级），不在代码里
硬编码传输参数。本传输为无状态 socket 通道，帧为内存/在线瞬时数据、不落盘，
故无数据路径；若消费方需把帧录制到磁盘，必须经 path_canon.canonicalize()。

复用既有协商类（不重写）：
  - build_task_frame()/parse_task_frame() 直接以 TaskRequest 的 asdict() 作为帧载荷，
    把「协商 assigned_instance」与「真实把任务帧投递给该实例」接起来。
"""
from __future__ import annotations

import logging
import socket
import threading
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from .frame import (
    Frame,
    FrameCodec,
    FrameDecodeError,
    FrameType,
    StreamFramer,
)

logger = logging.getLogger(__name__)

Addr = Tuple[str, int]

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 0  # 0 = 让 OS 分配空闲端口
_RECV_CHUNK = 65536


class TcpFrameNode:
    """基于本地回环 TCP 的帧投递节点（可兼作服务端与客户端）。

    生命周期：
        node = TcpFrameNode(node_id="worker-1")
        node.register_handler(FrameType.TASK_DELIVERY, on_task)
        port = node.start_server()      # 或对端 connect(host, port)
        ...
        node.send_frame(frame)          # 把帧投递给已连接对端
        ...
        node.stop()
    """

    def __init__(self,
                 node_id: str,
                 host: str = _DEFAULT_HOST,
                 port: int = _DEFAULT_PORT,
                 max_frame_size: int = 16 * 1024 * 1024):
        self.node_id = node_id

        # 配置化：走 config_router（P363），缺失则降级为内置默认
        cfg: Dict[str, Any] = {}
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            cfg = load_yaml_config("inter_system_frame", required=False) or {}
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("[FrameTransport] 配置读取失败(用默认): %s", e)
        self.host = cfg.get("host", host)
        self.port = int(cfg.get("port", port))
        self.max_frame_size = int(cfg.get("max_frame_size", max_frame_size))

        self._handlers: Dict[FrameType, Callable[[Frame], None]] = {}
        self._default_handler: Optional[Callable[[Frame], None]] = None

        self._conns: Dict[Addr, socket.socket] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()

        self._server_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._recv_threads: List[threading.Thread] = []
        self.bound_port: Optional[int] = None

    # ── 注册消费回调 ──────────────────────────────────────────
    def register_handler(self, frame_type: FrameType,
                         callback: Callable[[Frame], None]) -> None:
        """注册某类帧的消费回调；收到该类帧时在接收线程内回调。"""
        self._handlers[frame_type] = callback

    def set_default_handler(self,
                            callback: Optional[Callable[[Frame], None]]) -> None:
        """注册未匹配到具体类型时的兜底回调（None 表示丢弃）。"""
        self._default_handler = callback

    # ── 服务端 ───────────────────────────────────────────────
    def start_server(self, host: Optional[str] = None,
                     port: Optional[int] = None) -> int:
        """启动监听；返回实际绑定端口（port=0 时由 OS 分配）。"""
        host = host or self.host
        port = self.port if port is None else port
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen(8)
        s.settimeout(0.5)
        self._server_sock = s
        self.bound_port = s.getsockname()[1]
        self._accept_thread = threading.Thread(
            target=self._accept_loop, daemon=True,
            name=f"frame-accept-{self.node_id}")
        self._accept_thread.start()
        logger.info("[FrameTransport] %s 监听 %s:%d",
                    self.node_id, host, self.bound_port)
        return self.bound_port

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, addr = self._server_sock.accept()  # type: ignore[union-attr]
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.5)
            with self._lock:
                self._conns[addr] = conn
            self._spawn_recv(conn, addr)
            logger.debug("[FrameTransport] %s 接受连接 %s", self.node_id, addr)

    # ── 客户端 ───────────────────────────────────────────────
    def connect(self, host: str, port: float) -> bool:
        """主动连接到对端节点。成功后即可用 send_frame 投递。"""
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5.0)
        try:
            s.connect((host, int(port)))
        except OSError as e:
            s.close()
            logger.warning("[FrameTransport] %s 连接 %s:%d 失败: %s",
                           self.node_id, host, int(port), e)
            return False
        s.settimeout(0.5)
        addr: Addr = s.getpeername()
        with self._lock:
            self._conns[addr] = s
        self._spawn_recv(s, addr)
        logger.info("[FrameTransport] %s 已连接 %s:%d", self.node_id, host, int(port))
        return True

    # ── 接收 ─────────────────────────────────────────────────
    def _spawn_recv(self, conn: socket.socket, addr: Addr) -> None:
        t = threading.Thread(
            target=self._recv_loop, args=(conn, addr), daemon=True,
            name=f"frame-recv-{self.node_id}-{addr[1]}")
        t.start()
        self._recv_threads.append(t)

    def _recv_loop(self, conn: socket.socket, addr: Addr) -> None:
        framer = StreamFramer(self.max_frame_size)
        while not self._stop.is_set():
            try:
                data = conn.recv(_RECV_CHUNK)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break  # 对端关闭
            try:
                frames = framer.feed(data)
            except FrameDecodeError as e:
                logger.warning("[FrameTransport] %s 字节流失步，断开 %s: %s",
                               self.node_id, addr, e)
                break
            for frame in frames:
                self._dispatch(frame, addr)
        try:
            conn.close()
        except OSError as e:
            logger.debug("_recv_loop 操作失败: %s", e)
        with self._lock:
            self._conns.pop(addr, None)

    def _dispatch(self, frame: Frame, addr: Addr) -> None:
        handler = self._handlers.get(frame.frame_type) or self._default_handler
        if handler is None:
            logger.debug("[FrameTransport] %s 丢弃未注册类型帧 %s",
                         self.node_id, frame.frame_type)
            return
        try:
            handler(frame)
        except Exception:  # noqa: BLE001 — 单个 handler 异常不拖垮接收线程
            logger.exception("[FrameTransport] %s 处理帧 %s 异常",
                             self.node_id, frame.frame_id)

    # ── 投递 ─────────────────────────────────────────────────
    def send_frame(self, frame: Frame, peer_addr: Optional[Addr] = None) -> bool:
        """编码并投递一帧。

        Args:
            frame: 待投递帧
            peer_addr: 指定对端连接；None 时若仅有一条连接则发它，多条则广播给所有。
        """
        try:
            data = FrameCodec.encode(frame)
        except FrameDecodeError as e:
            logger.warning("[FrameTransport] %s 编码帧失败: %s", self.node_id, e)
            return False
        with self._lock:
            if peer_addr is not None and peer_addr in self._conns:
                targets = [self._conns[peer_addr]]
            elif self._conns:
                targets = list(self._conns.values())
            else:
                logger.warning("[FrameTransport] %s 无可用连接，投递失败", self.node_id)
                return False
            ok = True
            for s in targets:
                try:
                    s.sendall(data)
                except OSError as e:
                    logger.debug("[FrameTransport] %s sendall 失败: %s",
                                 self.node_id, e)
                    ok = False
        return ok

    def connection_count(self) -> int:
        with self._lock:
            return len(self._conns)

    # ── 停止 ─────────────────────────────────────────────────
    def stop(self) -> None:
        """停止节点：停 accept、关连接、收线程。"""
        self._stop.set()
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
        for s in conns:
            try:
                s.close()
            except OSError as e:
                logger.debug("stop 操作失败: %s", e)
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError as e:
                logger.debug("stop 操作失败: %s", e)
        for t in self._recv_threads:
            t.join(timeout=2)
        logger.info("[FrameTransport] %s 已停止", self.node_id)


# ── 复用既有协商类：TaskRequest <-> Frame 桥接 ──────────────────

def build_task_frame(task: Any, destination: str, source: str) -> Frame:
    """把 TaskRequest 包成 TASK_DELIVERY 帧（载荷 = asdict(task) 的 JSON 安全版）。

    复用 negotiation.TaskRequest，不重写其字段；把不可 JSON 序列化的枚举
    （如 status）转成其线协议数值，接收侧 parse_task_frame 再还原为枚举。
    """
    data = asdict(task)
    st = data.get("status")
    if hasattr(st, "value"):  # Enum -> 线协议字符串
        data["status"] = st.value
    return Frame(
        frame_type=FrameType.TASK_DELIVERY,
        source=source,
        destination=destination,
        payload=data,
    )


def parse_task_frame(frame: Frame) -> Any:
    """把 TASK_DELIVERY 帧解析回 TaskRequest。

    仅取 TaskRequest 已声明字段，多余字段忽略；status 字符串还原为枚举。
    """
    from .negotiation import TaskRequest, TaskStatus

    data = dict(frame.payload or {})
    st = data.get("status")
    try:
        data["status"] = TaskStatus(st) if isinstance(st, str) else TaskStatus.PENDING
    except ValueError:
        data["status"] = TaskStatus.PENDING
    fields = TaskRequest.__dataclass_fields__  # type: ignore[attr-defined]
    return TaskRequest(**{k: v for k, v in data.items() if k in fields})


__all__ = [
    "TcpFrameNode",
    "build_task_frame",
    "parse_task_frame",
]
