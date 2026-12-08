# -*- coding: utf-8 -*-
"""
系统间通讯帧投递 — 帧结构 / 编解码 / 流分帧（L2 数据层）

P144 断链修复：此前 inter_system_communication 只导出协商/发现/执行类，
跨线报文是无结构的一次性 JSON（UDP 广播），没有「帧」抽象：
  - 无固定帧头（魔数/版本/类型/编号/源/目的/时间戳/长度/校验）
  - 无长度分帧（TCP 是字节流，接收方无法从字节流里切出帧边界）
  - 无校验（不知道收到的帧是否完整、是否被截断或损坏）
本模块补齐 L2 数据层：Frame（帧结构）+ FrameCodec（帧<->字节）+ StreamFramer（字节流->完整帧）。

线上帧格式（小端，定长头 + 变长载荷；头总长 HEADER_SIZE=104 字节）：

  偏移   字段           长度    说明
  ----  --------------  -----  -----------------------------------------------
   0    magic           4B     固定 b"TDFM"（Tiandao Frame Magic），字节同步
   4    version         1B     协议版本，当前 0x01
   5    frame_type      1B     帧类型码（见 FrameType 枚举数值）
   6    flags           2B     位域：bit0=expects_ack, bit1=reliable, bit2=reply
   8    frame_id        16B    帧唯一编号（UUID4 hex 前 16 字节，定长）
  24    source          32B    源实例/Agent ID（ASCII，右侧 NUL 填充）
  56    destination     32B    目的实例/Agent ID（ASCII，右侧 NUL 填充；全 0=广播）
  88    timestamp       8B     发送时间戳（double，unix 秒，小端）
  96    payload_len     4B     载荷字节长度（uint32，小端）——长度分帧关键
 100    checksum        4B     载荷 CRC32（uint32，小端），仅校验载荷不校验头
 104    payload         变长    UTF-8 JSON 载荷（字典），长度 == payload_len

设计要点：
  1. 长度前缀分帧：接收方先读 104 字节头拿到 payload_len，再读 payload_len 字节即得一帧，
     天然处理 TCP 粘包/半包（一次 recv 可能含多帧，也可能只含半帧）。
  2. CRC32 校验载荷：损坏帧被丢弃而不是污染上层。
  3. 载荷为 JSON 字典：可直接承载 SystemCapability.to_dict()、dataclasses.asdict(TaskRequest)、
     AgentMessage.serialize() 等既有结构，复用现有协商类而不重写它们。
  4. 纯标准库（struct/zlib/json/uuid），零新增依赖。
"""
from __future__ import annotations

import json
import struct
import time
import uuid
import zlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class FrameDecodeError(Exception):
    """帧解码/校验失败（坏魔数、截断、校验和不符、长度非法）。"""


class FrameType(Enum):
    """帧类型码（与线上 frame_type 字节一一对应）。

    取值即线协议数值，新增类型只能追加、不得改已有数值（向后兼容）。
    """
    HEARTBEAT = 1      # 心跳
    CAPABILITY = 2     # 能力声明/心跳负载（复用 SystemCapability.to_dict()）
    TASK_DELIVERY = 3  # 协商后把任务投递给被分配实例（复用 asdict(TaskRequest)）
    TASK_RESULT = 4    # 任务执行结果回传
    AGENT_MSG = 5      # Agent 间消息（复用 AgentMessage.serialize()）
    DISCOVERY = 6      # 服务发现查询/应答
    RAW = 255          # 未知/透传


# flags 位定义
FLAG_EXPECTS_ACK = 0x0001
FLAG_RELIABLE = 0x0002
FLAG_REPLY = 0x0004

# 定长头结构：<4sBBH16s32s32sdII
HEADER_STRUCT = struct.Struct("<4sBBH16s32s32sdII")
HEADER_SIZE = HEADER_STRUCT.size  # == 104
MAGIC = b"TDFM"
VERSION = 0x01

# 防御性上限：单帧载荷最大 16 MiB（防止超长 payload_len 把内存吃掉，对齐规则W）
_MAX_PAYLOAD = 16 * 1024 * 1024

_FIXED16 = 16
_FIXED32 = 32


def _pack_fixed(text: str, size: int) -> bytes:
    """把字符串压成定长 ASCII 字段（右侧 NUL 填充）。"""
    raw = (text or "").encode("ascii", errors="replace")[:size]
    return raw + b"\x00" * (size - len(raw))


def _unpack_fixed(raw: bytes) -> str:
    """从定长 NUL 填充字段还原字符串。"""
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")


@dataclass
class Frame:
    """系统间通讯帧（内存表示；线上字节形态见模块 docstring）。

    Attributes:
        frame_type: 帧类型（决定接收方分发到哪个 handler）
        source: 源实例/Agent ID
        destination: 目的实例/Agent ID（"" 或全 0 表示广播）
        payload: 载荷字典（JSON 可序列化；复用既有 to_dict/asdict/serialize 产物）
        frame_id: 帧唯一编号（默认 uuid4 hex 前 16 字节）
        timestamp: 发送时间戳（默认 time.time()）
        flags: 位域标志（FLAG_*）
        version: 协议版本（默认 0x01）
    """
    frame_type: FrameType
    source: str
    destination: str
    payload: Dict[str, Any] = field(default_factory=dict)
    frame_id: str = field(default_factory=lambda: uuid.uuid4().hex[:_FIXED16])
    timestamp: float = field(default_factory=time.time)
    flags: int = 0
    version: int = VERSION


class FrameCodec:
    """帧 <-> 字节 编解码器（无状态，纯函数式）。"""

    @staticmethod
    def encode(frame: Frame) -> bytes:
        """把 Frame 编码为线上字节（定长头 + 载荷）。

        Raises:
            FrameDecodeError: 载荷过大
        """
        payload_bytes = json.dumps(frame.payload, ensure_ascii=False).encode("utf-8")
        if len(payload_bytes) > _MAX_PAYLOAD:
            raise FrameDecodeError(
                f"载荷过大: {len(payload_bytes)} > {_MAX_PAYLOAD}")
        checksum = zlib.crc32(payload_bytes) & 0xFFFFFFFF
        header = HEADER_STRUCT.pack(
            MAGIC,
            frame.version & 0xFF,
            frame.frame_type.value & 0xFF,
            frame.flags & 0xFFFF,
            _pack_fixed(frame.frame_id, _FIXED16),
            _pack_fixed(frame.source, _FIXED32),
            _pack_fixed(frame.destination, _FIXED32),
            float(frame.timestamp),
            len(payload_bytes),
            checksum,
        )
        return header + payload_bytes

    @staticmethod
    def decode(data: bytes) -> Frame:
        """从「恰好一帧」的字节解码出 Frame。

        Raises:
            FrameDecodeError: 头部不完整/魔数错/载荷截断/校验和不符
        """
        if len(data) < HEADER_SIZE:
            raise FrameDecodeError(f"头部不完整: {len(data)} < {HEADER_SIZE}")
        (magic, version, ftype, flags, fid, src, dst,
         ts, plen, cksum) = HEADER_STRUCT.unpack(data[:HEADER_SIZE])
        if magic != MAGIC:
            raise FrameDecodeError(f"魔数错误: {magic!r} != {MAGIC!r}")
        if plen > _MAX_PAYLOAD:
            raise FrameDecodeError(f"载荷长度非法: {plen}")
        if len(data) < HEADER_SIZE + plen:
            raise FrameDecodeError(
                f"载荷截断: 需 {HEADER_SIZE + plen} 实得 {len(data)}")
        payload_bytes = data[HEADER_SIZE:HEADER_SIZE + plen]
        if (zlib.crc32(payload_bytes) & 0xFFFFFFFF) != cksum:
            raise FrameDecodeError("CRC32 校验和不符")
        payload = json.loads(payload_bytes.decode("utf-8")) if plen > 0 else {}
        try:
            ftype_enum = FrameType(ftype)
        except ValueError:
            ftype_enum = FrameType.RAW
        return Frame(
            frame_type=ftype_enum,
            source=_unpack_fixed(src),
            destination=_unpack_fixed(dst),
            payload=payload,
            frame_id=_unpack_fixed(fid),
            timestamp=ts,
            flags=flags,
            version=version,
        )


class StreamFramer:
    """字节流分帧器：把 TCP 等字节流切成一个个完整 Frame。

    用法（接收侧）：
        framer = StreamFramer()
        for chunk in socket.recv(...):
            for frame in framer.feed(chunk):
                handle(frame)

    feed() 自动处理：半包（攒够再切）、粘包（一次给多帧，逐帧切）、
    损坏帧（丢弃该帧，不污染后续字节流）。
    """

    def __init__(self, max_payload: int = _MAX_PAYLOAD):
        self._buf = bytearray()
        self._max = max_payload

    def feed(self, data: bytes) -> List[Frame]:
        """喂入一段字节，返回当前能完整切出的所有 Frame。"""
        if data:
            self._buf.extend(data)
        frames: List[Frame] = []
        while True:
            if len(self._buf) < HEADER_SIZE:
                break  # 头都没收全，继续等
            # 偏移 96 处即 payload_len（uint32 小端），无需解整头即可预判长度
            plen = struct.unpack_from("<I", self._buf, 96)[0]
            if plen > self._max:
                # 长度非法 => 字节流已失步，抛出由上层重置连接
                raise FrameDecodeError(f"载荷长度超过上限: {plen} > {self._max}")
            total = HEADER_SIZE + plen
            if len(self._buf) < total:
                break  # 半帧，继续等
            chunk = bytes(self._buf[:total])
            del self._buf[:total]
            try:
                frames.append(FrameCodec.decode(chunk))
            except FrameDecodeError:
                # 单帧损坏：丢弃，继续处理缓冲里后续帧（不毒化整条流）
                continue
        return frames

    def __len__(self) -> int:
        return len(self._buf)


__all__ = [
    "Frame", "FrameType", "FrameCodec", "StreamFramer", "FrameDecodeError",
    "HEADER_SIZE", "MAGIC", "VERSION",
    "FLAG_EXPECTS_ACK", "FLAG_RELIABLE", "FLAG_REPLY",
]
