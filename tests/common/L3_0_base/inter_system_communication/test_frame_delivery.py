# -*- coding: utf-8 -*-
"""P144 系统间通讯帧投递断链修复 — 闭环回归测试。

证明 L2 数据层(帧结构/编解码/流分帧) 与 L3 传输层(本地回环 TCP) 打通：
    帧构造 -> 编码 -> TCP 投递 -> 接收流分帧 -> 解析 -> 回调消费
既验证单元行为(编解码往返、粘包/半包)，也验证真实 socket 往返。
"""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

from common.L3_0_base.inter_system_communication import (  # noqa: E402
    Frame, FrameType, FrameCodec, StreamFramer, FrameDecodeError,
    TcpFrameNode, build_task_frame, parse_task_frame, TaskRequest,
)


class TestFrameCodec(unittest.TestCase):
    def test_roundtrip(self):
        payload = {"task_id": "abc", "n": 3, "data": "天道"}
        f = Frame(frame_type=FrameType.TASK_DELIVERY, source="a",
                  destination="b", payload=payload)
        raw = FrameCodec.encode(f)
        self.assertEqual(raw[:4], b"TDFM")
        g = FrameCodec.decode(raw)
        self.assertEqual(g.frame_type, FrameType.TASK_DELIVERY)
        self.assertEqual(g.source, "a")
        self.assertEqual(g.destination, "b")
        self.assertEqual(g.payload, payload)
        self.assertEqual(g.frame_id, f.frame_id)

    def test_corrupt_rejected(self):
        f = Frame(frame_type=FrameType.AGENT_MSG, source="a", destination="b",
                  payload={"x": 1})
        raw = bytearray(FrameCodec.encode(f))
        raw[-1] ^= 0xFF
        with self.assertRaises(FrameDecodeError):
            FrameCodec.decode(bytes(raw))


class TestStreamFramer(unittest.TestCase):
    def test_coalesced_and_split(self):
        frames = [Frame(frame_type=FrameType.AGENT_MSG, source=f"s{i}",
                        destination="w", payload={"i": i}) for i in range(5)]
        blobs = [FrameCodec.encode(f) for f in frames]

        # 粘包：一次拼接喂入
        out = StreamFramer().feed(b"".join(blobs))
        self.assertEqual([g.payload["i"] for g in out], [0, 1, 2, 3, 4])

        # 半包：逐字节喂入
        framer = StreamFramer()
        got = []
        for byte in blobs[0]:
            got.extend(framer.feed(bytes([byte])))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].payload["i"], 0)


class TestTcpLoopback(unittest.TestCase):
    N = 10

    def test_frame_roundtrip_over_tcp(self):
        received = []
        replies = []
        lock = __import__("threading").Lock()

        def on_task(frame):
            task = parse_task_frame(frame)
            with lock:
                received.append((frame, task))
            ack = Frame(frame_type=FrameType.TASK_RESULT, source="worker",
                        destination=frame.source,
                        payload={"task_id": task.task_id, "echo": task.payload["seq"]})
            worker.send_frame(ack, peer_addr=list(worker._conns.keys())[0])

        def on_reply(frame):
            with lock:
                replies.append(frame)

        worker = TcpFrameNode(node_id="worker")
        worker.register_handler(FrameType.TASK_DELIVERY, on_task)
        port = worker.start_server()

        initiator = TcpFrameNode(node_id="initiator")
        initiator.register_handler(FrameType.TASK_RESULT, on_reply)
        self.assertTrue(initiator.connect("127.0.0.1", port))
        time.sleep(0.3)
        self.assertEqual(worker.connection_count(), 1)

        sent = []
        for i in range(self.N):
            t = TaskRequest(task_type="vision", description=f"任务{i}",
                            payload={"seq": i})
            sent.append(t)
            self.assertTrue(initiator.send_frame(build_task_frame(t, "worker", "initiator")))

        deadline = time.time() + 10.0
        while time.time() < deadline:
            with lock:
                if len(received) >= self.N and len(replies) >= self.N:
                    break
            time.sleep(0.05)

        with lock:
            self.assertEqual(len(received), self.N, "接收帧数不足")
            self.assertEqual(len(replies), self.N, "回执帧数不足")
            ordered = sorted(received, key=lambda x: x[1].payload["seq"])
            for s, (frame, task) in zip(sent, ordered):
                self.assertEqual(task.task_id, s.task_id)
                self.assertEqual(task.task_type, s.task_type)
                self.assertEqual(task.payload["seq"], s.payload["seq"])
                self.assertEqual(frame.source, "initiator")
                self.assertEqual(frame.destination, "worker")
            echoes = sorted(r.payload["echo"] for r in replies)
            self.assertEqual(echoes, list(range(self.N)))

        worker.stop()
        initiator.stop()


if __name__ == "__main__":
    unittest.main()
