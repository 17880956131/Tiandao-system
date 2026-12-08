# -*- coding: utf-8 -*-
"""
传感器池 → 训练循环 桥接层（Phase 6.6 物理数据闭环）

接通断点：UnifiedSensorPool（有数据）→ 本桥接 → UnifiedPipelineEngine.train()（有训练能力）
链路：物理世界(真实硬件/模拟环境) → 传感器池 → 预处理 → SensorDataBridge → 训练批次 → 训练循环

组件:
  MockSensorSource   — 模拟数据源（规则生成 camera/audio/touch 帧, 明确 simulated 标注）
  SensorDataBridge   — 池子批量取帧 → 组装训练批次 (vision/audio/touch/text 多模态字典)

硬约束:
  - L8  动态激活 + 优雅降级: 各组件激活失败 log warning + skip, 不 crash
  - L12 子模块端到端参与: 池子→预处理→桥接→训练循环全链路可跑通
  - L13 所有模块激活, 失败记录原因: get_activation_report() 输出成功/失败/原因
  - L23 数据治理: 批次可选缓存到 data/training_cache/, 离线可回放
  - 用户硬约束: 真实数据优先; 模拟数据明确标注 (simulated=true), 不静默混合

用法:

  from common.L4_0_engines.hardware.sensors.sensor.training_bridge import SensorDataBridge

  bridge = SensorDataBridge()
  bridge.push_mock_batch(seed=42)          # 注入模拟帧到池子 (simulated 标注)
  batch = bridge.collect_batch()           # 从池子组装训练批次
  result = engine.train(batch, optimizer)  # UnifiedPipelineEngine 消费批次
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import time
import os
import threading
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
    UnifiedSensorPool,
    SensorType,
)

_l = logging.getLogger("SensorTrainingBridge")
logger = _l

# ═══════════════════════════════════════════════════════════
# 常量：topic → 模态键 映射（与训练批次键对齐）
# ═══════════════════════════════════════════════════════════

TOPIC_TO_MODALITY: Dict[str, str] = {
    "camera/rgb": "vision",
    "camera/depth": "vision",
    "audio/raw": "audio",
    "audio/mfcc": "audio",
    "touch/pressure": "touch",
    "touch/coord": "touch",
    "text/input": "text",
    "imu/accel": "imu",
    "imu/gyro": "imu",
    "screen/capture": "vision",
    "ocr/result": "text",
}

# [P0-4] 多摄像头语义 topic → 独立批次键（与主 vision 并列, 保留每路来源）
CAMERA_SEMANTIC_KEYS: Dict[str, str] = {
    "camera/screen": "vision_screen",    # 屏幕学习路
    "camera/space": "vision_space",      # 物理空间探测路
    "camera/builtin": "vision_builtin",  # 笔记本自带路
}

# 训练批次标准模态键（UnifiedPipelineEngine 消费）
MODALITY_KEYS = ("vision", "audio", "touch", "text", "imu")


# ═══════════════════════════════════════════════════════════
# 1. MockSensorSource — 模拟数据源（明确 simulated 标注）
# ═══════════════════════════════════════════════════════════

class MockSensorSource:
    """模拟数据源 — 规则生成 camera/audio/touch 帧并注入传感器池

    明确标注: 所有 push 的帧 metadata 含 source="mock" + simulated=true,
    与真实数据不静默混合（用户硬约束）。

    用途: 真实硬件不可用时（L8 降级路径）提供可训练数据，
    也可用于验证链路端到端（无需任何硬件依赖）。
    """

    _instances: Dict[str, "MockSensorSource"] = {}
    _lock = threading.RLock()

    def __init__(self, pool: Optional[UnifiedSensorPool] = None, seed: int = 0):
        self.pool = pool if pool is not None else UnifiedSensorPool.get_instance()
        self.seed = seed
        self._rng = np.random.RandomState(seed)
        self._frame_count = 0
        self._last_error: Optional[str] = None

    @classmethod
    def get_instance(cls, seed: int = 0) -> "MockSensorSource":
        key = f"seed_{seed}"
        with cls._lock:
            if key not in cls._instances:
                cls._instances[key] = cls(seed=seed)
            return cls._instances[key]

    # ── 帧生成 ──

    def _gen_camera_frame(self, height: int = 64, width: int = 64) -> np.ndarray:
        """规则合成图像帧: 正弦纹理 + 噪声, uint8 HWC"""
        yy, xx = np.mgrid[0:height, 0:width]
        phase = self._rng.uniform(0, np.pi)
        freq = self._rng.uniform(2, 6)
        base = 128 + 80 * np.sin(freq * xx / width + phase) * np.cos(freq * yy / height)
        r = np.clip(base + self._rng.normal(0, 12, (height, width)), 0, 255)
        g = np.clip(160 + 40 * np.cos(yy / height * np.pi) + self._rng.normal(0, 12, (height, width)), 0, 255)
        b = np.clip(255 - r, 0, 255)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)

    def _gen_audio_frame(self, n_samples: int = 1600) -> np.ndarray:
        """规则合成音频: 混合正弦 + 噪声, float32 16kHz 片段"""
        t = np.arange(n_samples) / 16000.0
        f1 = self._rng.uniform(200, 800)
        f2 = self._rng.uniform(1000, 3000)
        wave = 0.6 * np.sin(2 * np.pi * f1 * t) + 0.3 * np.sin(2 * np.pi * f2 * t)
        wave += self._rng.normal(0, 0.05, n_samples)
        return wave.astype(np.float32)

    def _gen_touch_frame(self, dim: int = 8) -> np.ndarray:
        """规则合成触觉压力: 高斯斑块 + 噪声, float32"""
        base = self._rng.uniform(0, 0.3, dim)
        idx = self._rng.randint(0, dim)
        base[idx] = self._rng.uniform(0.6, 1.0)
        base += self._rng.normal(0, 0.02, dim)
        return np.clip(base, 0, 1).astype(np.float32)

    def _gen_text(self) -> str:
        """规则合成文本输入（从内置词表抽样）"""
        vocab = ["苹果", "香蕉", "西瓜", "橘子", "你好", "世界", "学习", "感知",
                 "温度", "压力", "光线", "声音", "运动", "静止", "靠近", "远离"]
        n = int(self._rng.randint(1, 4))
        return " ".join(self._rng.choice(vocab, n, replace=False))

    # ── 注入池子 ──

    def push_frame(self, topic: str, sensor_type: SensorType) -> None:
        """生成一帧模拟数据并 push 进池子（带 simulated 标注）"""
        try:
            if topic == "camera/rgb":
                data = self._gen_camera_frame()
            elif topic == "audio/raw":
                data = self._gen_audio_frame()
            elif topic == "touch/pressure":
                data = self._gen_touch_frame()
            elif topic == "text/input":
                data = self._gen_text()
            else:
                data = self._rng.randn(16).astype(np.float32)

            metadata = {
                "source": "mock",
                "simulated": True,
                "mock_seed": self.seed,
                "generator": self.__class__.__name__,
            }
            self.pool.push(topic, data, source="mock", metadata=metadata, sensor_type=sensor_type)
            self._frame_count += 1
        except Exception as e:
            self._last_error = f"{type(e).__name__}: {e}"
            logger.warning("MockSensorSource.push_frame(%s) 失败: %s", topic, self._last_error)

    def push_batch(self, n_frames: int = 5) -> Dict[str, int]:
        """注入一轮多模态模拟帧（camera/audio/touch/text 各 n_frames 帧）

        Returns:
            {topic: 注入帧数}
        """
        spec: List[Tuple[str, SensorType]] = [
            ("camera/rgb", SensorType.CAMERA_RGB),
            ("audio/raw", SensorType.AUDIO_RAW),
            ("touch/pressure", SensorType.TOUCH_PRESSURE),
            ("text/input", SensorType.TEXT_INPUT),
        ]
        counts: Dict[str, int] = {}
        for topic, stype in spec:
            for _ in range(n_frames):
                self.push_frame(topic, stype)
                counts[topic] = counts.get(topic, 0) + 1
        return counts

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error


# ═══════════════════════════════════════════════════════════
# 2. SensorDataBridge — 池子 → 训练批次 桥接层
# ═══════════════════════════════════════════════════════════

class SensorDataBridge:
    """传感器池 → 训练批次桥接层

    从 UnifiedSensorPool 批量取帧, 组装成 UnifiedPipelineEngine.train() 可消费的
    多模态训练批次 (vision/audio/touch/text/imu 字典)。

    L8 动态激活: 池子不可用/预处理失败时 log warning + 返回空批次, 不 crash。
    L13 激活报告: get_activation_report() 输出各组件激活状态与失败原因。
    L23 数据治理: cache_batch() 将批次写入 data/training_cache/ 供离线回放。
    """

    def __init__(self, pool: Optional[UnifiedSensorPool] = None,
                 cache_dir: str = path_canon.canonicalize("data/cache")):
        self.pool = pool if pool is not None else UnifiedSensorPool.get_instance()
        self.cache_dir = cache_dir
        self._activation: Dict[str, Dict[str, Any]] = {
            "sensor_pool": {"ok": True, "error": None},
            "preprocessing": {"ok": False, "error": None},
            "real_hardware": {"ok": False, "error": None, "active": False},
            "mock_source": {"ok": False, "error": None, "active": False},
        }
        self._mock: Optional[MockSensorSource] = None
        self._n_batches = 0
        self._activate()

    def _activate(self) -> None:
        """动态激活各组件（L8: 失败降级 + 记录原因, 不 crash）"""
        # 传感器池
        if self.pool is None:
            self._activation["sensor_pool"] = {"ok": False, "error": "UnifiedSensorPool 不可用"}
        else:
            self._activation["sensor_pool"] = {"ok": True, "error": None}

        # 预处理管道（池子属性懒加载, 探测是否可用）
        try:
            pp = getattr(self.pool, "preprocessing_pipeline", None)
            if pp is not None:
                self._activation["preprocessing"] = {"ok": True, "error": None}
            else:
                self._activation["preprocessing"] = {"ok": False, "error": "PreprocessingPipeline 不可用(未安装依赖)"}
        except Exception as e:
            self._activation["preprocessing"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

        # 真实硬件（懒加载探测, 不实际初始化设备）
        try:
            from whole_brain.sensory_bridge import _SensorBridge
            bridge = _SensorBridge.get_instance()
            cam_ok = getattr(bridge, "_cam_ok", False)
            aud_ok = getattr(bridge, "_audio_ok", False)
            self._activation["real_hardware"] = {
                "ok": True, "error": None, "active": cam_ok or aud_ok,
                "camera": cam_ok, "microphone": aud_ok,
            }
        except Exception as e:
            self._activation["real_hardware"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}", "active": False,
            }

        # mock 数据源（作为降级后备, 明确 simulated 标注）
        try:
            self._mock = MockSensorSource(pool=self.pool)
            self._activation["mock_source"] = {"ok": True, "error": None, "active": True}
        except Exception as e:
            self._activation["mock_source"] = {"ok": False, "error": f"{type(e).__name__}: {e}", "active": False}

    # ── 批次组装 ──

    @staticmethod
    def _is_discarded(frame) -> bool:
        """帧是否被质检门禁标记丢弃（metadata.preprocessing.discarded）

        门禁为"强丢弃"信号：低质帧不参与训练批次组装，避免污染学习目标。
        L8：metadata 缺失/异常 → 视为未丢弃（False），不阻塞。
        """
        try:
            pp = (getattr(frame, "metadata", None) or {}).get("preprocessing") or {}
            return bool(pp.get("discarded", False))
        except Exception as e:
            logger.warning("_is_discarded 执行失败: %s", e)
            return False

    @staticmethod
    def _frame_weight(frame) -> float:
        """帧训练权重（metadata.preprocessing.weight）

        权重来自质检分 × 重复降权系数；默认 1.0（未经过质检/无预处理信息）。
        供下游采样/加权 loss 使用，实现"降权"门禁。
        """
        try:
            pp = (getattr(frame, "metadata", None) or {}).get("preprocessing") or {}
            w = pp.get("weight", 1.0)
            return float(w) if w else 1.0
        except Exception as e:
            logger.warning("_frame_weight 执行失败: %s", e)
            return 1.0

    @staticmethod
    def _pick_frames(frames) -> List:
        """从帧列表取帧——真实优先（用户硬约束：真实数据优先，不静默混合）

        同一 topic 下若存在真实帧（source=="physical" 或 simulated=False），
        优先取真实帧；仅当无真实帧时才取 mock 帧。排序保持时间序。
        质检门禁：被标记 discarded 的帧直接剔除，不参与训练批次。
        """
        if not frames:
            return []
        viable = [f for f in frames if not SensorDataBridge._is_discarded(f)]
        if not viable:
            return []
        physical = [f for f in viable
                    if (getattr(f, "source", "") or "") == "physical"
                    or not bool((getattr(f, "metadata", None) or {}).get("simulated", False))]
        if physical:
            return physical
        return viable

    @staticmethod
    def _collect_frame(frames) -> Any:
        """从帧列表提取数据（统一 numpy; 多帧可时间堆叠）"""
        if not frames:
            return None
        data = getattr(frames[-1], "data", None)
        if data is None:
            return None
        # 统一为 numpy 数组（预处理管道可能返回 torch.Tensor）
        if hasattr(data, "detach") and hasattr(data, "cpu"):
            try:
                data = data.detach().cpu().numpy()
            except Exception as e:
                logger.warning("_collect_frame 执行失败: %s", e)
        # 多帧聚合: 时间维度堆叠（shape 兼容时）
        if len(frames) > 1 and hasattr(data, "ndim"):
            try:
                arrays = [f.data for f in frames if hasattr(f.data, "ndim")]
                if arrays and all(a.shape == arrays[0].shape for a in arrays):
                    data = np.stack(arrays, axis=0)  # (T, ...)
            except Exception as e:
                logger.warning("_collect_frame 执行失败: %s", e)
        return data

    def collect_batch(self, topics: Optional[List[str]] = None,
                      max_frames_per_topic: int = 1) -> Dict[str, Any]:
        """从池子批量取帧, 组装多模态训练批次

        Args:
            topics: 取帧的 topic 列表（默认全部已知 topic）
            max_frames_per_topic: 每个 topic 最多取帧数

        Returns:
            {"vision": ndarray|None, "audio": ..., "touch": ..., "text": ...,
             "_source": "physical"|"mock", "_simulated": bool, "_metadata": {...}}
        """
        if topics is None:
            pool_topics = self.pool.get_topics()
            topics = [t for t in pool_topics
                      if t in TOPIC_TO_MODALITY or t in CAMERA_SEMANTIC_KEYS
                      or t.startswith("camera/rgb/")]

        batch: Dict[str, Any] = {}
        meta: Dict[str, Any] = {}
        weights: Dict[str, float] = {}
        has_mock = False
        has_physical = False

        # [P0-4] 多摄像头聚合: topic → 批次键
        def _batch_key(topic: str) -> Optional[str]:
            if topic in CAMERA_SEMANTIC_KEYS:
                return CAMERA_SEMANTIC_KEYS[topic]     # vision_screen/vision_space/vision_builtin
            if topic.startswith("camera/rgb/"):
                return "vision"                          # camera/rgb/{idx} → 主 vision
            return TOPIC_TO_MODALITY.get(topic)

        # 主 vision 优先级: camera/rgb 帧 > 任一 camera/rgb/{idx}
        for topic in topics:
            key = _batch_key(topic)
            if key != "vision":
                continue
            frames = SensorDataBridge._pick_frames(
                self.pool.get_recent(topic, count=max_frames_per_topic))
            if frames:
                batch["vision"] = self._collect_frame(frames)
                weights["vision"] = self._frame_weight(frames[-1])
                src = getattr(frames[-1], "source", "") or ""
                meta["vision_source"] = src
                meta["vision_simulated"] = bool((getattr(frames[-1], "metadata", None) or {})
                                                .get("simulated", False))
                if src == "mock" or meta["vision_simulated"]:
                    has_mock = True
                else:
                    has_physical = True
                break

        for topic in topics:
            modality = _batch_key(topic)
            if modality is None or modality == "vision":
                continue
            frames = SensorDataBridge._pick_frames(
                self.pool.get_recent(topic, count=max_frames_per_topic))
            if not frames:
                continue

            # 取最新帧的数据
            latest = frames[-1]
            data = getattr(latest, "data", None)
            source = getattr(latest, "source", "") or ""
            frame_meta = getattr(latest, "metadata", {}) or {}

            if data is None:
                continue

            # 统一为 numpy 数组（预处理管道可能返回 torch.Tensor）
            if hasattr(data, "detach") and hasattr(data, "cpu"):
                try:
                    data = data.detach().cpu().numpy()
                except Exception as e:
                    logger.warning("collect_batch 执行失败: %s", e)

            # 多帧聚合: 时间维度堆叠（shape 兼容时）
            if len(frames) > 1 and hasattr(data, "ndim"):
                try:
                    arrays = [f.data for f in frames if hasattr(f.data, "ndim")]
                    if arrays and all(a.shape == arrays[0].shape for a in arrays):
                        data = np.stack(arrays, axis=0)  # (T, ...)
                except Exception as e:
                    logger.warning("collect_batch 执行失败: %s", e)

            batch[modality] = data
            weights[modality] = self._frame_weight(latest)
            meta[f"{modality}_source"] = source
            meta[f"{modality}_simulated"] = bool(frame_meta.get("simulated", False))
            if source == "mock" or frame_meta.get("simulated"):
                has_mock = True
            else:
                has_physical = True

        # 批次标注（用户硬约束: 真实数据优先, 模拟明确标注, 不静默混合）
        # 三态: physical=全真实 / mock=全模拟 / mixed=真实+模拟混合（真实帧不被掩盖）
        if has_physical and has_mock:
            batch["_source"] = "mixed"
        elif has_mock:
            batch["_source"] = "mock"
        else:
            batch["_source"] = "physical"
        batch["_simulated"] = has_mock          # 批内含模拟成分（消费方降级判断）
        batch["_has_physical"] = has_physical   # 批内含真实成分（消费方真实优先判断）
        batch["_weights"] = {k: round(v, 4) for k, v in weights.items()}  # 每模态训练权重（质检降权）
        batch["_metadata"] = {
            "topics": topics,
            "n_batch": self._n_batches,
            "timestamp": time.time(),
            "frame_weights": batch["_weights"],
            **meta,
        }
        self._n_batches += 1
        return batch

    # ── 数据注入 ──

    def push_mock_data(self, n_frames: int = 5) -> Dict[str, int]:
        """注入模拟数据到池子（simulated 标注, 用户硬约束）

        Returns:
            {topic: 注入帧数}
        """
        if self._mock is None:
            logger.warning("mock 数据源不可用, 跳过注入")
            return {}
        return self._mock.push_batch(n_frames=n_frames)

    def push_real_physical(self) -> Dict[str, bool]:
        """尝试从真实硬件采集物理数据注入池子（摄像头/麦克风）

        硬件不可用时降级（L8）: 不 crash, 返回 {modality: False}。
        用户硬约束: 真实数据优先 — 本方法仅在实际硬件可用时注入。

        Returns:
            {"vision": bool, "audio": bool}
        """
        result: Dict[str, bool] = {"vision": False, "audio": False}
        try:
            from whole_brain.sensory_bridge import get_real_sensory
            frame = get_real_sensory("vision")
            if frame is not None:
                self.pool.push("camera/rgb", frame, source="physical",
                               metadata={"source": "physical", "simulated": False},
                               sensor_type=SensorType.CAMERA_RGB)
                result["vision"] = True
            audio = get_real_sensory("audio")
            if audio is not None:
                self.pool.push("audio/raw", audio, source="physical",
                               metadata={"source": "physical", "simulated": False},
                               sensor_type=SensorType.AUDIO_RAW)
                result["audio"] = True
            if not result["vision"] and not result["audio"]:
                # [规则R 2026-10-08] 诚实暴露：真实硬件不可用 = 未注入（unavailable）。
                # 原日志措辞与真实行为不符（未注入任何模拟数据），误导=隐藏问题
                logger.warning(
                    "真实硬件不可用：本次未注入任何数据（unavailable，"
                    "模拟数据需显式调用 push_mock_data）"
                )
        except Exception as e:
            logger.warning("物理数据采集失败: %s", type(e).__name__)
        return result

    # ── 数据治理（L23）──

    def cache_batch(self, batch: Dict[str, Any], tag: str = "sensor") -> Optional[str]:
        """缓存训练批次到 data/training_cache/（离线可回放）

        Returns:
            缓存文件路径（成功）或 None（失败）
        """
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"{tag}_batch_{ts}_{self._n_batches}.npz"
            fpath = os.path.join(self.cache_dir, fname)

            arrays: Dict[str, Any] = {}
            for k, v in batch.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, np.ndarray):
                    arrays[k] = v
                elif isinstance(v, (list, tuple)):
                    try:
                        arrays[k] = np.asarray(v)
                    except Exception as e:
                        logger.warning("cache_batch 执行失败: %s", e)
            arrays["_meta_json"] = np.frombuffer(
                str(batch.get("_metadata", {})).encode("utf-8"), dtype=np.uint8)
            np.savez_compressed(fpath, **arrays)
            logger.info("批次已缓存: %s (%d 数组)", fpath, len(arrays))
            return fpath
        except Exception as e:
            logger.warning("批次缓存失败: %s", type(e).__name__)
            return None

    # ── 激活报告（L13）──

    def get_activation_report(self) -> Dict[str, Any]:
        """输出桥接层各组件激活状态（成功/失败/原因）"""
        ok_count = sum(1 for a in self._activation.values() if a.get("ok"))
        total = len(self._activation)
        return {
            "module": "SensorDataBridge (Phase 6.6)",
            "active": ok_count,
            "total": total,
            "degraded": ok_count < total,
            "components": self._activation,
            "statistics": self.pool.get_statistics(),
            "batches_assembled": self._n_batches,
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "batches_assembled": self._n_batches,
            "pool": self.pool.get_statistics(),
            "mock_frames": self._mock.frame_count if self._mock else 0,
            "mock_error": self._mock.last_error if self._mock else None,
        }


__all__ = [
    "SensorDataBridge",
    "MockSensorSource",
    "TOPIC_TO_MODALITY",
    "MODALITY_KEYS",
]

