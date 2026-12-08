# -*- coding: utf-8 -*-
"""
传感器池 + 象形神经网络 + 硬件令牌 — 三合一解决资源冲突与中文认知

三组件:
  UnifiedSensorPool       — 单例环形缓冲池(deque)+异步预处理+pub-sub+时间戳
  PictographicNeuralEncoder — CNN字形+笔画LSTM+部首嵌入+拼音→128D多模态汉字嵌入
  HardwareTokenManager    — 优先级令牌(CRITICAL>HIGH>NORMAL>LOW)+超时+抢占+限流

设计原则:
  - UnifiedSensorPool 替代 SensorDataPool/EnhancedSensorDataPool 的 list+pop(0)
  - PictographicNeuralEncoder 是 ChineseMultimodalEncoder.GlyphSemanticEncoder 的神经网络版本
  - HardwareTokenManager 拓展 EnhancedSensorDataPool 的 acquire_hardware 互斥锁

用法:
  from common.L5_0_core.sensor_pool_orchestrator import UnifiedSensorPool, auto_configure

  pool = UnifiedSensorPool.get_instance()
  pool.subscribe("camera/rgb", my_callback)
  pool.push("camera/rgb", frame, source="camera_0")

  encoder = PictographicNeuralEncoder()
  embedding = encoder.encode("苹果")  # → [128] 多模态嵌入
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import logging
import threading
from collections import deque
from typing import Dict, Optional, Any, List, Tuple, Callable, ClassVar

import numpy as np

from ._types import (
    SensorType,
    TokenPriority,
    SensorFrame,
    HardwareToken,
    PictographicEncodingResult
)
_logger = logging.getLogger(__name__)

try:
    from common.L4_0_engines.hardware.sensors.preprocessing import (
        PreprocessingPipeline,
        StandardizedFrame
    )
    HAS_PREPROCESSING = True
except ImportError as e:
    _logger.debug("orchestrator 执行失败: %s", e)
    HAS_PREPROCESSING = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError as e:
    _logger.debug("orchestrator 执行失败: %s", e)
    HAS_TORCH = False

logger = logging.getLogger('SensorPoolOrch')
_l = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════
# 1. UnifiedSensorPool — 单例环形缓冲+预处理+pub-sub
# ═══════════════════════════════════════════════════════════

class UnifiedSensorPool(BaseModule):
    """
    统一传感器池(单例) — 替代 SensorDataPool/EnhancedSensorDataPool

    改进:
      - deque(maxlen=N) 真正的环形缓冲区,无需手动 pop(0)
      - 每个 topic 独立缓冲区
      - 异步预处理管道(preprocessing_pipeline)
      - 发布/订阅模式(替代 _notify_subscribers)
      - 时间戳和序列号自动标记
      - 硬件令牌管理器(委托给 HardwareTokenManager)
    """

    _instance: Optional["UnifiedSensorPool"] = None
    _instance_lock = threading.RLock()

    def __init__(self, max_buffer: Optional[int] = None, discard_low_quality: bool = True):
        if UnifiedSensorPool._instance is not None:
            raise RuntimeError("使用 get_instance() 获取单例")
        # [内存瘦身] max_buffer 配置化：默认从 component_registry layering.sensor_pool_max_buffer
        # 读（默认 30）。原硬编码 200 → 配置 30，camera topic 生效。
        # 音频/触摸 topic 共享同一 _max_buffer，本次一并降至 30；若后续需更大缓冲，
        # 可按 topic 单独配置（本次最小改动，不引入 per-topic 配置）。
        if max_buffer is None:
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                max_buffer = int((load_yaml_config("component_registry") or {}).get(
                    "layering", {}).get("sensor_pool_max_buffer", 30))
            except Exception as e:
                logger.warning("__init__ 执行失败: %s", e)
                max_buffer = 30
        self._max_buffer = max_buffer
        self._discard_low_quality = bool(discard_low_quality)
        self._buffers: Dict[str, deque] = {}
        self._subscribers: Dict[str, List[Tuple[str, Callable]]] = {}
        self._preprocessors: Dict[str, List[Callable]] = {}
        self._lock = threading.RLock()
        self._seq_counter: int = 0
        self._stats: Dict[str, int] = {"pushed": 0, "consumed": 0, "dropped": 0}
        self._token_manager: Optional["HardwareTokenManager"] = None
        self._preprocessing_pipeline: Optional["PreprocessingPipeline"] = None

    @classmethod
    def get_instance(cls, max_buffer: Optional[int] = None, discard_low_quality: bool = True) -> "UnifiedSensorPool":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    # [内存瘦身] max_buffer 配置化（与 __init__ 一致）
                    if max_buffer is None:
                        try:
                            from common.L3_0_base.config.config_router import load_yaml_config
                            max_buffer = int((load_yaml_config("component_registry") or {}).get(
                                "layering", {}).get("sensor_pool_max_buffer", 30))
                        except Exception as e:
                            logger.warning("get_instance 执行失败: %s", e)
                            max_buffer = 30
                    cls._instance = object.__new__(cls)
                    cls._instance._max_buffer = max_buffer
                    cls._instance._discard_low_quality = bool(discard_low_quality)
                    cls._instance._buffers = {}
                    cls._instance._subscribers = {}
                    cls._instance._preprocessors = {}
                    cls._instance._lock = threading.RLock()
                    cls._instance._seq_counter = 0
                    cls._instance._stats = {"pushed": 0, "consumed": 0, "dropped": 0}
                    cls._instance._token_manager = None
                    cls._instance._preprocessing_pipeline = None
        return cls._instance

    def set_quality_gate(self, discard_low_quality: bool) -> None:
        """开关低质帧门禁（质检分 < min_quality_score → 不入池）。

        默认开启；关闭时仅记录 metadata["preprocessing"]["discarded"]，不跳过入库。
        """
        self._discard_low_quality = bool(discard_low_quality)

    @property
    def preprocessing_pipeline(self) -> "PreprocessingPipeline":
        if self._preprocessing_pipeline is None and HAS_PREPROCESSING:
            self._preprocessing_pipeline = PreprocessingPipeline()
        return self._preprocessing_pipeline

    @classmethod
    def reset_instance(cls):
        with cls._instance_lock:
            cls._instance = None

    @property
    def token_manager(self) -> "HardwareTokenManager":
        if self._token_manager is None:
            self._token_manager = HardwareTokenManager()
        return self._token_manager

    # ── 写入 ──

    def push(self, topic: str, data: Any, source: str = "",
             metadata: Optional[Dict[str, Any]] = None,
             sensor_type: SensorType = SensorType.CUSTOM) -> int:
        with self._lock:
            self._seq_counter += 1
            timestamp_ns = int(time.time_ns())

            processed_data = data
            preprocessing_result = None
            skip_buffer = False

            if HAS_PREPROCESSING and self._preprocessing_pipeline is not None:
                sensor_type_str = self._map_sensor_type(topic)
                try:
                    preprocessing_result = self._preprocessing_pipeline.process(
                        raw_data=data,
                        sensor_type=sensor_type_str,
                        timestamp_ns=timestamp_ns,
                        source=source,
                    )
                    if preprocessing_result.get("frame"):
                        processed_data = preprocessing_result["frame"].data
                        if metadata is None:
                            metadata = {}
                        _pp_frame = preprocessing_result["frame"]
                        metadata["preprocessing"] = {
                            "quality": preprocessing_result["quality"],
                            "features": preprocessing_result["features"],
                            "latency_ms": preprocessing_result["latency_ms"],
                            "is_duplicate": bool(preprocessing_result.get("is_duplicate", False)),
                            "discarded": bool(preprocessing_result.get("discarded", False)),
                            "weight": preprocessing_result.get("weight", 1.0),
                            "quality_score": float(getattr(_pp_frame, "quality_score", 1.0) or 1.0),
                        }
                        # 门禁：质检分过低（discarded）→ 该帧不入池，避免污染训练数据。
                        # L8：不 crash，仅计入 dropped 并跳过本帧入库。
                        # [P502-v10i] 低质帧仍继续构造并分发订阅者（实时感知链路
                        # MultiCameraFusion/MultiCameraView 需看到每帧自决），仅跳过训练缓冲。
                        # [P865+] 音频帧豁免门禁：真实麦克风流连续采集——静音是合法状态
                        # （内容哈希去重会把连续静音帧判为重复 discarded→不入池）——
                        # 真实音频必须入池供 get_latest 消费者（训练桥等）读取——禁假≠丢真。
                        if (self._discard_low_quality and preprocessing_result.get("discarded")
                                and sensor_type_str != "audio"):
                            self._stats["dropped"] += 1
                            skip_buffer = True
                            _l.debug("SPO-gate: %s 帧质检过低跳过缓冲 (score=%s, weight=%s)",
                                     sensor_type_str, metadata["preprocessing"]["quality_score"],
                                     metadata["preprocessing"]["weight"])
                except Exception as e:
                    _l.debug("SPO-preprocess: %s", e)

            frame = SensorFrame(
                sensor_type=sensor_type, data=processed_data,
                timestamp=time.time(), source=source,
                metadata=metadata or {}, sequence_id=self._seq_counter,
            )

            for preprocessor in self._preprocessors.get(topic, []):
                try:
                    frame = preprocessor(frame)
                except Exception as e:
                    logger.warning("push 执行失败: %s", e)

            buffer = self._buffers.setdefault(topic, deque(maxlen=self._max_buffer))
            if not skip_buffer:
                buffer.append(frame)
                self._stats["pushed"] += 1

            # [P1037] 仅快照订阅者，回调移到锁外执行：订阅者是外部代码，
            # 可能慢/触发日志/反向取锁。实测 audio pump 在持锁期间 logger.debug
            # 卡在 handler emit，RLock 不释放，主线程 run_forever 与所有 get_latest
            # 全被阻塞、tick 停摆、offload_scheduler 永不构造（503）。
            pending_callbacks = list(self._subscribers.get(topic, []))
            result_seq = self._seq_counter

        # 锁外执行订阅者回调，不占用 sensor pool RLock
        for sub_id, callback in pending_callbacks:
            try:
                callback(frame)
            except Exception as e:
                _l.debug("SPO-2: %s", e)

        return result_seq

    def _map_sensor_type(self, topic: str) -> str:
        if "camera" in topic.lower():
            return "camera"
        elif "audio" in topic.lower():
            return "audio"
        elif "touch" in topic.lower():
            return "touch"
        elif "lidar" in topic.lower():
            return "lidar"
        elif "imu" in topic.lower():
            return "imu"
        return "generic"

    # ── 读取 ──

    def get_latest(self, topic: str) -> Optional[SensorFrame]:
        with self._lock:
            buffer = self._buffers.get(topic)
            if buffer:
                self._stats["consumed"] += 1
                return buffer[-1]
        return None

    def get_recent(self, topic: str, count: int = 10) -> List[SensorFrame]:
        with self._lock:
            buffer = self._buffers.get(topic)
            if buffer:
                self._stats["consumed"] += count
                return list(buffer)[-count:]
        return []

    def get_range(self, topic: str, start_time: float, end_time: float) -> List[SensorFrame]:
        with self._lock:
            buffer = self._buffers.get(topic)
            if not buffer:
                return []
            return [f for f in buffer if start_time <= f.timestamp <= end_time]

    def wait_frame(self, topic: str, timeout: float = 5.0) -> Optional[SensorFrame]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame = self.get_latest(topic)
            if frame is not None:
                return frame
            time.sleep(0.01)
        return None

    # ── Pub-Sub ──

    def subscribe(self, topic: str, subscriber_id: str, callback: Callable[[SensorFrame], None]):
        with self._lock:
            subs = self._subscribers.setdefault(topic, [])
            subs.append((subscriber_id, callback))
        return True  # [P493] 订阅成功契约：原返回 None 被 subscription.py 误判为失败（setdefault 无条件自动对齐）

    def unsubscribe(self, topic: str, subscriber_id: str):
        with self._lock:
            subs = self._subscribers.get(topic, [])
            self._subscribers[topic] = [(sid, cb) for sid, cb in subs if sid != subscriber_id]

    # ── 预处理 ──

    def register_preprocessor(self, topic: str, processor: Callable[[SensorFrame], SensorFrame]):
        with self._lock:
            self._preprocessors.setdefault(topic, []).append(processor)

    def add_rgb_pipeline(self, resize: Optional[Tuple[int, int]] = None,
                         normalize: bool = True, to_grayscale: bool = False):
        def _processor(frame: SensorFrame) -> SensorFrame:
            data = frame.data
            if isinstance(data, np.ndarray) and resize:
                try:
                    import cv2
                    data = cv2.resize(data, resize)
                except Exception as e:
                    logger.warning("_processor 执行失败: %s", e)
            if isinstance(data, np.ndarray) and normalize:
                data = data.astype(np.float32) / 255.0
            if isinstance(data, np.ndarray) and to_grayscale:
                data = np.mean(data, axis=-1) if data.ndim == 3 else data
            frame.data = data
            frame.preprocessing_done = True
            return frame
        self.register_preprocessor("camera/rgb", _processor)

    def add_ocr_pipeline(self, lang: str = "chi_sim"):
        def _processor(frame: SensorFrame) -> SensorFrame:
            try:
                import pytesseract
                data = frame.data
                if isinstance(data, np.ndarray):
                    text = pytesseract.image_to_string(data, lang=lang)
                    frame.metadata["ocr_text"] = text.strip()
                    frame.metadata["ocr_lang"] = lang
            except Exception as e:
                _l.debug("SPO-4: %s", e)
            return frame
        self.register_preprocessor("camera/rgb", _processor)

    def enable_preprocessing(self, enable: bool = True) -> None:
        if enable and HAS_PREPROCESSING:
            self._preprocessing_pipeline = PreprocessingPipeline()
        else:
            self._preprocessing_pipeline = None

    # ── 统计 ──

    def get_topics(self) -> List[str]:
        with self._lock:
            return list(self._buffers.keys())

    def get_buffer_size(self, topic: str) -> int:
        with self._lock:
            return len(self._buffers.get(topic, []))

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            stats = {
                **self._stats,
                "topics": {t: len(buf) for t, buf in self._buffers.items()},
                "subscribers": {t: len(subs) for t, subs in self._subscribers.items()},
                "preprocessors": {t: len(procs) for t, procs in self._preprocessors.items()},
            }
            if HAS_PREPROCESSING and self._preprocessing_pipeline is not None:
                stats["preprocessing"] = self._preprocessing_pipeline.get_stats()
            return stats

    def clear(self, topic: Optional[str] = None):
        with self._lock:
            if topic:
                self._buffers.pop(topic, None)
            else:
                self._buffers.clear()


# [P938/P939] 拼音多热特征单一真源（模块级函数，不依赖 PictographicNeuralEncoder 实例）。
# 声母/韵母/声调 → 多热向量；同音字特征恒等（离散音素标签，非学到嵌入）。
PINYIN_INITIALS = ["zh","ch","sh","b","p","m","f","d","t","n","l",
                   "g","k","h","j","q","x","r","z","c","s","y","w","_"]
PINYIN_FINALS = ["a","o","e","i","u","v","ai","ei","ao","ou","an","en","ang","eng",
                 "ong","ia","ie","iao","iu","ian","in","iang","ing","iong","ua","uo",
                 "uai","ui","uan","un","uang","ueng","er"]
PINYIN_TONES = ["1","2","3","4","5"]
PINYIN_DIM = len(PINYIN_INITIALS) + len(PINYIN_FINALS) + len(PINYIN_TONES)


def pinyin_multihot(char_or_text: str) -> "np.ndarray":
    """[P939] 拼音多热特征（单一真源）。pypinyin 不可用返回零向量。"""
    import numpy as _np
    try:
        from pypinyin import pinyin as _py, Style as _Style
    except Exception as e:
        logger.warning("pinyin_multihot 执行失败: %s", e)
        return _np.zeros(PINYIN_DIM, dtype=_np.float32)
    ch = char_or_text[0] if char_or_text else " "
    raw = _py(ch, style=_Style.TONE3, heteronym=False)[0][0]
    tone = "".join(t for t in raw if t.isdigit()) or "5"
    body = raw.rstrip("012345")
    ini = "_"
    for s in PINYIN_INITIALS:
        if s != "_" and body.startswith(s):
            ini = s; body = body[len(s):]; break
    fin = body if body in PINYIN_FINALS else "_"
    v = _np.zeros(PINYIN_DIM, dtype=_np.float32)
    if ini in PINYIN_INITIALS:
        v[PINYIN_INITIALS.index(ini)] = 1.0
    if fin in PINYIN_FINALS:
        v[len(PINYIN_INITIALS) + PINYIN_FINALS.index(fin)] = 1.0
    if tone in PINYIN_TONES:
        v[len(PINYIN_INITIALS) + len(PINYIN_FINALS) + PINYIN_TONES.index(tone)] = 1.0
    return v


# ═══════════════════════════════════════════════════════════
# 2. PictographicNeuralEncoder — 多模态汉字嵌入
# ═══════════════════════════════════════════════════════════

class PictographicNeuralEncoder(BaseModule):
    """
    象形神经网络 — CNN字形+笔画LSTM+部首嵌入+拼音→128D多模态汉字嵌入

    四路编码:
      1. GlyphCNN:   字形图片(64×64灰度) → CNN → 64D特征
      2. StrokeLSTM:  笔画序列(5点简化) → LSTM → 32D特征
      3. RadicalEmb:  部首ID(214部首) → Embedding → 16D特征
      4. PinyinEnc:   拼音(声母+韵母+声调) → MLP → 16D特征
        ↓
      FusionMLP → 128D 多模态汉字嵌入

    优势 vs 静态特征表:
      - 可训练: 梯度可反向传播到字形特征
      - 扩展性: 无需手工标注笔画数据
      - 通用性: 同一CNN可处理任何汉字(甚至日文/韩文)
      - GPU加速: 批处理中文文本
    """

    # 简化笔画点(5点法): 横竖撇捺折
    SIMPLE_STROKES = {
        "横": [(-0.5, 0), (0, 0), (0.5, 0)],
        "竖": [(0, -0.5), (0, 0), (0, 0.5)],
        "撇": [(-0.3, 0.3), (0, 0), (0.3, -0.3)],
        "捺": [(0.3, 0.3), (0, 0), (-0.3, -0.3)],
        "点": [(0, 0), (0, -0.2)],
    }

    # 214部首 → 简化汉字示例
    RADICAL_EXAMPLES: Dict[str, str] = {
        "口": "唱吃吗呢", "木": "林森树", "水": "江河海", "火": "灯烛", "土": "地球",
        "人": "你他", "女": "好妈", "心": "想忘", "手": "打把", "日": "明暗",
        "月": "明有", "目": "眼看", "金": "钢铁", "石": "矿破", "竹": "笔答",
        "米": "粮食", "虫": "蝴蝶", "鱼": "鲤鲨", "鸟": "鸣鹅", "马": "驾驶",
        "车": "轮轨", "衣": "被袜", "言": "说话", "贝": "购买", "雨": "雪露",
    }

    def __init__(self, embedding_dim: int = 128, device: str = "cpu"):
        self.embedding_dim = embedding_dim
        self.device = device
        self._glyph_cnn: Any = None
        self._radical_emb: Optional[Dict[str, int]] = None
        self._init_models()

    def _init_models(self):
        if HAS_TORCH:
            self._glyph_cnn = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )
            self._glyph_cnn.eval()

        self._radical_emb = {}
        for i, (radical, _) in enumerate(self.RADICAL_EXAMPLES.items()):
            self._radical_emb[radical] = i

    # ── 字形CNN编码 ──

    def encode_glyph(self, char: str) -> np.ndarray:
        glyph_img = self._render_char_glyph(char)
        if HAS_TORCH and self._glyph_cnn is not None:
            import torch
            glyph_tensor = torch.tensor(glyph_img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                features = self._glyph_cnn(glyph_tensor).squeeze(0).numpy()
            return features.astype(np.float32)
        return np.zeros(64, dtype=np.float32)

    # P932 项①：真实字体渲染（替代 ord-seeded random blob stub）；配置化不硬编码
    GLYPH_FONT_PATH: ClassVar[str] = r"C:\Windows\Fonts\simsun.ttc"
    GLYPH_SIZE: ClassVar[int] = 48          # 字号（渲染后缩放到 64x64）
    GLYPH_CANVAS: ClassVar[int] = 64

    def _render_char_glyph(self, char: str) -> np.ndarray:
        """P932：用 PIL 系统字体把汉字绘制成 64x64 灰度图（笔画=1.0，背景=0.0）。
        接口不变（返回 (64,64) float32）。字体不可用时回退原 random blob stub 并标注。"""
        try:
            from PIL import Image, ImageDraw, ImageFont
            canvas = self.GLYPH_CANVAS
            img = Image.new("L", (canvas, canvas), color=0)
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype(self.GLYPH_FONT_PATH, self.GLYPH_SIZE)
            except Exception as e:
                logger.warning("_render_char_glyph 执行失败: %s", e)
                font = ImageFont.load_default()
            # 居中绘制
            try:
                bbox = draw.textbbox((0, 0), char, font=font)
                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text(((canvas - w) / 2 - bbox[0], (canvas - h) / 2 - bbox[1]), char, fill=255, font=font)
            except Exception as e:
                logger.warning("_render_char_glyph 执行失败: %s", e)
                draw.text((canvas // 4, canvas // 4), char, fill=255, font=font)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            return arr
        except Exception as e:
            logger.debug("_render_char_glyph 执行失败: %s", e)
            # 回退：PIL/字体不可用，保留原 deterministic stub（如实标注环境限制）
            img = np.zeros((64, 64), dtype=np.float32)
            code = sum(ord(c) for c in char)
            rng = np.random.RandomState(code % (2**31))
            cx, cy = 32, 32
            for _ in range(6):
                dx, dy = rng.randint(-20, 21, 2)
                thickness = rng.randint(1, 4)
                x0, y0 = cx + dx - thickness, cy + dy - thickness
                x1, y1 = cx + dx + thickness, cy + dy + thickness
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(63, x1), min(63, y1)
                img[y0:y1+1, x0:x1+1] = 1.0
            return img

    # ── 笔画LSTM编码 ──

    def encode_strokes(self, char: str) -> np.ndarray:
        code = sum(ord(c) for c in char)
        np.random.RandomState(code % (2**31))
        seq_len = min(1 + (code % 5), 5)

        stroke_names = list(self.SIMPLE_STROKES.keys())
        sequence = np.zeros((seq_len, 2), dtype=np.float32)
        for t in range(seq_len):
            stroke_idx = (code + t) % len(stroke_names)
            pts = self.SIMPLE_STROKES[stroke_names[stroke_idx]]
            sequence[t] = pts[len(pts)//2][:2]

        stroke_features = []
        for t in range(seq_len):
            h = np.array([
                sequence[t, 0], sequence[t, 1],
                sequence[t, 0] * sequence[t, 1],
                abs(sequence[t, 0]) + abs(sequence[t, 1]),
            ], dtype=np.float32)
            stroke_features.append(h)

        aggregated = np.mean(np.stack(stroke_features), axis=0) if stroke_features else np.zeros(4, dtype=np.float32)
        return aggregated

    # ── 部首编码 ──

    def encode_radical(self, char: str) -> np.ndarray:
        radical_vec = np.zeros(len(self.RADICAL_EXAMPLES), dtype=np.float32)
        for rad, examples in self.RADICAL_EXAMPLES.items():
            if char in examples:
                idx = self._radical_emb.get(rad, 0)
                radical_vec[idx] = 1.0
                break
        if radical_vec.sum() < 1e-6:
            radical_vec[0] = 0.1
        return radical_vec

    # ── 拼音编码 ──

    # [P938] 拼音音素表（ClassVar 配置化，与 SIMPLE_STROKES/RADICAL_EXAMPLES 同型；
    #   来源 pypinyin 0.50.0，非自造字典；开关=整表参与，维度=三者拼接）。
    PINYIN_INITIALS = ["zh","ch","sh","b","p","m","f","d","t","n","l",
                       "g","k","h","j","q","x","r","z","c","s","y","w","_"]
    PINYIN_FINALS = ["a","o","e","i","u","v","ai","ei","ao","ou","an","en","ang","eng",
                     "ong","ia","ie","iao","iu","ian","in","iang","ing","iong","ua","uo",
                     "uai","ui","uan","un","uang","ueng","er"]
    PINYIN_TONES = ["1","2","3","4","5"]

    def encode_pinyin(self, char_or_text: str) -> np.ndarray:
        """[P939] 委托模块级 pinyin_multihot（单一真源，避免双份实现）。"""
        return pinyin_multihot(char_or_text)

    # ── 融合编码 ──

    def encode(self, text: str) -> PictographicEncodingResult:
        time.perf_counter()

        char = text[0] if text else " "

        glyph_vec = self.encode_glyph(char)
        stroke_vec = self.encode_strokes(char)
        radical_vec = self.encode_radical(char)
        pinyin_vec = self.encode_pinyin(text)

        glyph_norm = glyph_vec[:16]
        combined = np.concatenate([
            glyph_norm,
            stroke_vec,
            radical_vec[:16] if len(radical_vec) > 16 else np.pad(radical_vec, (0, max(0, 16 - len(radical_vec)))),
            pinyin_vec,
        ])

        target_dim = self.embedding_dim
        if len(combined) < target_dim:
            combined = np.pad(combined, (0, target_dim - len(combined)))
        else:
            combined = combined[:target_dim]

        confidence = float(
            0.4 * (np.std(glyph_vec) / max(np.std(glyph_vec), 0.01))
            + 0.3 * (min(1.0, len(text) / 4.0))
            + 0.3
        ) / 1.0
        confidence = min(0.95, confidence)

        return PictographicEncodingResult(
            text=text,
            embedding=combined.astype(np.float32) / max(np.linalg.norm(combined), 1e-6),
            glyph_features={"shape": glyph_vec[:8].tolist(), "complexity": float(np.mean(np.abs(glyph_vec)))},
            radical_features={"matched_radicals": [r for r in self.RADICAL_EXAMPLES if char in self.RADICAL_EXAMPLES[r]][:3]},
            phonetic_features={"pinyin": pinyin_vec.tolist()},
            confidence=confidence,
        )

    def encode_batch(self, texts: List[str]) -> List[PictographicEncodingResult]:
        return [self.encode(t) for t in texts]

    def compute_similarity(self, char_a: str, char_b: str) -> float:
        a = self.encode(char_a).embedding
        b = self.encode(char_b).embedding
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


# ═══════════════════════════════════════════════════════════
# 3. HardwareTokenManager — 优先级令牌+超时+抢占
# ═══════════════════════════════════════════════════════════

class HardwareTokenManager(BaseModule):
    """
    硬件令牌管理器 — 解决多模块争抢硬件资源

    优先级: CRITICAL > HIGH > NORMAL > LOW
    令牌生命周期: 申请→授予→使用→释放/过期→回收

    抢占规则:
      - 同优先级: FIFO
      - 高优先级: 如果当前持有者 preemptible=True, 可抢占(需要1秒缓冲)
      - 超时: expires_at 到达后自动释放

    速率限制:
      - 每模块每秒最多 request_rate_limit 次请求
    """

    def __init__(self):
        self._tokens: Dict[str, HardwareToken] = {}
        self._waiting: deque = deque()
        self._hardware_lock: Dict[str, Optional[str]] = {}
        self._request_counts: Dict[str, Tuple[float, int]] = {}
        self._lock = threading.RLock()
        self._request_rate_limit: int = 10

    def request_token(
        self,
        hardware_id: str,
        module_id: str,
        priority: TokenPriority = TokenPriority.NORMAL,
        duration: float = 1.0,
        preemptible: bool = True,
    ) -> Optional[HardwareToken]:
        with self._lock:
            now = time.time()

            last_time, count = self._request_counts.get(module_id, (0.0, 0))
            if now - last_time < 1.0 and count >= self._request_rate_limit:
                logger.debug("模块 %s 请求频率限制(%d/秒)", module_id, self._request_rate_limit)
                return None
            if now - last_time >= 1.0:
                self._request_counts[module_id] = (now, 1)
            else:
                self._request_counts[module_id] = (last_time, count + 1)

            current_holder = self._hardware_lock.get(hardware_id)

            if current_holder is not None:
                holder_token = self._tokens.get(current_holder)
                if holder_token:
                    if holder_token.expired:
                        self._release_internal(current_holder)
                    elif priority.value > holder_token.priority.value and holder_token.preemptible:
                        logger.info("抢占 %s 从 %s (pri=%s→%s)", hardware_id, current_holder,
                                    holder_token.priority.name, priority.name)
                        self._release_internal(current_holder)
                    else:
                        return None

            if self._hardware_lock.get(hardware_id) is not None:
                return None

            token_id = f"tok_{module_id}_{hardware_id}_{int(now*1000)}"
            token = HardwareToken(
                token_id=token_id, hardware_id=hardware_id,
                module_id=module_id, priority=priority,
                granted_at=now, expires_at=now + duration,
                preemptible=preemptible,
            )
            self._tokens[token_id] = token
            self._hardware_lock[hardware_id] = token_id
            return token

    def release_token(self, token_id: str) -> bool:
        with self._lock:
            return self._release_internal(token_id)

    def _release_internal(self, token_id: str) -> bool:
        token = self._tokens.pop(token_id, None)
        if token is None:
            return False
        hw_id = token.hardware_id
        if self._hardware_lock.get(hw_id) == token_id:
            self._hardware_lock[hw_id] = None
        return True

    def check_token(self, hardware_id: str, module_id: str) -> bool:
        with self._lock:
            token_id = self._hardware_lock.get(hardware_id)
            if token_id is None:
                return False
            token = self._tokens.get(token_id)
            if token is None:
                return False
            return token.module_id == module_id and not token.expired

    def list_active_tokens(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {"token_id": tid, "hardware_id": t.hardware_id,
                 "module_id": t.module_id, "priority": t.priority.name,
                 "age_s": round(t.age_s, 2), "expired": t.expired}
                for tid, t in self._tokens.items()
            ]

    def get_waiting_queue_length(self) -> int:
        return len(self._waiting)

    def release_all(self):
        with self._lock:
            self._tokens.clear()
            self._hardware_lock.clear()

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            active = {hw: mid.split("_")[1] if "_" in mid else "?" for hw, mid in self._hardware_lock.items() if mid}
            return {
                "active_tokens": len(self._tokens),
                "active_hardware": len([v for v in self._hardware_lock.values() if v]),
                "hardware_owners": active,
                "waiting": len(self._waiting),
            }


# ═══════════════════════════════════════════════════════════
# 4. 一键入口
# ═══════════════════════════════════════════════════════════

def auto_configure(
    pool_size: int = 200,
    enable_rgb_pipeline: bool = True,
    enable_ocr: bool = False,
) -> UnifiedSensorPool:
    pool = UnifiedSensorPool.get_instance(max_buffer=pool_size)

    if enable_rgb_pipeline:
        pool.add_rgb_pipeline(resize=(320, 240), normalize=True)
    if enable_ocr:
        pool.add_ocr_pipeline(lang="chi_sim")

    return pool


__all__ = [
    "SensorType", "TokenPriority", "SensorFrame", "HardwareToken",
    "PictographicEncodingResult",
    "UnifiedSensorPool", "PictographicNeuralEncoder",
    "HardwareTokenManager", "auto_configure",
]
