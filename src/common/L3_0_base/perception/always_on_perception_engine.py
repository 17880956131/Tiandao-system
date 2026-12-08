# -*- coding: utf-8 -*-
"""
P320-A 持续感知引擎（Always-On Perception Engine）

实现：
1. 后台线程持续采集摄像头/麦克风数据
2. 实时编码为ULS（统一潜空间，256维）表示
3. ULS流缓冲（滑动窗口）
4. 与认知矩阵联动（重要事件触发认知处理）

复用项目已有组件：
- CameraCapture（摄像头采集）
- VisionEncoder（视觉编码）
- 统一潜空间（ULS）
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("AlwaysOnPerceptionEngine")


class ULSStreamBuffer:
    """ULS流缓冲（滑动窗口）

    保存最近N帧的ULS表示，用于时序分析和事件检测
    """

    def __init__(self, window_size: int = 30, uls_dim: int = 256):
        self.window_size = window_size
        self.uls_dim = uls_dim
        self.buffer: deque = deque(maxlen=window_size)
        self.timestamps: deque = deque(maxlen=window_size)
        self.lock = threading.Lock()

    def push(self, uls_vector: torch.Tensor, timestamp: Optional[float] = None) -> None:
        """推入一帧ULS表示"""
        if timestamp is None:
            timestamp = time.time()
        with self.lock:
            self.buffer.append(uls_vector.detach().cpu())
            self.timestamps.append(timestamp)

    def get_recent(self, n: int = 1) -> List[torch.Tensor]:
        """获取最近n帧ULS表示"""
        with self.lock:
            if n >= len(self.buffer):
                return list(self.buffer)
            return list(self.buffer)[-n:]

    def get_window(self) -> Optional[torch.Tensor]:
        """获取完整窗口的ULS张量（window_size × uls_dim）"""
        with self.lock:
            if len(self.buffer) == 0:
                return None
            return torch.stack(list(self.buffer))

    def get_mean(self) -> Optional[torch.Tensor]:
        """获取窗口内ULS的均值（用于异常检测）"""
        with self.lock:
            if len(self.buffer) == 0:
                return None
            return torch.stack(list(self.buffer)).mean(dim=0)

    def get_std(self) -> Optional[torch.Tensor]:
        """获取窗口内ULS的标准差（用于变化检测）"""
        with self.lock:
            if len(self.buffer) < 2:
                return None
            return torch.stack(list(self.buffer)).std(dim=0)

    def __len__(self) -> int:
        return len(self.buffer)

    def clear(self) -> None:
        with self.lock:
            self.buffer.clear()
            self.timestamps.clear()


class EventDetector:
    """事件检测器

    基于ULS流的变化检测，识别重要事件
    """

    def __init__(self, threshold: float = 2.0, min_interval: float = 1.0):
        self.threshold = threshold  # 变化阈值（标准差倍数）
        self.min_interval = min_interval  # 最小事件间隔（秒）
        self.last_event_time = 0.0
        self.event_count = 0

    def detect(self, uls_buffer: ULSStreamBuffer) -> Optional[Dict[str, Any]]:
        """检测事件

        使用局部变化检测：比较当前帧与最近N帧的均值，更灵敏

        Returns:
            事件字典或None
        """
        if len(uls_buffer) < 5:
            return None

        current_time = time.time()
        if current_time - self.last_event_time < self.min_interval:
            return None

        # 获取当前帧和最近5帧（不包含当前帧）
        recent = uls_buffer.get_recent(6)
        if len(recent) < 6:
            return None

        current = recent[-1]
        history = torch.stack(recent[:-1])  # 最近5帧
        history_mean = history.mean(dim=0)
        history_std = history.std(dim=0) + 1e-8

        # 计算当前帧与历史均值的z_score
        z_score = ((current - history_mean).abs() / history_std).mean().item()

        if z_score > self.threshold:
            self.last_event_time = current_time
            self.event_count += 1
            return {
                "type": "significant_change",
                "z_score": z_score,
                "timestamp": current_time,
                "event_id": self.event_count,
            }

        return None


class AlwaysOnPerceptionEngine:
    """持续感知引擎

    后台线程持续采集传感器数据，实时编码为ULS，事件驱动认知唤醒
    """

    def __init__(
        self,
        uls_dim: int = 256,
        window_size: int = 30,
        target_fps: int = 5,  # 目标帧率（降低帧率减少算力消耗）
        enable_camera: bool = True,
        enable_audio: bool = False,
        device: str = "cpu",
        cognitive_storage=None,  # P319认知驱动存储管理器
    ):
        self.uls_dim = uls_dim
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps
        self.enable_camera = enable_camera
        self.enable_audio = enable_audio
        self.device = device
        self.cognitive_storage = cognitive_storage

        # ULS流缓冲
        self.vision_buffer = ULSStreamBuffer(window_size=window_size, uls_dim=uls_dim)
        self.audio_buffer = ULSStreamBuffer(window_size=window_size * 10, uls_dim=uls_dim)

        # 事件检测器
        self.vision_event_detector = EventDetector(threshold=2.0, min_interval=1.0)
        self.audio_event_detector = EventDetector(threshold=1.5, min_interval=0.5)

        # 组件
        self.camera = None
        self.vision_encoder = None
        self.audio = None
        self._audio_stream = None
        self._audio_data_buffer = []

        # 线程控制
        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        # 统计
        self.stats = {
            "frames_captured": 0,
            "frames_encoded": 0,
            "vision_events": 0,
            "audio_events": 0,
            "errors": 0,
            "start_time": None,
        }

        logger.info(
            "持续感知引擎初始化: uls_dim=%d, fps=%d, camera=%s, audio=%s",
            uls_dim, target_fps, enable_camera, enable_audio
        )

    def _init_camera(self) -> bool:
        """初始化摄像头（通过HAL层CameraInterface访问）"""
        try:
            from common.L0_0_adapters.hardware.camera import CameraInterface
            self.camera = CameraInterface(camera_id=0)
            success = self.camera.initialize()
            if success:
                logger.info("摄像头初始化成功（通过HAL层）")
            return success
        except Exception as e:
            logger.warning("摄像头初始化失败: %s", e)
            return False

    def _init_vision_encoder(self) -> bool:
        """初始化视觉编码器（[ss_fix1 块1] 配置驱动 + 加载真实权重）

        权重路径/构造超参全部来自 config_router 路由的 vision_production 配置，
        路径经 path_canon.canonicalize；不硬编码路径与权重，不另起独立编码器。
        checkpoint 缺失或加载失败时按配置降级为随机初始化并置 weights_loaded=False（L8）。
        """
        try:
            from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425
            from common.L2_0_tools.config.config_router import load_yaml_config

            cfg = (load_yaml_config("vision_production", required=False) or {}) \
                .get("vision_encoder", {}) or {}
            if not cfg.get("enabled", True):
                logger.info("视觉编码器被配置禁用（vision_production.vision_encoder.enabled=false）")
                return False

            model_type = cfg.get("model_type", "lightweight")
            image_size = int(cfg.get("image_size", 64))
            enable_decoder = bool(cfg.get("enable_decoder", True))
            enable_cache = bool(cfg.get("enable_cache", False))
            device = cfg.get("device", self.device)

            self.vision_encoder = VisionEncoderL425(
                model_type=model_type,
                device=device,
                image_size=image_size,
                enable_decoder=enable_decoder,
                enable_cache=enable_cache,
            )

            # [ss_fix1] 关闭本实例像素接口，走 checkpoint 覆盖的 input_projection 主路径
            if bool(cfg.get("disable_pixel_interface", True)):
                self.vision_encoder.pixel_interface = None

            if bool(cfg.get("attach_fusion", True)):
                self._attach_fusion_encoder(self.vision_encoder, cfg.get("fusion", {}) or {})

            self._load_vision_checkpoint(self.vision_encoder, cfg)
            self.vision_encoder.eval()
            logger.info(
                "视觉编码器初始化成功: weights_loaded=%s",
                getattr(self.vision_encoder, "weights_loaded", False),
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("视觉编码器初始化失败: %s", e)
            return False

    def _attach_fusion_encoder(self, encoder, fusion_cfg: Dict[str, Any]) -> None:
        """[ss_fix1] 挂载多视角融合编码器 + 融合投影，对齐 checkpoint fusion_encoder/fusion_proj 键。

        形状与 step_20 落盘权重对齐；挂载失败按 L8 降级（不阻断主编码路径）。
        """
        try:
            from common.L4_1_models.sensory.vision_encoder import MultiViewFusionEncoder
            fe = MultiViewFusionEncoder(
                n_views=int(fusion_cfg.get("n_views", 3)),
                in_ch=3,
                img_size=encoder.image_size,
                d_model=int(fusion_cfg.get("d_model", 256)),
                out_dim=int(fusion_cfg.get("out_dim", 1024)),
                n_heads=int(fusion_cfg.get("n_heads", 4)),
            )
            encoder.fusion_encoder = fe
            encoder.fusion_proj = torch.nn.Linear(
                fe.fuse.out_features, encoder.feature_dim)
        except Exception as e:  # noqa: BLE001
            logger.debug("fusion 编码器挂载失败(L8): %s", e)

    def _load_vision_checkpoint(self, encoder, cfg: Dict[str, Any]) -> None:
        """[ss_fix1] 配置驱动加载真实权重（复用 P902 既有加载口径：canonicalize + strict=False）。

        不硬编码 checkpoint 路径；weight_path 来自 vision_production 配置。
        加载结果写入 encoder.weight_load_stats 供取证/监控；失败按 fallback 配置降级。
        """
        weight_path = cfg.get("weight_path")
        encoder.weights_loaded = False
        encoder.weight_load_stats = {"weight_path": None, "matched_keys": 0,
                                     "ckpt_keys": 0, "unexpected_keys": [],
                                     "missing_keys": []}
        if not weight_path:
            logger.info("视觉编码器未配置 weight_path，保持随机初始化")
            return
        try:
            from common.L5_0_core.path_canon import path_canon
            p = path_canon.canonicalize(weight_path)
            if not os.path.exists(p):
                if cfg.get("fallback_random_on_missing", True):
                    logger.warning("视觉权重文件缺失，随机初始化: %s", p)
                    return
                raise FileNotFoundError(f"视觉权重文件不存在: {p}")

            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            res = encoder.load_state_dict(sd, strict=False)
            matched = set(encoder.state_dict().keys()) & set(sd.keys())
            encoder.weights_loaded = True
            encoder.weight_load_stats = {
                "weight_path": p,
                "matched_keys": len(matched),
                "ckpt_keys": len(sd),
                "unexpected_keys": list(res.unexpected_keys),
                "missing_keys": list(res.missing_keys),
            }
            logger.info(
                "视觉编码器权重已加载: %s (matched=%d/%d, unexpected=%d, missing=%d)",
                p, len(matched), len(sd),
                len(res.unexpected_keys), len(res.missing_keys),
            )
        except Exception as e:  # noqa: BLE001
            if cfg.get("fallback_random_on_missing", True):
                logger.warning("视觉权重加载失败，随机初始化: %s", e)
                encoder.weights_loaded = False
            else:
                raise

    def _init_audio(self) -> bool:
        """初始化音频（通过HAL层AudioInterface访问）"""
        try:
            from common.L0_0_adapters.hardware.audio import AudioInterface
            self.audio = AudioInterface(sample_rate=16000, channels=1)

            # 启动流式录音
            def audio_callback(audio_block, frames, time_info):
                self._audio_data_buffer.append(audio_block.copy())

            success = self.audio.start_recording(callback=audio_callback)
            if success:
                logger.info("音频初始化成功（通过HAL层，流式录音）")
            return success
        except Exception as e:
            logger.warning("音频初始化失败: %s", e)
            return False

    def _encode_audio(self, audio_data: np.ndarray) -> Optional[torch.Tensor]:
        """将音频编码为ULS表示

        使用简单统计特征（能量/频谱/过零率）作为降级方案
        """
        try:
            if audio_data is None or len(audio_data) == 0:
                return None

            # 确保是一维数组
            if audio_data.ndim > 1:
                audio_data = audio_data.mean(axis=1)

            # 统计特征
            features = []
            # 1. 能量特征
            features.append(np.sqrt(np.mean(audio_data ** 2)))  # RMS能量
            features.append(np.max(np.abs(audio_data)))  # 峰值
            features.append(np.mean(audio_data))  # 均值
            features.append(np.std(audio_data))  # 标准差

            # 2. 过零率
            zero_crossings = np.sum(np.abs(np.diff(np.sign(audio_data)))) / (2 * len(audio_data))
            features.append(zero_crossings)

            # 3. 频谱特征（简化FFT）
            if len(audio_data) >= 32:
                spectrum = np.abs(np.fft.rfft(audio_data))
                features.append(np.mean(spectrum[:8]))  # 低频能量
                features.append(np.mean(spectrum[8:16]))  # 中频能量
                features.append(np.mean(spectrum[16:]))  # 高频能量
                features.append(np.argmax(spectrum))  # 主频位置
            else:
                features.extend([0, 0, 0, 0])

            # 4. 填充到uls_dim
            feature_array = np.array(features, dtype=np.float32)
            if len(feature_array) < self.uls_dim:
                padded = np.zeros(self.uls_dim, dtype=np.float32)
                padded[:len(feature_array)] = feature_array
                feature_array = padded
            else:
                feature_array = feature_array[:self.uls_dim]

            return torch.from_numpy(feature_array).float()
        except Exception as e:
            logger.debug("音频编码失败: %s", e)
            return None

    def _encode_frame(self, frame: np.ndarray) -> Optional[torch.Tensor]:
        """将视频帧编码为ULS表示"""
        if self.vision_encoder is None:
            # 降级：使用简单的统计特征作为ULS
            return self._simple_frame_encoding(frame)

        try:
            # 预处理：resize 到 encoder 口径尺寸，归一化后展平走 encode_flat 主路径
            # （[ss_fix1] checkpoint 权重落在 input_projection/feature_projection/feature_norm，
            #  对应 encode_flat 整图展平路径；不再走未被 checkpoint 覆盖的 CNN forward 路径）
            import cv2
            img_size = int(getattr(self.vision_encoder, "image_size", 64))
            if frame.ndim == 2:
                frame = np.stack([frame] * 3, axis=-1)
            elif frame.shape[-1] == 4:
                frame = frame[..., :3]
            frame_resized = cv2.resize(frame, (img_size, img_size))
            flat = torch.from_numpy(
                frame_resized.astype(np.float32).reshape(-1)
            ).unsqueeze(0) / 255.0
            flat = flat.to(self.device)

            # 编码
            with torch.no_grad():
                features = self.vision_encoder.encode_flat(flat)
                if isinstance(features, (tuple, list)):
                    features = features[0]
                # 投影到ULS维度
                if features.shape[-1] != self.uls_dim:
                    # 简单的均值池化或线性投影
                    if features.dim() > 2:
                        features = features.mean(dim=list(range(1, features.dim() - 1)))
                    # 截断或填充到uls_dim
                    if features.shape[-1] > self.uls_dim:
                        features = features[..., :self.uls_dim]
                    else:
                        padding = torch.zeros(*features.shape[:-1], self.uls_dim - features.shape[-1])
                        features = torch.cat([features, padding], dim=-1)
                return features.squeeze(0)
        except Exception as e:
            logger.debug("视觉编码失败，使用降级编码: %s", e)
            return self._simple_frame_encoding(frame)

    def _simple_frame_encoding(self, frame: np.ndarray) -> torch.Tensor:
        """简单的帧编码（降级方案）

        使用颜色直方图和统计特征作为ULS表示
        """
        try:
            # 计算颜色统计
            mean_rgb = frame.mean(axis=(0, 1)) / 255.0
            std_rgb = frame.std(axis=(0, 1)) / 255.0

            # 计算简单的纹理特征（梯度）
            gray = np.mean(frame, axis=2)
            grad_x = np.diff(gray, axis=1).mean()
            grad_y = np.diff(gray, axis=0).mean()

            # 组合特征
            features = np.concatenate([
                mean_rgb, std_rgb,
                [grad_x, grad_y],
                np.zeros(self.uls_dim - 8)  # 填充到uls_dim
            ])
            return torch.from_numpy(features[:self.uls_dim]).float()
        except Exception:
            return torch.zeros(self.uls_dim)

    def _perception_loop(self) -> None:
        """感知主循环（后台线程）"""
        logger.info("感知引擎启动")
        self.stats["start_time"] = time.time()

        while self._running:
            try:
                loop_start = time.time()

                # 视觉采集
                if self.enable_camera and self.camera is not None and self.camera.is_opened:
                    frame = self.camera.capture_frame()
                    if frame is not None:
                        self.stats["frames_captured"] += 1

                        # 编码为ULS
                        uls = self._encode_frame(frame)
                        if uls is not None:
                            self.vision_buffer.push(uls)
                            self.stats["frames_encoded"] += 1

                            # 事件检测
                            event = self.vision_event_detector.detect(self.vision_buffer)
                            if event is not None:
                                self.stats["vision_events"] += 1
                                self._on_vision_event(event)

                # 音频采集
                if self.enable_audio and self.audio is not None and self.audio.is_recording:
                    if len(self._audio_data_buffer) > 0:
                        # 取出累积的音频数据
                        audio_blocks = self._audio_data_buffer.copy()
                        self._audio_data_buffer.clear()

                        if audio_blocks:
                            audio_data = np.concatenate(audio_blocks, axis=0)
                            self.stats["audio_frames_captured"] = self.stats.get("audio_frames_captured", 0) + 1

                            # 编码为ULS
                            audio_uls = self._encode_audio(audio_data)
                            if audio_uls is not None:
                                self.audio_buffer.push(audio_uls)
                                self.stats["audio_frames_encoded"] = self.stats.get("audio_frames_encoded", 0) + 1

                                # 事件检测
                                audio_event = self.audio_event_detector.detect(self.audio_buffer)
                                if audio_event is not None:
                                    self.stats["audio_events"] += 1
                                    self._on_audio_event(audio_event)

                # 控制帧率
                elapsed = time.time() - loop_start
                sleep_time = self.frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception as e:
                self.stats["errors"] += 1
                logger.debug("感知循环错误: %s", e)
                time.sleep(0.1)

        logger.info("感知引擎停止")

    def _on_vision_event(self, event: Dict[str, Any]) -> None:
        """视觉事件回调

        1. 发布到圆桌总线（perception.event.vision，事件驱动感知组件被唤醒）
        2. 重要事件按 P290 分片落盘（data/perception/，L8 降级）
        3. 与 P319 认知驱动存储管理器联动：加载视觉相关脑区
        """
        logger.info(
            "视觉事件: type=%s, z_score=%.2f, event_id=%d",
            event.get("type"), event.get("z_score", 0), event.get("event_id")
        )

        # 1. 圆桌总线发布（[P437B-优化点2] 事件驱动唤醒感知组件）
        self._publish_round_table("perception.event.vision", event)

        # 2. P290 分片落盘（关键感知事件持久化）
        self._persist_event("vision", event)

        # 3. 与P319认知驱动存储管理器联动：加载视觉相关脑区
        if self.cognitive_storage is not None:
            try:
                self.cognitive_storage.request_region("vision", reason=f"vision_event_{event.get('event_id')}")
            except Exception as e:
                logger.debug("认知存储联动失败: %s", e)

    def _on_audio_event(self, event: Dict[str, Any]) -> None:
        """音频事件回调

        1. 发布到圆桌总线（perception.event.audio，事件驱动感知组件被唤醒）
        2. 重要事件按 P290 分片落盘（data/perception/，L8 降级）
        3. 与 P319 认知驱动存储管理器联动：加载听觉相关脑区
        """
        logger.info(
            "音频事件: type=%s, z_score=%.2f, event_id=%d",
            event.get("type"), event.get("z_score", 0), event.get("event_id")
        )

        # 1. 圆桌总线发布（[P437B-优化点2] 事件驱动唤醒感知组件）
        self._publish_round_table("perception.event.audio", event)

        # 2. P290 分片落盘（关键感知事件持久化）
        self._persist_event("audio", event)

        # 3. 与P319认知驱动存储管理器联动：加载听觉相关脑区
        if self.cognitive_storage is not None:
            try:
                self.cognitive_storage.request_region("auditory", reason=f"audio_event_{event.get('event_id')}")
            except Exception as e:
                logger.debug("认知存储联动失败: %s", e)

    # ── [P437B-优化点2] 事件总线发布 + P290 持久化 ──

    def _publish_round_table(self, topic: str, event: Dict[str, Any]) -> None:
        """发布感知事件到圆桌总线（事件驱动唤醒感知组件）

        复用既有系统间通讯（L5_2_services/round_table）：感知域 = tianwang。
        L8 降级：圆桌不可用时不阻断感知循环。
        """
        try:
            from common.L5_2_services.round_table.space import RoundTableSpace
            from common.L1_0_definitions.types.round_table.message_types import (
                MessagePriority,
                RoundTableMessage,
            )
            rt = RoundTableSpace.get_instance()
            msg = RoundTableMessage(
                topic=topic,
                from_system="tianwang",
                payload={
                    "event_id": event.get("event_id"),
                    "event_type": event.get("type"),
                    "z_score": event.get("z_score"),
                    "timestamp": event.get("timestamp", time.time()),
                    "modality": topic.split(".")[-1],
                },
                priority=MessagePriority.HIGH,
            )
            rt.publish(msg)
        except Exception as e:
            logger.debug("圆桌发布失败(L8): %s", e)

    def _persist_event(self, modality: str, event: Dict[str, Any]) -> None:
        """按 P290 分片落盘关键感知事件（data/perception/）

        复用 tensor_shard（save_tensor_dict/safe_name），单文件 ≤500MB 硬线。
        L8 降级：落盘失败不影响感知循环。
        """
        try:
            # 落盘目录: data/perception/<modality>/event_<id>_<ts>.json
            _root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
            out_dir = os.path.join(_root, "data", "perception", modality)
            os.makedirs(out_dir, exist_ok=True)

            from common.L2_0_tools.modeling.checkpoint import tensor_shard
            payload = {
                "modality": modality,
                "event_id": event.get("event_id", 0),
                "event_type": event.get("type", ""),
                "z_score": float(event.get("z_score", 0)),
                "timestamp": float(event.get("timestamp", time.time())),
                "frame_count": self.stats.get("frames_captured", 0),
            }
            tensor_shard.save_object(
                payload, out_dir,
                prefix=tensor_shard.safe_name(
                    f"event_{event.get('event_id', 0)}"
                ),
                max_mb=500,
            )
        except Exception as e:
            logger.debug("感知事件落盘失败(L8): %s", e)

    def start(self) -> bool:
        """启动感知引擎"""
        if self._running:
            logger.warning("感知引擎已在运行")
            return False

        # 初始化组件
        if self.enable_camera:
            self._init_camera()
            self._init_vision_encoder()


        # 初始化音频
        if self.enable_audio:
            self._init_audio()
        # 启动后台线程
        self._running = True
        self._thread = threading.Thread(target=self._perception_loop, daemon=True)
        self._thread.start()
        logger.info("感知引擎已启动")
        return True

    def stop(self) -> None:
        """停止感知引擎"""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.camera is not None:
            try:
                self.camera.release()
            except Exception as e:
                logger.debug("stop 操作失败: %s", e)

        # 停止音频
        if self.audio is not None:
            try:
                self.audio.stop_recording()
                self.audio.release()
            except Exception as e:
                logger.debug("stop 操作失败: %s", e)
        logger.info("感知引擎已停止")

    def get_current_uls(self) -> Optional[torch.Tensor]:
        """获取当前最新的视觉ULS表示"""
        recent = self.vision_buffer.get_recent(1)
        return recent[0] if recent else None

    def get_vision_window(self) -> Optional[torch.Tensor]:
        """获取视觉ULS窗口"""
        return self.vision_buffer.get_window()

    def get_current_audio_uls(self) -> Optional[torch.Tensor]:
        """获取当前最新的音频ULS表示

        [P348-P1B] 与 get_current_uls（视觉）对称：供感知-认知桥接器
        按模态标准化接入认知层。音频采集未启用时缓冲为空，返回 None
        （调用方自动跳过），不影响视觉通路。
        """
        recent = self.audio_buffer.get_recent(1)
        return recent[0] if recent else None

    def get_audio_window(self) -> Optional[torch.Tensor]:
        """获取音频ULS窗口"""
        return self.audio_buffer.get_window()

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        elapsed = time.time() - self.stats["start_time"] if self.stats["start_time"] else 0
        return {
            "running": self._running,
            "frames_captured": self.stats["frames_captured"],
            "frames_encoded": self.stats["frames_encoded"],
            "vision_events": self.stats["vision_events"],
            "audio_events": self.stats["audio_events"],
            "audio_frames_captured": self.stats.get("audio_frames_captured", 0),
            "audio_frames_encoded": self.stats.get("audio_frames_encoded", 0),
            "errors": self.stats["errors"],
            "elapsed_seconds": elapsed,
            "fps": self.stats["frames_captured"] / elapsed if elapsed > 0 else 0,
            "vision_buffer_size": len(self.vision_buffer),
            "audio_buffer_size": len(self.audio_buffer),
            "camera_opened": self.camera is not None and self.camera.is_opened if self.camera else False,
            "audio_recording": self.audio is not None and self.audio.is_recording if self.audio else False,
        }

    def get_activation_report(self) -> str:
        """获取激活报告"""
        stats = self.get_stats()
        lines = [
            "=" * 50,
            "持续感知引擎状态报告",
            "=" * 50,
            f"运行状态: {'运行中' if stats['running'] else '已停止'}",
            f"运行时间: {stats['elapsed_seconds']:.1f}秒",
            f"采集帧数: {stats['frames_captured']}",
            f"编码帧数: {stats['frames_encoded']}",
            f"实际帧率: {stats['fps']:.1f} fps",
            f"视觉事件: {stats['vision_events']}",
            f"错误次数: {stats['errors']}",
            f"视觉缓冲: {stats['vision_buffer_size']}帧",
            f"音频缓冲: {stats.get('audio_buffer_size', 0)}帧",
            f"摄像头: {'已打开' if stats['camera_opened'] else '未打开'}",
            f"音频: {'录音中' if stats.get('audio_recording') else '未录音'}",
            "=" * 50,
        ]
        return "\n".join(lines)
