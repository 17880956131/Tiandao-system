# -*- coding: utf-8 -*-
"""
感知系统适配器 — 核心类

组成结构（按语义边界）：
  perception_adapter_core.py     ← 核心 API + 生命周期 + 感知源管理
  perception_adapter_pipeline.py ← PerceptionPipelineMixin（注入/训练/工作循环）
  perception_system_adapter.py   ← 单例工厂 + 全局入口
  camera_source_wrapper.py       ← 摄像头感知源封装
  screen_source_wrapper.py       ← 屏幕感知源封装
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L4_0_engines.vision.camera.source.wrapper import CameraSourceWrapper
from common.L4_0_engines.vision.screen.source.wrapper import ScreenSourceWrapper
from common.L4_0_engines.vision.sources.camera_source import PerceptionMode
from common.L4_0_engines.pipelines.perception.stats import PerceptionStats
from common.L4_0_engines.cognitive.perception.adapters.pipeline import PerceptionPipelineMixin

_logger = get_logger("perception.adapter")


class PerceptionSystemAdapter(PerceptionPipelineMixin):
    """
    感知系统适配器 — 系统级感知管道

    职责：
      1. 管理多源感知（摄像头+屏幕）
      2. 驱动 ContinuousVideoUnderstanding 进行特征提取（CNN+光流+LSTM）
      3. 输出 256 维感知向量到主系统
      4. 将感知向量注入主干模型训练循环
      5. 维护感知状态统计

    管线方法由 PerceptionPipelineMixin 提供：
      inject_to_model / train_with_sensory / _worker_loop / _normalize_to_dim
    """

    def __init__(self, latent_dim: int = 256):
        self._latent_dim = latent_dim
        self._injection_interval = 2.0

        self._camera_source: Optional[CameraSourceWrapper] = None
        self._screen_source: Optional[ScreenSourceWrapper] = None
        self._video_understanding: Optional[Any] = None

        self._trunk_model: Any = None
        self._trainer_ref: Any = None

        self._running = False
        self._mode = PerceptionMode.CAMERA_ONLY
        self._worker_thread: Optional[threading.Thread] = None
        self._stats = PerceptionStats()

        self._latest_sensory: np.ndarray = np.zeros(latent_dim, dtype=np.float32)
        self._sensory_lock = threading.Lock()

        self._camera_frame: Optional[np.ndarray] = None
        self._screen_frame: Optional[np.ndarray] = None

        # [P509] 感知多源统一配置 + 源语义标记 + 深度通道
        self._latest_sources: str = "none"   # screen|camera|mixed
        self._source_tag: bool = True
        self._fusion_weight: float = 0.5     # 屏幕源占比（weighted 均值）
        self._use_depth: bool = False        # 光流+深度统一：use_depth 启用深度通道（需 ContinuousVideoUnderstanding）
        self._depth_estimator: str = ""      # 标准深度估计器模块路径（空=内置降级灰度反比兜底）
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _cfg = load_yaml_config("model_cognitive_perception_multi_source")
            _seg = (_cfg or {}).get("perception_multi_source", _cfg or {}) or {}
            self._source_tag = bool(_seg.get("source_tag", True))
            self._fusion_weight = float(_seg.get("screen_weight", 0.5))
            self._use_depth = bool(_seg.get("use_depth", False))
            self._depth_estimator = str(_seg.get("depth_estimator", "") or "").strip()
            _logger.info("[PerceptionAdapter] P509 多源配置: source_tag=%s screen_weight=%.2f use_depth=%s depth_estimator=%s",
                         self._source_tag, self._fusion_weight, self._use_depth,
                         self._depth_estimator or "(内置降级)")
        except Exception as _e:
            _logger.debug("[PerceptionAdapter] 多源配置读取失败: %s", str(_e)[:60])

        # [P579] 流式检测语义通道：读 streaming_vision_detection 配置（默认 enabled=false 零回归）
        self._detection_enabled: bool = False
        self._detection_conf_thresh: float = 0.4
        self._detection_dim: int = 88
        self._detector_chain: Optional[Any] = None   # YOLOVisionChain（懒加载，第三方权重当数据）
        self._detection_last: Dict[str, Any] = {}   # 供 get_detection_state() 复核
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _dc = load_yaml_config("model_cognitive_streaming_vision_detection", required=False)
            _dseg = (_dc or {}).get("streaming_vision_detection", _dc or {}) or {}
            self._detection_enabled = bool(_dseg.get("enabled", False))
            self._detection_conf_thresh = float(_dseg.get("confidence_thresh", 0.4))
            self._detection_dim = int(_dseg.get("detection_dim", 88))
            _logger.info("[PerceptionAdapter] P579 检测语义通道: enabled=%s conf=%.2f dim=%d",
                         self._detection_enabled, self._detection_conf_thresh, self._detection_dim)
        except Exception as _e:
            _logger.debug("[PerceptionAdapter] 检测配置读取失败(默认关): %s", str(_e)[:60])

        _logger.info("[PerceptionAdapter] 初始化完成 (dim=%d)", latent_dim)

    def _on_pool_frame(self, sensor_frame):
        """[P494] 订阅回调：收到 pool_frame → 更新感知帧缓冲（真接上）。

        感知订阅配置声明了该回调但类未实现 → 订阅失败 warning（写了≠接上）。
        """
        try:
            data = getattr(sensor_frame, "data", None)
            if data is not None:
                self._camera_frame = data
        except Exception as e:
            _logger.warning("_on_pool_frame 执行失败: %s", e)

    def _init_detector_chain(self):
        """[P579] 懒加载 YOLOVisionChain（仅 CVU 路径激活且检测开关开时调用）。

        第三方 .pt 权重当数据走推理路径；无权重/ultralytics 缺失时链自身降级 cv_fallback。
        L8：任何异常 → self._detector_chain=None，本帧检测通道静默跳过（不 crash）。
        """
        if not self._detection_enabled:
            return
        try:
            from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
            self._detector_chain = YOLOVisionChain(
                confidence_thresh=self._detection_conf_thresh,
                auto_weights=True, render=False,
            )
            wname = getattr(self._detector_chain, "_weight_name", "") or "auto/cv_fallback"
            _logger.info("[PerceptionAdapter] P579 检测器就绪 (weight=%s)", wname)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("[PerceptionAdapter] P579 检测器加载失败(检测通道降级): %s", str(e)[:80])
            self._detector_chain = None

    def _detect_dicts(self, frame: Optional[np.ndarray]):
        """[P579] 取单帧检测 dict 列表；失败/无检测器返回空列表（L8 不 crash）。"""
        if self._detector_chain is None or frame is None:
            return []
        try:
            dets = self._detector_chain.detect(frame)
            det_dicts = [d.to_dict() for d in dets] if dets else []
            # 记录可复核状态（真实消费证据）
            wname = getattr(self._detector_chain, "_weight_name", "") or "cv_fallback"
            self._detection_last = {
                "detection_count": len(det_dicts),
                "weight_name": wname,
                "classes": [d.get("label") for d in det_dicts[:5]],
            }
            return det_dicts
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("[PerceptionAdapter] detect 失败: %s", str(e)[:60])
            return []

    def get_detection_state(self) -> Dict[str, Any]:
        """[P579] 暴露检测通道状态（供 HUD / 真实消费证据复核）。"""
        return {
            "detection_enabled": self._detection_enabled,
            "detector_ready": self._detector_chain is not None,
            "cvu_with_detection": (
                self._video_understanding is not None
                and getattr(getattr(self._video_understanding, "_config", None),
                             "use_detection_semantics", False)
            ),
            "last": dict(self._detection_last),
        }

    def start(self, mode: str = "camera",
              enable_camera: bool = True,
              enable_screen: bool = True) -> bool:
        if self._running:
            _logger.warning("[PerceptionAdapter] 已经在运行中")
            return True

        mode_mapping = {
            "camera": PerceptionMode.CAMERA_ONLY,
            "screen": PerceptionMode.SCREEN_ONLY,
            "multi": PerceptionMode.MULTI_SENSOR,
            "full": PerceptionMode.FULL_PIPELINE,
        }
        self._mode = mode_mapping.get(mode, PerceptionMode.CAMERA_ONLY)

        _logger.info("[PerceptionAdapter] 启动感知系统 (mode=%s)", self._mode)

        use_camera = enable_camera and self._mode in [
            PerceptionMode.CAMERA_ONLY, PerceptionMode.MULTI_SENSOR, PerceptionMode.FULL_PIPELINE,
        ]
        use_screen = enable_screen and self._mode in [
            PerceptionMode.SCREEN_ONLY, PerceptionMode.MULTI_SENSOR, PerceptionMode.FULL_PIPELINE,
        ]

        if use_camera:
            self._camera_source = CameraSourceWrapper()
        if use_screen:
            self._screen_source = ScreenSourceWrapper()

        try:
            # 优先使用金字塔中已注册的视觉编码器（VisionEncoder / VisualSpikeTrain）
            from common.L4_1_models.sensory.vision_encoder import VisionEncoder
            # [P512] L425 真实签名无 input_dim/latent_dim（image_size 为尺寸参数）；
            # 强制 CPU：规避 Intel Arc XPU 首次推理卡死（曾致心跳停+watchdog 重启循环）
            self._video_understanding = VisionEncoder(image_size=224, device="cpu")
            _logger.info("[PerceptionAdapter] VisionEncoder 就绪 (金字塔视觉编码器)")
        except Exception as e1:
            _logger.debug("[PerceptionAdapter] VisionEncoder 不可用: %s", e1)
            try:
                from common.L3_0_base.vision_core.continuous.video.understanding import (
                    ContinuousVideoUnderstanding,
                )
                from common.L1_0_definitions.types.vision.video.understanding.config import (
                    VideoUnderstandingConfig,
                )
                config = VideoUnderstandingConfig(
                    resize_width=224, resize_height=224,
                    feature_dim=self._latent_dim, use_optical_flow=True,
                    use_depth=self._use_depth,  # [P509] 光流+深度统一（默认 false 零回归）
                    depth_estimator=self._depth_estimator,  # [P509] 标准深度估计器（空=内置降级兜底）
                    # [P579] 检测语义通道（enabled 时才开；默认关零回归）
                    use_detection_semantics=self._detection_enabled,
                    detection_dim=self._detection_dim,
                )
                self._video_understanding = ContinuousVideoUnderstanding(config)
                _logger.info("[PerceptionAdapter] ContinuousVideoUnderstanding 就绪 (use_depth=%s, use_detection_semantics=%s)",
                             self._use_depth, self._detection_enabled)
                # [P579] 懒加载检测器（CVU 路径激活时才建；失败 L8 降级）
                self._init_detector_chain()
            except Exception as e2:
                _logger.warning("[PerceptionAdapter] 视频理解不可用: %s — 仅做帧采集", str(e2)[:80])
                # 不return False — 屏幕捕获仍然可用
                self._video_understanding = None

        has_source = (
            (self._camera_source is not None and self._camera_source.available) or
            (self._screen_source is not None and self._screen_source.available)
        )
        if not has_source:
            _logger.warning("[PerceptionAdapter] 无可用感知源，将以零向量模式运行")

        self._running = True
        self._stats.start_time = time.time()
        self._stats.mode = self._mode

        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="perception-worker",
        )
        self._worker_thread.start()

        _logger.info("[PerceptionAdapter] 启动成功 | 摄像头=%s 屏幕=%s 维度=%d",
                     self._camera_source.available if self._camera_source else False,
                     self._screen_source.available if self._screen_source else False,
                     self._latent_dim)
        return True

    def stop(self):
        self._running = False

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=3.0)
            self._worker_thread = None

        if self._camera_source is not None:
            self._camera_source.close()
            self._camera_source = None

        if self._screen_source is not None:
            self._screen_source.close()
            self._screen_source = None

        self._video_understanding = None
        _logger.info("[PerceptionAdapter] 已停止 | 总帧数=%d 注入次数=%d",
                     self._stats.total_frames, self._stats.model_injections)

    def set_model(self, trunk_model: Any) -> bool:
        self._trunk_model = trunk_model

        if trunk_model is None:
            _logger.warning("[PerceptionAdapter] 主干模型为 None")
            return False

        has_encode = hasattr(trunk_model, 'encode_sensory')
        has_forward = hasattr(trunk_model, 'forward')
        _logger.info("[PerceptionAdapter] 主干模型关联: encode_sensory=%s forward=%s",
                     has_encode, has_forward)
        return has_encode or has_forward

    def set_trainer(self, trainer: Any) -> bool:
        self._trainer_ref = trainer

        if trainer is None:
            _logger.warning("[PerceptionAdapter] 训练器为 None")
            return False

        has_sensory_train = hasattr(trainer, 'train_sensory_epoch')
        _logger.info("[PerceptionAdapter] 训练器关联: train_sensory_epoch=%s", has_sensory_train)
        return has_sensory_train

    def get_sensory_vector(self) -> np.ndarray:
        with self._sensory_lock:
            return self._latest_sensory.copy()

    def get_sensory_sources(self) -> str:
        """[P509] 返回当前感知向量的源语义标记: screen|camera|mixed"""
        with self._sensory_lock:
            return self._latest_sources

    def get_sensory_tensor(self) -> Any:
        try:
            import torch
            vec = self.get_sensory_vector()
            return torch.from_numpy(vec).float().unsqueeze(0)
        except ImportError as e:
            _logger.debug("get_sensory_tensor 执行失败: %s", e)
            _logger.debug("[PerceptionAdapter] PyTorch 不可用")
            return None

    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "mode": self._mode,
            "camera_available": (
                self._camera_source.available if self._camera_source else False
            ),
            "screen_available": (
                self._screen_source.available if self._screen_source else False
            ),
            "model_attached": self._trunk_model is not None,
            "trainer_attached": self._trainer_ref is not None,
            "total_frames": self._stats.total_frames,
            "camera_frames": self._stats.camera_frames,
            "screen_frames": self._stats.screen_frames,
            "model_injections": self._stats.model_injections,
            "coherence": round(float(self._stats.coherence_level), 4),
            "entropy": round(float(self._stats.entropy_level), 4),
            "latent_norm": round(float(self._stats.avg_latent_norm), 4),
            "fps": round(float(self._stats.fps), 1),
            "latent_dim": self._latent_dim,
            "frame_count": self._stats.total_frames,
            "encoder_ready": self._video_understanding is not None,
            "source_tag": self._latest_sources,
        }
