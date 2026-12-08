# -*- coding: utf-8 -*-
"""
视频感知桥接 — 将 VideoStreamProcessor 替换截图管道接入系统启动链

核心职责:
  1. 创建并管理 VideoStreamProcessor 生命周期
  2. 提供桌面/屏幕源适配器 (非 browser 模式)  
  3. 将 CNN→世界模型→意识反馈闭环挂入 SystemOrchestrator

架构:
  ScreenCapture (截图)     VideoStreamProcessor (光流体)
  ─────────────────────     ─────────────────────────────
  离散截帧, 无时态记忆       CNN持续扫描, 时序注入世界模型
  裸像素下采样→256D          CNN Encoder→256D latent
  每5秒一次                  50ms循环, ~20fps
  单帧注入意识矩阵            30帧序列+转移矩阵+注意力→意识

用法:
  bridge = VideoPerceptionBridge()
  bridge.start(source_type="desktop")  # 从桌面屏幕捕获
  # 或
  bridge.start(source_type="browser", page=playwright_page)  # 从浏览器捕获
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

_logger = get_logger("video_perception_bridge")


class DesktopStreamSource(BaseModule):
    """桌面流源 — 替代截图，用 mss 提供连续帧给 VideoStreamProcessor"""

    def __init__(self, capture_interval_s: float = 0.05):
        self._capture_interval_s = capture_interval_s
        self._sct = None
        self._mss_available = False
        self._width = 1920
        self._height = 1080
        self._init()

    def _init(self):
        try:
            import mss
            self._sct = mss.mss()
            if len(self._sct.monitors) > 1:
                monitor = self._sct.monitors[1]
                self._width = monitor['width']
                self._height = monitor['height']
            self._mss_available = True
            _logger.info("[DesktopSource] mss 桌面捕获就绪: %dx%d",
                         self._width, self._height)
        except ImportError as e:
            _logger.debug("_init 执行失败: %s", e)
            _logger.warning("[DesktopSource] mss 未安装，使用零矩阵回退")
        except Exception as e:
            _logger.error("[DesktopSource] 初始化失败: %s", e)

    def capture(self) -> Optional[np.ndarray]:
        """捕获一帧桌面图像"""
        if not self._mss_available or self._sct is None:
            return None

        try:
            monitor = (self._sct.monitors[1]
                       if len(self._sct.monitors) > 1
                       else self._sct.monitors[0])
            screenshot = self._sct.grab(monitor)
            frame = np.array(screenshot)
            if frame.shape[2] == 4:  # BGRA → BGR
                frame = frame[:, :, :3]
            return frame
        except Exception as e:
            _logger.debug("[DesktopSource] 捕获失败: %s", e)
            return None

    @property
    def resolution(self) -> tuple:
        return (self._width, self._height)

    @property
    def available(self) -> bool:
        return self._mss_available

    def close(self):
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception as e:
                _logger.warning("close 执行失败: %s", e)
            self._sct = None


class VideoPerceptionBridge(BaseModule):
    """视频感知桥接 — 管理 PerceptionSystemAdapter + VideoStreamProcessor 生命周期

    v4.3 升级:
      - 主引擎: PerceptionSystemAdapter (CNN+光流+LSTM+意识空间 闭环)
      - 回退引擎: VideoStreamProcessor (原有桌面截图)
      - 自动注入: set_model() → trunk.encode_sensory()
      - 自动训练: set_trainer() → trainer.train_sensory_epoch()
    """

    def __init__(self):
        self._processor: Any = None       # 旧引擎 (回退用)
        self._adapter: Any = None         # 新引擎 (PerceptionSystemAdapter)
        self._desktop_source: Optional[DesktopStreamSource] = None
        self._running = False
        self._source_type: str = "desktop"
        self._use_new_adapter = False
        self._stats: Dict[str, Any] = {
            "frame_count": 0,
            "injections": 0,
            "started_at": 0,
            "source_type": "",
            "encoder_ready": False,
            "adapter_ready": False,
            "model_attached": False,
        }

    # ── 生命周期 ──

    def start(self, source_type: str = "desktop",
              browser_page: Any = None,
              stream_func: Any = None,
              latent_dim: int = 256,
              seq_len: int = 30,
              use_camera: bool = False) -> bool:
        """启动视频感知管道

        Args:
            source_type: "desktop"/"browser"/"camera" (camera 仅新引擎支持)
            browser_page: 浏览器页面对象
            stream_func: 自定义帧源函数
            latent_dim: latent 维度
            seq_len: 世界模型序列长度
            use_camera: 是否启用摄像头 (仅新引擎)

        Returns:
            True 表示成功启动
        """
        if self._running:
            _logger.warning("[VideoBridge] 已经在运行中")
            return True

        self._source_type = source_type

        # ── 优先使用新引擎: PerceptionSystemAdapter ──
        try:
            from common.L4_0_engines.research.perception.system_adapter import (
                get_perception_adapter,
            )

            self._adapter = get_perception_adapter(latent_dim=latent_dim)

            # [P509] 感知多源统一：从配置读默认模式 + 是否纳入摄像头（摄像头也走统一引擎）
            default_mode = "screen"
            enable_cam = bool(use_camera)
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _cfg = load_yaml_config("model_cognitive_perception_multi_source")
                _seg = (_cfg or {}).get("perception_multi_source", _cfg or {}) or {}
                _dm = _seg.get("default_mode", "screen")
                if _dm in ("screen", "multi", "full"):
                    default_mode = _dm
                enable_cam = enable_cam or bool(_seg.get("enable_camera", False))
            except Exception as e:
                _logger.warning("start 执行失败: %s", e)

            if source_type == "camera" or use_camera:
                self._adapter.start(
                    mode="multi" if default_mode in ("multi", "full") else "camera",
                    enable_camera=True, enable_screen=True,
                )
            elif source_type in ("desktop", "browser", "screen"):
                self._adapter.start(
                    mode=default_mode if default_mode in ("screen", "multi", "full") else "screen",
                    enable_camera=enable_cam, enable_screen=True,
                )
            else:
                self._adapter.start(mode="multi", enable_camera=enable_cam, enable_screen=True)

            self._use_new_adapter = True
            self._running = True
            self._stats.update({
                "started_at": time.time(),
                "source_type": source_type,
                "adapter_ready": True,
                "encoder_ready": True,
            })

            _logger.info(
                "[VideoBridge] ✅ 新引擎启动 | mode=%s adapter=%s",
                self._adapter.mode,
                "✓" if self._adapter.is_running else "✗",
            )
            return True

        except ImportError as e:
            _logger.debug("start 执行失败: %s", e)
            _logger.info("[VideoBridge] PerceptionSystemAdapter 未就绪, 回退旧引擎")
        except Exception as e:
            _logger.warning("[VideoBridge] 新引擎启动失败: %s, 回退旧引擎", str(e)[:80])

        # ── 回退: VideoStreamProcessor (旧引擎) ──
        try:
            from common.L4_1_models.cognitive.video.stream.processor import (
                VideoStreamProcessor,
            )

            self._processor = VideoStreamProcessor(
                source_type=source_type,
                latent_dim=latent_dim,
                seq_len=seq_len,
            )

            if source_type in ("desktop", "screen"):
                self._desktop_source = DesktopStreamSource()
                if self._desktop_source.available:
                    self._processor.set_stream_source(
                        self._desktop_source.capture
                    )
                else:
                    _logger.warning("[VideoBridge] 桌面源不可用")
            elif source_type == "browser" and browser_page is not None:
                self._processor.set_browser_source(browser_page)
            elif stream_func is not None:
                self._processor.set_stream_source(stream_func)

            self._processor.start()
            self._running = True
            self._stats["started_at"] = time.time()
            self._stats["source_type"] = source_type
            self._stats["encoder_ready"] = (
                self._processor._encoder is not None
            )
            self._use_new_adapter = False

            _logger.info(
                "[VideoBridge] ✅ 旧引擎启动 | 源:%s encoder:%s",
                source_type, self._stats["encoder_ready"],
            )
            return True

        except ImportError as e:
            _logger.error("[VideoBridge] 旧引擎导入失败: %s", e)
            return False
        except Exception as e:
            _logger.error("[VideoBridge] 启动失败: %s", e)
            return False

    def stop(self):
        """停止视频感知管道"""
        self._running = False

        if self._adapter is not None:
            self._adapter.stop()
            self._adapter = None

        if self._processor is not None:
            try:
                self._processor.stop()
            except Exception as e:
                _logger.warning("stop 执行失败: %s", e)
        if self._desktop_source is not None:
            self._desktop_source.close()
            self._desktop_source = None
        self._processor = None
        _logger.info("[VideoBridge] 已停止")

    # ── 主模型关联 (v4.3 新增) ──

    def set_model(self, trunk_model: Any) -> bool:
        """关联主干模型 — 感知向量注入 encode_sensory()"""
        if self._adapter is not None:
            return self._adapter.set_model(trunk_model)
        return False

    def set_trainer(self, trainer: Any) -> bool:
        """关联训练器 — 感知向量用于 train_sensory_epoch()"""
        if self._adapter is not None:
            return self._adapter.set_trainer(trainer)
        return False

    def get_sensory_vector(self) -> Optional[Any]:
        """获取 256 维感知向量 — 供主系统调用

        优先从新引擎(PerceptionSystemAdapter)获取，回退到旧引擎(VideoStreamProcessor)的 _latest_latent。
        """
        if self._adapter is not None:
            return self._adapter.get_sensory_vector()

        if self._processor is not None:
            try:
                state = self._processor.get_state()
                latest = state.get("latest_latent")
                if latest is not None and np.any(latest):
                    return np.array(latest, dtype=np.float32)
            except Exception as e:
                _logger.warning("get_sensory_vector 执行失败: %s", e)

        return None

    def get_latest_frame(self) -> Optional[Any]:
        """获取最新捕获的屏幕帧 (numpy BGR) — 供前端虚拟屏推送 (v7.1)"""
        if self._adapter is not None:
            return self._adapter._screen_frame
        if self._processor is not None:
            return getattr(self._processor, '_latest_frame', None)
        return None

    # ── 状态查询 ──

    def get_status(self) -> Dict[str, Any]:
        """获取当前状态"""
        if self._use_new_adapter and self._adapter is not None:
            adapter_status = self._adapter.get_status()
            return {
                "running": self._running,
                "engine": "perception_adapter",
                **adapter_status,
            }

        if self._processor is not None:
            try:
                proc_state = self._processor.get_state()
                self._stats["frame_count"] = proc_state.get("frame_count", 0)
                self._stats["encoder_ready"] = proc_state.get("encoder_ready", False)
            except Exception as e:
                _logger.warning("get_status 执行失败: %s", e)

        return {
            "running": self._running,
            "engine": "video_stream_processor",
            **self._stats,
        }

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def processor(self):
        """获取底层处理器"""
        return self._processor

    @property
    def adapter(self):
        """获取 PerceptionSystemAdapter"""
        return self._adapter


# ── 全局单例 ──

_video_bridge_instance: Optional[VideoPerceptionBridge] = None


def get_video_perception_bridge() -> VideoPerceptionBridge:
    """获取 VideoPerceptionBridge 单例"""
    global _video_bridge_instance
    if _video_bridge_instance is None:
        _video_bridge_instance = VideoPerceptionBridge()
    return _video_bridge_instance


def reset_video_bridge():
    """重置单例（用于测试/重载）"""
    global _video_bridge_instance
    if _video_bridge_instance is not None:
        _video_bridge_instance.stop()
    _video_bridge_instance = None


__all__ = [
    "VideoPerceptionBridge",
    "DesktopStreamSource",
    "get_video_perception_bridge",
    "reset_video_bridge",
]
