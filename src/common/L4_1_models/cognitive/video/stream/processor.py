# -*- coding: utf-8 -*-
"""
视频流处理器增强版 - Video Stream Processor Enhanced

核心改进：
1. ✅ 不需要截图文件 - 直接内存处理
2. ✅ CNN持续扫描视频流
3. ✅ 光流体(Optical Flow)编码 - RAFT算法
4. ✅ 持续向量化
5. ✅ 世界模型时序排列
6. ✅ 核心反馈闭环
7. ✅ 性能分析与GPU加速支持
"""
from common.L3_0_base import BaseModule

import time
import threading
import logging
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
_logger = logging.getLogger(__name__)


# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L2_0_tools.training.learn_orchestrator import get_learn_orchestrator
except ImportError as e:
    _logger.debug("processor 执行失败: %s", e)
    get_learn_orchestrator = None

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
    USE_GPU = torch.cuda.is_available()
    DEVICE = None  # 惰性解析占位，见 _resolve_video_device（避免 import 时序）
except ImportError as e:
    _logger.debug("processor 执行失败: %s", e)
    HAS_TORCH = False
    DEVICE = None
    USE_GPU = False



def _resolve_video_device():
    """惰性解析视频流默认设备 — [DeviceRole-P1 2026-08-18] 硬编码设备收口"""
    if not HAS_TORCH:
        return None
    from common.L2_0_tools.hardware.device_role import resolve_device_default
    return torch.device(resolve_device_default(None, "inference.vision_analysis"))


class OpticalFlowEncoder(BaseModule):
    """光流体编码器 - 使用RAFT算法进行光流场编码"""

    def __init__(self, flow_dim=64, use_raft=True, device="auto"):
        self.flow_dim = flow_dim
        self.use_raft = use_raft
        if device != "auto":
            self.device = device
        else:
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            self.device = resolve_device_default(None, "inference.vision_analysis")

        self._prev_frame = None
        self._flow_history = []
        self._max_history = 50

        self._raft_model = None
        self._raft_available = False

        if use_raft and HAS_TORCH:
            try:
                import os
                import torch
                from torchvision.models.optical_flow import raft_large

                ckpt_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
                cached = os.path.isdir(ckpt_dir) and any(
                    f.startswith("raft_large") for f in os.listdir(ckpt_dir)
                )
                if cached:
                    self._raft_model = raft_large(pretrained=True).to(self.device)
                    self._raft_model.eval()
                    self._raft_available = True
                    _logger.info("[OpticalFlow] RAFT GPU模式已启用")
                else:
                    _logger.info(
                        "[OpticalFlow] RAFT 权重未命中本地缓存，跳过加载（不触发下载），使用CPU模式"
                    )
            except Exception as e:
                _logger.debug("[OpticalFlow] RAFT加载失败，使用CPU模式: %s", str(e)[:40])

        self._flow_projection = np.random.randn(
            flow_dim * 2, flow_dim
        ).astype(np.float32) * 0.01
        self._normalize_projection()

    def _normalize_projection(self):
        norm = np.linalg.norm(self._flow_projection, axis=0, keepdims=True)
        mask = norm > 0
        self._flow_projection[:, mask.flatten()] /= norm[mask]

    def encode_flow(self, frame: np.ndarray) -> np.ndarray:
        """编码光流场为特征向量"""
        if frame is None or len(frame.shape) < 3:
            return np.zeros(self.flow_dim, dtype=np.float32)

        flow_field = self._compute_flow(frame)

        if flow_field is None:
            return np.zeros(self.flow_dim, dtype=np.float32)

        flow_vector = self._flow_to_vector(flow_field)
        return flow_vector

    def _compute_flow(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """计算光流场"""
        if self._prev_frame is None:
            self._prev_frame = frame
            return np.zeros((frame.shape[0], frame.shape[1], 2), dtype=np.float32)

        if self._raft_available and HAS_TORCH:
            return self._compute_raft_flow(self._prev_frame, frame)
        else:
            return self._compute_farneback_flow(self._prev_frame, frame)

    def _compute_raft_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """使用RAFT GPU计算光流"""
        try:
            from torchvision import transforms

            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Resize((520, 960))
            ])

            img1 = transform(frame1).unsqueeze(0).to(self.device)
            img2 = transform(frame2).unsqueeze(0).to(self.device)

            with torch.no_grad():
                flow = self._raft_model(img1, img2)[-1]

            flow_np = flow.squeeze().permute(1, 2, 0).cpu().numpy()
            self._prev_frame = frame2
            return flow_np

        except Exception as e:
            _logger.debug("[RAFT] 光流计算失败: %s", str(e)[:40])
            return self._compute_farneback_flow(frame1, frame2)

    def _compute_farneback_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """使用Farneback算法计算光流(CPU回退)"""
        h, w = frame1.shape[:2]
        flow = np.zeros((h, w, 2), dtype=np.float32)

        gray1 = np.mean(frame1, axis=2) if frame1.ndim == 3 else frame1
        gray2 = np.mean(frame2, axis=2) if frame2.ndim == 3 else frame2

        for y in range(1, h - 1):
            for x in range(1, w - 1):
                dy = gray2[y + 1, x] - gray1[y - 1, x]
                dx = gray2[y, x + 1] - gray1[y, x - 1]
                flow[y, x] = [dx, dy]

        self._prev_frame = frame2
        return flow

    def _flow_to_vector(self, flow_field: np.ndarray) -> np.ndarray:
        """将光流场转换为紧凑特征向量"""
        h, w = flow_field.shape[:2]

        grid_h, grid_w = 8, 8
        step_h, step_w = h // grid_h, w // grid_w

        features = []
        for i in range(grid_h):
            for j in range(grid_w):
                y_start, y_end = i * step_h, (i + 1) * step_h
                x_start, x_end = j * step_w, (j + 1) * step_w

                cell = flow_field[y_start:y_end, x_start:x_end]
                mag = np.sqrt(cell[..., 0] ** 2 + cell[..., 1] ** 2)

                features.append(np.mean(cell[..., 0]))
                features.append(np.mean(cell[..., 1]))
                features.append(np.mean(mag))
                features.append(np.std(mag))

        raw = np.array(features, dtype=np.float32)
        # [2026-10-26 修复] 原 np.pad 目标 flow_dim*2=128，但 raw 实为 64cell×4=256，
        #   pad 宽度 128-256=-128 负数 → ValueError（组件此前从未真正跑通）。
        #   正确：超出截断、不足补零，统一到 flow_dim*2 再投影。
        target = self.flow_dim * 2
        if len(raw) >= target:
            raw = raw[:target]
        else:
            raw = np.pad(raw, (0, target - len(raw)), mode="constant")[:target]

        projected = raw @ self._flow_projection
        norm = np.linalg.norm(projected)
        if norm > 0:
            projected = projected / norm

        self._flow_history.append(projected)
        if len(self._flow_history) > self._max_history:
            self._flow_history = self._flow_history[-self._max_history:]

        return projected

    def get_flow_stats(self) -> Dict[str, Any]:
        """获取光流统计信息"""
        if not self._flow_history:
            return {"flow_dim": self.flow_dim, "raft_available": self._raft_available}

        flows = np.array(self._flow_history)
        return {
            "flow_dim": self.flow_dim,
            "raft_available": self._raft_available,
            "history_length": len(self._flow_history),
            "flow_mean": np.mean(flows, axis=0),
            "flow_std": np.std(flows, axis=0),
            "avg_norm": np.mean([np.linalg.norm(f) for f in self._flow_history])
        }


class CNNVideoEncoder(nn.Module):
    """CNN视频编码器 - 持续扫描视频帧并向量化"""

    def __init__(self, input_shape=(224, 224, 3), latent_dim=256, dropout=0.1):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        with torch.no_grad():
            dummy = torch.randn(1, 3, input_shape[0], input_shape[1])
            feat_out = self.features(dummy)
            self._flatten_dim = int(np.prod(feat_out.shape[1:]))

        self.classifier = nn.Sequential(
            nn.Linear(self._flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, latent_dim),
            nn.Tanh()
        )

        if USE_GPU and HAS_TORCH:
            self.to(_resolve_video_device())
            self.half()

        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def encode_frame(self, frame: np.ndarray) -> np.ndarray:
        """将单帧图像编码为latent向量"""
        if frame is None or len(frame.shape) < 3:
            return np.zeros(self.latent_dim, dtype=np.float32)

        try:
            h, w = self.input_shape[:2]
            resized = self._resize_frame(frame, h, w)

            if USE_GPU and HAS_TORCH:
                tensor = torch.tensor(resized, dtype=torch.half, device=_resolve_video_device())
            else:
                tensor = torch.tensor(resized, dtype=torch.float32)

            tensor = tensor.permute(2, 0, 1).unsqueeze(0)

            with torch.no_grad():
                latent = self.forward(tensor)

            return latent.detach().cpu().numpy().flatten().astype(np.float32)

        except Exception as e:
            _logger.debug("[VideoEncoder] 编码失败: %s", str(e)[:60])
            return np.zeros(self.latent_dim, dtype=np.float32)

    def _resize_frame(self, frame: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """调整帧大小"""
        h, w = frame.shape[:2]
        if h == target_h and w == target_w:
            return frame / 255.0

        try:
            import cv2
            return cv2.resize(frame, (target_w, target_h)) / 255.0
        except ImportError as e:
            _logger.debug("_resize_frame 执行失败: %s", e)

        row_scale = target_h / h
        col_scale = target_w / w
        out = np.zeros((target_h, target_w, 3), dtype=np.float32)

        for i in range(target_h):
            for j in range(target_w):
                orig_i = min(h - 1, int(i / row_scale))
                orig_j = min(w - 1, int(j / col_scale))
                out[i, j] = frame[orig_i, orig_j] / 255.0

        return out


class WorldModelSequenceInjector(BaseModule):
    """世界模型序列注入器"""

    def __init__(self, latent_dim=256, flow_dim=64, seq_len=30, state_dim=128):
        self.latent_dim = latent_dim
        self.flow_dim = flow_dim
        self.seq_len = seq_len
        self.state_dim = state_dim
        self._full_input_dim = latent_dim + flow_dim

        self._transition_matrix = np.eye(state_dim) * 0.95
        for i in range(state_dim - 1):
            self._transition_matrix[i, i + 1] = 0.02
            self._transition_matrix[i + 1, i] = 0.02

        self._current_state = np.zeros(state_dim, dtype=np.float32)
        self._history = []
        self._attention_weights = np.ones(seq_len) / seq_len

        self._projection = np.random.randn(self._full_input_dim, state_dim).astype(np.float32) * 0.01
        self._normalize_projection()

    def _normalize_projection(self):
        norm = np.linalg.norm(self._projection, axis=0, keepdims=True)
        mask = norm > 0
        self._projection[:, mask.flatten()] /= norm[mask]

    def inject_sequence(self, latent_vector: np.ndarray, flow_vector: np.ndarray, timestamp: float) -> Dict[str, Any]:
        """注入latent和光流向量到世界模型"""
        latent_vector = self._resize_latent(latent_vector, self.latent_dim)
        flow_vector = self._resize_latent(flow_vector, self.flow_dim)

        combined = np.concatenate([latent_vector, flow_vector])
        projected = combined @ self._projection

        self._current_state = (
            self._current_state @ self._transition_matrix + projected * 0.1
        )

        self._history.append({
            "latent": latent_vector.copy(),
            "flow": flow_vector.copy(),
            "projected": projected.copy(),
            "state": self._current_state.copy(),
            "timestamp": timestamp
        })

        if len(self._history) > self.seq_len:
            self._history = self._history[-self.seq_len:]

        self._update_attention_weights()

        return {
            "state_vector": self._current_state.copy(),
            "state_norm": float(np.linalg.norm(self._current_state)),
            "seq_length": len(self._history),
            "attention_weights": self._attention_weights.copy(),
            "combined_dim": self._full_input_dim
        }

    def _resize_latent(self, latent: np.ndarray, target_dim: int) -> np.ndarray:
        if len(latent) < target_dim:
            result = np.zeros(target_dim, dtype=np.float32)
            result[:len(latent)] = latent
            return result
        return latent[:target_dim]

    def _update_attention_weights(self):
        n = len(self._history)
        if n == 0:
            return
        decay = 0.95
        self._attention_weights[:n] = np.array([
            decay ** (n - 1 - i) for i in range(n)
        ])
        self._attention_weights[:n] /= np.sum(self._attention_weights[:n])

    def predict_next_state(self, action: Optional[np.ndarray] = None) -> np.ndarray:
        next_state = self._current_state @ self._transition_matrix
        if action is not None:
            action_trimmed = action[:min(len(action), self.state_dim)]
            next_state[:len(action_trimmed)] += action_trimmed * 0.05
        return next_state

    def get_sequence_summary(self) -> Dict[str, Any]:
        if not self._history:
            return {"empty": True}

        latents = np.array([h["latent"] for h in self._history])
        flows = np.array([h["flow"] for h in self._history])
        states = np.array([h["state"] for h in self._history])

        return {
            "sequence_length": len(self._history),
            "latent_mean": np.mean(latents, axis=0),
            "latent_std": np.std(latents, axis=0),
            "flow_mean": np.mean(flows, axis=0),
            "flow_std": np.std(flows, axis=0),
            "state_trajectory": states,
            "current_state": self._current_state.copy(),
            "attention_weights": self._attention_weights[:len(self._history)],
            "combined_dim": self._full_input_dim
        }


class CoreFeedbackHandler(BaseModule):
    """核心反馈处理器"""

    def __init__(self, state_dim=128, feedback_dim=256):
        self.state_dim = state_dim
        self.feedback_dim = feedback_dim

        self._feedback_buffer = []
        self._max_buffer_size = 100

        self._consciousness_projection = np.random.randn(
            state_dim, feedback_dim
        ).astype(np.float32) * 0.01

    def process_feedback(self, world_model_state: Dict[str, Any]) -> Dict[str, Any]:
        state_vector = world_model_state.get("state_vector", np.zeros(self.state_dim))
        state_norm = world_model_state.get("state_norm", 0.0)

        feedback_vector = state_vector @ self._consciousness_projection

        norm = np.linalg.norm(feedback_vector)
        if norm > 0:
            feedback_vector = feedback_vector / norm

        self._feedback_buffer.append({
            "timestamp": time.time(),
            "state_vector": state_vector,
            "feedback_vector": feedback_vector,
            "state_norm": state_norm
        })

        if len(self._feedback_buffer) > self._max_buffer_size:
            self._feedback_buffer = self._feedback_buffer[-self._max_buffer_size:]

        return {
            "feedback_vector": feedback_vector,
            "state_norm": state_norm,
            "buffer_size": len(self._feedback_buffer),
            "ready_for_injection": len(self._feedback_buffer) >= 5
        }

    def inject_to_consciousness(self) -> Optional[np.ndarray]:
        if len(self._feedback_buffer) < 5:
            return None

        recent = self._feedback_buffer[-10:]
        feedback_stack = np.array([f["feedback_vector"] for f in recent])
        avg_feedback = np.mean(feedback_stack, axis=0)

        try:
            if get_learn_orchestrator is None:
                raise ImportError("get_learn_orchestrator 不可用")
            orch = get_learn_orchestrator()
            conscious = getattr(orch, "_consciousness", None)

            if conscious is not None:
                conscious.update(avg_feedback, residual=True, residual_weight=0.2)
                _logger.debug("[Feedback] 已注入意识空间")
                return avg_feedback

        except Exception as e:
            _logger.debug("[Feedback] 意识注入失败: %s", str(e)[:60])

        return avg_feedback


class VideoStreamProcessor(BaseModule):
    """视频流处理器 - 整合CNN编码、光流体编码、世界模型注入、核心反馈"""

    def __init__(self, source_type="browser", latent_dim=256, flow_dim=64, seq_len=30, use_gpu=None):
        super().__init__(name='VideoStreamProcessor')
        self.source_type = source_type
        self.latent_dim = latent_dim
        self.flow_dim = flow_dim
        self.seq_len = seq_len
        self.use_gpu = use_gpu if use_gpu is not None else USE_GPU

        self._encoder = CNNVideoEncoder(latent_dim=latent_dim) if HAS_TORCH else None
        self._flow_encoder = OpticalFlowEncoder(flow_dim=flow_dim, use_raft=self.use_gpu)
        self._world_model = WorldModelSequenceInjector(
            latent_dim=latent_dim, flow_dim=flow_dim, seq_len=seq_len
        )
        self._feedback_handler = CoreFeedbackHandler()

        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        self._latest_frame = None
        self._latest_latent = np.zeros(latent_dim, dtype=np.float32)
        self._latest_flow = np.zeros(flow_dim, dtype=np.float32)
        self._frame_count = 0
        self._last_inject_time = 0.0
        self._inject_interval_s = 1.0

        self._browser_page = None
        self._stream_source = None

        self._perf_stats = {
            "total_frames": 0,
            "total_time": 0.0,
            "frame_times": [],
            "avg_fps": 0.0,
            "encoder_time": [],
            "flow_time": [],
            "world_model_time": [],
            "max_frames": 0,
            "max_duration_s": 0.0,
            "gpu_used": self.use_gpu and HAS_TORCH and torch.cuda.is_available()
        }

        _logger.info("[VideoStreamProcessor] 初始化完成 (GPU: %s)", self._perf_stats["gpu_used"])

    def set_browser_source(self, page):
        self._browser_page = page

    def set_stream_source(self, source_func):
        self._stream_source = source_func

    def start(self):
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._processing_loop, daemon=True, name="video_stream_processor"
        )
        self._thread.start()
        _logger.info("[VideoStreamProcessor] 视频流处理已启动")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

        self._compute_performance_stats()
        _logger.info("[VideoStreamProcessor] 视频流处理已停止")

    def _processing_loop(self):
        while self._running:
            try:
                frame_start = time.time()
                frame = self._capture_frame()

                if frame is not None:
                    self._process_frame(frame)

                frame_time = time.time() - frame_start
                self._perf_stats["frame_times"].append(frame_time)

                if len(self._perf_stats["frame_times"]) > 100:
                    self._perf_stats["frame_times"] = self._perf_stats["frame_times"][-100:]

            except Exception as e:
                _logger.debug("[VideoStreamProcessor] 循环异常: %s", str(e)[:80])
            time.sleep(0.03)

    def _capture_frame(self) -> Optional[np.ndarray]:
        if self._browser_page and hasattr(self._browser_page, "screenshot"):
            try:
                screenshot_bytes = self._browser_page.screenshot(
                    type="png", timeout=5000
                )
                return self._bytes_to_frame(screenshot_bytes)
            except Exception as e:
                _logger.warning("_capture_frame 执行失败: %s", e)

        if self._stream_source:
            try:
                return self._stream_source()
            except Exception as e:
                _logger.warning("_capture_frame 执行失败: %s", e)

        return None

    def _bytes_to_frame(self, bytes_data) -> np.ndarray:
        try:
            import io
            from PIL import Image
            img = Image.open(io.BytesIO(bytes_data))
            return np.array(img)
        except Exception as e:
            _logger.warning("_bytes_to_frame 执行失败: %s", e)

        try:
            import cv2
            buf = np.frombuffer(bytes_data, dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception as e:
            _logger.warning("_bytes_to_frame 执行失败: %s", e)

        return None

    def _process_frame(self, frame: np.ndarray):
        self._latest_frame = frame
        self._frame_count += 1

        if self._encoder:
            enc_start = time.time()
            latent = self._encoder.encode_frame(frame)
            self._perf_stats["encoder_time"].append(time.time() - enc_start)
            self._latest_latent = latent

        flow_start = time.time()
        flow_vector = self._flow_encoder.encode_flow(frame)
        self._perf_stats["flow_time"].append(time.time() - flow_start)
        self._latest_flow = flow_vector

        wm_start = time.time()
        world_result = self._world_model.inject_sequence(latent, flow_vector, time.time())
        self._perf_stats["world_model_time"].append(time.time() - wm_start)

        now = time.time()
        if now - self._last_inject_time >= self._inject_interval_s:
            self._last_inject_time = now
            feedback_result = self._feedback_handler.process_feedback(world_result)

            if feedback_result.get("ready_for_injection"):
                self._feedback_handler.inject_to_consciousness()

            _logger.debug(
                "[VideoStream] frame=%d norm=%.3f seq=%d flow_raft=%s",
                self._frame_count,
                world_result.get("state_norm", 0),
                world_result.get("seq_length", 0),
                self._flow_encoder._raft_available
            )

    def _compute_performance_stats(self):
        if self._perf_stats["frame_times"]:
            self._perf_stats["avg_fps"] = 1.0 / np.mean(self._perf_stats["frame_times"])
            self._perf_stats["total_frames"] = self._frame_count
            self._perf_stats["total_time"] = np.sum(self._perf_stats["frame_times"])

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            seq_summary = self._world_model.get_sequence_summary()
            flow_stats = self._flow_encoder.get_flow_stats()

            return {
                "running": self._running,
                "frame_count": self._frame_count,
                "latest_latent": self._latest_latent.copy(),
                "latest_flow": self._latest_flow.copy(),
                "world_model_summary": seq_summary,
                "flow_stats": flow_stats,
                "encoder_ready": self._encoder is not None,
                "source_type": self.source_type,
                "gpu_available": self._perf_stats["gpu_used"],
                "performance": self.get_performance_stats()
            }

    def get_performance_stats(self) -> Dict[str, Any]:
        self._compute_performance_stats()

        encoder_times = self._perf_stats["encoder_time"]
        flow_times = self._perf_stats["flow_time"]
        wm_times = self._perf_stats["world_model_time"]

        return {
            "avg_fps": self._perf_stats["avg_fps"],
            "total_frames": self._perf_stats["total_frames"],
            "total_time_s": self._perf_stats["total_time"],
            "encoder_avg_ms": np.mean(encoder_times) * 1000 if encoder_times else 0,
            "flow_avg_ms": np.mean(flow_times) * 1000 if flow_times else 0,
            "world_model_avg_ms": np.mean(wm_times) * 1000 if wm_times else 0,
            "gpu_used": self._perf_stats["gpu_used"],
            "max_frames": self._perf_stats["max_frames"],
            "max_duration_s": self._perf_stats["max_duration_s"],
            "estimated_video_length_min": (self._frame_count / self._perf_stats["avg_fps"]) / 60 if self._perf_stats["avg_fps"] > 0 else 0
        }

    def predict_next(self) -> np.ndarray:
        return self._world_model.predict_next_state()

    def estimate_processing_capability(self, video_duration_min: float = 60) -> Dict[str, Any]:
        """估计处理能力"""
        fps = self._perf_stats["avg_fps"] if self._perf_stats["avg_fps"] > 0 else 15.0

        total_frames = int(video_duration_min * 60 * fps)
        memory_estimate_mb = total_frames * (self.latent_dim + self.flow_dim) * 4 / (1024 * 1024)

        return {
            "video_duration_min": video_duration_min,
            "estimated_frames": total_frames,
            "estimated_memory_mb": memory_estimate_mb,
            "recommended_seq_len": min(30, max(10, int(fps * 2))),
            "gpu_available": self._perf_stats["gpu_used"],
            "expected_fps": fps,
            "estimated_time_s": total_frames / fps,
            "can_process": memory_estimate_mb < 2000
        }


__all__ = [
    "OpticalFlowEncoder",
    "CNNVideoEncoder",
    "WorldModelSequenceInjector",
    "CoreFeedbackHandler",
    "VideoStreamProcessor",
]
