# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
#!/usr/bin/env python3
"""
DualCameraScreenLearner — 双摄像头屏幕学习系统

双摄像头方案：
  摄像头1 (内置) → 信息获取路：看屏幕内容 → 视觉编码 → 认知矩阵 → 概念流解码器
  摄像头2 (外接) → 监督路：  同一屏幕的另一个视角 → 视觉编码 → 对比学习信号

核心思想：
  两个摄像头看同一个屏幕，从不同角度获得同一语义的两种"视图"。
  通过对比损失让两个视图的语义编码在认知矩阵中趋于一致，
  同时驱动概念流解码器生成与视觉内容匹配的语言描述。

这就是你的架构里的"双眼视觉系统"：
  - 左眼（信息眼）：获取外部信息
  - 右眼（监督眼）：提供学习信号
  - 视交叉（chiasm）：两路编码在认知矩阵中融合
  - 视觉皮层（concept decoder）：解码为语言
"""

import sys
import os
import time
import threading
import logging
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, field
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

_logger = logging.getLogger("DualCameraLearner")


@dataclass
class CameraFramePair:
    """双帧对：来自两个摄像头的同步帧"""
    info_frame: np.ndarray
    supervision_frame: np.ndarray
    timestamp: float
    frame_id: int


@dataclass
class LearningMetrics:
    """学习指标"""
    contrastive_loss: float = 0.0
    concept_loss: float = 0.0
    total_loss: float = 0.0
    encoding_similarity: float = 0.0
    concept_text: str = ""
    num_updates: int = 0
    last_update_time: float = 0.0


class DualCameraScreenLearner:
    """[DEPRECATED P303] 双摄像头屏幕学习器（独立训练器，待改造）

    ⚠️ 警告：此类创建独立optimizer并执行独立backward，属于训练孤岛。
    统一训练应通过 WholeBrainTrainingEngine + TrainableComponent 接口。
    改造方案见 docs/validation/P303_视觉组件孤岛事故记录与治理方案.md。
    此类仅保留用于向后兼容，后续版本将迁移到统一训练。

    双摄像头屏幕学习器

    完整流程：
    1. 检测两个摄像头
    2. 同步采集画面对
    3. 视觉编码器提取特征
    4. 特征送入认知矩阵（端到端训练）
    5. 概念流解码器生成语言描述
    6. 对比损失 + 概念损失联合训练
    """

    def __init__(
        self,
        info_camera_id: int = 0,
        supervision_camera_id: int = 1,
        feature_dim: int = 128,
        state_dim: int = 128,
        entity_dim: int = 128,
        relation_dim: int = 64,
        time_steps: int = 8,
        buffer_size: int = 30,
        learning_rate: float = 0.001,
        device: str = "cpu",
    ):
        self.info_camera_id = info_camera_id
        self.supervision_camera_id = supervision_camera_id
        self.feature_dim = feature_dim
        self.state_dim = state_dim
        self.buffer_size = buffer_size
        self.learning_rate = learning_rate
        self.device = device

        self._info_cap = None
        self._supervision_cap = None
        self._is_running = False
        self._lock = threading.Lock()

        self._frame_buffer: deque[CameraFramePair] = deque(maxlen=buffer_size)
        self._metrics = LearningMetrics()

        self._init_vision_encoder()
        self._init_feature_projection()
        self._init_cognitive_matrix(entity_dim, relation_dim, state_dim, time_steps)
        self.concept_decoder = self.cognitive_matrix.concept_decoder

        self._optimizer = torch.optim.Adam(
            list(self.vision_encoder.parameters()) +
            list(self.feature_projection.parameters()) +
            list(self.cognitive_matrix.parameters()),
            lr=learning_rate
        )

        self._step_count = 0

        _logger.info("双摄像头学习器初始化完成 (feature_dim=%d, state_dim=%d)", feature_dim, state_dim)

    def _init_vision_encoder(self):
        """初始化共享视觉编码器（两个摄像头共用）"""
        from common.L4_1_models.sensory.vision_encoder import VisionEncoder

        self.vision_encoder = VisionEncoder(
            model_type='lightweight',
            device=self.device
        )
        self._vision_feature_dim = self.vision_encoder.feature_dim
        _logger.info("视觉编码器就绪 (feature_dim=%d)", self._vision_feature_dim)

    def _init_feature_projection(self):
        """特征投影层：视觉特征 → 认知矩阵输入维度"""
        if self._vision_feature_dim != self.state_dim:
            self.feature_projection = nn.Linear(self._vision_feature_dim, self.state_dim)
            _logger.info("特征投影层: %d → %d", self._vision_feature_dim, self.state_dim)
        else:
            self.feature_projection = nn.Identity()
            _logger.info("视觉特征维度与状态维度一致，无需投影")

    def _init_cognitive_matrix(self, entity_dim, relation_dim, state_dim, time_steps):
        """初始化认知矩阵核心"""
        from common.L4_1_models.matrix.core import CognitiveMatrixCore

        CognitiveMatrixCore._instance = None

        self.cognitive_matrix = CognitiveMatrixCore(
            time_steps=time_steps,
            entity_dim=entity_dim,
            relation_dim=relation_dim,
            state_dim=state_dim
        )
        _logger.info("认知矩阵核心就绪 (state_dim=%d)", state_dim)

    def detect_cameras(self, max_scan: int = 5) -> Dict[str, Any]:
        """检测可用的摄像头"""
        try:
            import cv2
        except ImportError as e:
            _logger.debug("detect_cameras 执行失败: %s", e)
            return {"success": False, "error": "cv2 not available"}

        available = []
        _logger.info("扫描摄像头 (0-%d)...", max_scan)

        for idx in range(max_scan):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    available.append({
                        "id": idx,
                        "resolution": f"{w}x{h}",
                        "backend": "CAP_DSHOW"
                    })
                    _logger.info("  摄像头 %d: %dx%d ✓", idx, w, h)
                cap.release()
            else:
                _logger.info("  摄像头 %d: 不可用", idx)

        return {
            "success": len(available) >= 1,
            "cameras": available,
            "num_available": len(available),
            "info_camera": available[self.info_camera_id] if len(available) > self.info_camera_id else None,
            "supervision_camera": available[self.supervision_camera_id] if len(available) > self.supervision_camera_id else None,
        }

    def start(self) -> bool:
        """启动双摄像头采集"""
        try:
            import cv2
        except ImportError as e:
            _logger.debug("start 执行失败: %s", e)
            _logger.error("cv2 not available")
            return False

        if self._is_running:
            return True

        _logger.info("启动双摄像头采集...")

        self._info_cap = cv2.VideoCapture(self.info_camera_id, cv2.CAP_DSHOW)
        if not self._info_cap.isOpened():
            _logger.warning("信息眼(摄像头%d)启动失败", self.info_camera_id)
            self._info_cap = None
        else:
            _logger.info("信息眼(摄像头%d)已启动", self.info_camera_id)

        self._supervision_cap = cv2.VideoCapture(self.supervision_camera_id, cv2.CAP_DSHOW)
        if not self._supervision_cap.isOpened():
            _logger.warning("监督眼(摄像头%d)启动失败，将使用模拟监督信号", self.supervision_camera_id)
            self._supervision_cap = None
        else:
            _logger.info("监督眼(摄像头%d)已启动", self.supervision_camera_id)

        if self._info_cap is None and self._supervision_cap is None:
            _logger.error("至少需要一个摄像头")
            return False

        self._is_running = True
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()

        _logger.info("双摄像头采集已启动")
        return True

    def stop(self):
        """停止双摄像头采集"""
        self._is_running = False
        if self._info_cap:
            self._info_cap.release()
        if self._supervision_cap:
            self._supervision_cap.release()
        _logger.info("双摄像头采集已停止")

    def _capture_loop(self):
        """采集循环：同步读取两个摄像头的帧"""
        frame_id = 0

        while self._is_running:
            info_frame = None
            supervision_frame = None

            if self._info_cap:
                ret, frame = self._info_cap.read()
                if ret and frame is not None:
                    info_frame = frame

            if self._supervision_cap:
                ret, frame = self._supervision_cap.read()
                if ret and frame is not None:
                    supervision_frame = frame

            if info_frame is not None:
                if supervision_frame is None:
                    supervision_frame = self._generate_simulated_supervision(info_frame)

                pair = CameraFramePair(
                    info_frame=info_frame,
                    supervision_frame=supervision_frame,
                    timestamp=time.time(),
                    frame_id=frame_id
                )

                with self._lock:
                    self._frame_buffer.append(pair)

                frame_id += 1

            time.sleep(0.05)

    def _generate_simulated_supervision(self, info_frame: np.ndarray) -> np.ndarray:
        """生成模拟监督帧：对信息帧施加轻微变换

        当只有一个摄像头时，通过变换同一帧来模拟"不同视角"：
        - 轻微裁剪/缩放
        - 颜色抖动
        - 加少量噪声

        这样仍然可以训练对比学习，因为两个视图的语义相同但视角不同。
        """
        h, w = info_frame.shape[:2]
        crop_h = int(h * 0.9)
        crop_w = int(w * 0.9)
        start_h = (h - crop_h) // 2
        start_w = (w - crop_w) // 2

        cropped = info_frame[start_h:start_h + crop_h, start_w:start_w + crop_w]
        resized = np.resize(cropped, (h, w, 3)) if cropped.shape[:2] != (h, w) else cropped

        noise = np.random.normal(0, 5, info_frame.shape).astype(np.float32)
        simulated = np.clip(info_frame.astype(np.float32) * 0.95 + noise * 0.1, 0, 255).astype(np.uint8)

        return simulated

    def _preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """预处理帧：归一化并转为张量"""
        resized = np.resize(frame, (224, 224, 3)).astype(np.float32) / 255.0
        tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def encode_frame(self, frame: np.ndarray) -> torch.Tensor:
        """编码单帧：预处理 + 视觉编码器 + 投影到认知空间"""
        x = self._preprocess_frame(frame)
        with torch.no_grad():
            raw_features = self.vision_encoder(x)
        projected = self.feature_projection(raw_features)
        return projected.squeeze(0)

    def _encode_with_grad(self, frame: np.ndarray) -> torch.Tensor:
        """编码帧（保留梯度，用于训练）"""
        x = self._preprocess_frame(frame)
        raw_features = self.vision_encoder(x)
        projected = self.feature_projection(raw_features)
        return projected.squeeze(0)

    def learn_step(self) -> LearningMetrics:
        """执行一步学习：从缓冲区取一对帧，训练整个系统"""
        if len(self._frame_buffer) < 2:
            return self._metrics

        with self._lock:
            pair = self._frame_buffer.popleft()

        info_feat = self._encode_with_grad(pair.info_frame).unsqueeze(0)
        supervision_feat = self.encode_frame(pair.supervision_frame).unsqueeze(0).detach()

        # CognitiveMatrixCore.forward() 返回 dict: {'state', 'compact', 'prediction'}
        # 对比学习用 compact (2*S,) 紧凑表征
        forward_result = self.cognitive_matrix.forward(visual_feat=info_feat)
        processed_info = forward_result['compact'].unsqueeze(0)  # (1, 2*S)

        concept_result = self.cognitive_matrix.generate_concept_stream(
            max_len=20,
            temperature=0.8,
            top_k=20
        )

        # compact 是 2*S 维，取前 state_dim 维做对比
        info_encoded = F.normalize(processed_info[:, :self.state_dim], dim=-1)
        supervision_encoded = F.normalize(supervision_feat[:, :self.state_dim], dim=-1)

        contrastive_loss = 1.0 - F.cosine_similarity(info_encoded, supervision_encoded, dim=-1).mean()

        concept_text = concept_result.get('text', '')
        concept_tokens = concept_result.get('token_ids', [])

        concept_loss = torch.tensor(0.0)
        if len(concept_tokens) > 2:
            target_tensor = torch.tensor([concept_tokens], dtype=torch.long, device=self.device)
            concept_loss = self.cognitive_matrix.compute_end_to_end_loss(
                info_feat,
                target_tensor
            )

        total_loss = contrastive_loss + 0.1 * concept_loss

        self._optimizer.zero_grad()
        total_loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(
            list(self.vision_encoder.parameters()) +
            list(self.feature_projection.parameters()) +
            list(self.cognitive_matrix.parameters()),
            1.0
        )
        self._optimizer.step()

        with torch.no_grad():
            similarity = F.cosine_similarity(info_encoded, supervision_encoded, dim=-1).mean().item()

        self._step_count += 1
        self._metrics = LearningMetrics(
            contrastive_loss=float(contrastive_loss.item()),
            concept_loss=float(concept_loss.item()) if isinstance(concept_loss, torch.Tensor) else 0.0,
            total_loss=float(total_loss.item()),
            encoding_similarity=float(similarity),
            concept_text=concept_text,
            num_updates=self._step_count,
            last_update_time=time.time()
        )

        return self._metrics

    def get_frame_pair(self) -> Optional[CameraFramePair]:
        """获取当前帧对（不移除）"""
        with self._lock:
            if len(self._frame_buffer) > 0:
                return self._frame_buffer[-1]
        return None

    def get_latest_metrics(self) -> LearningMetrics:
        return self._metrics

    def get_concept_text(self) -> str:
        """获取当前概念流文本"""
        pair = self.get_frame_pair()
        if pair is None:
            return ""

        info_feat = self.encode_frame(pair.info_frame).unsqueeze(0)
        self.cognitive_matrix.forward(info_feat)

        result = self.cognitive_matrix.generate_concept_stream(
            max_len=32,
            temperature=0.7,
            top_k=15
        )
        return result.get('text', '')

    def run_learning_loop(self, num_steps: int = 50, verbose: bool = True) -> List[LearningMetrics]:
        """运行完整学习循环"""
        _logger.info("开始学习循环 (%d steps)...", num_steps)
        history = []

        for i in range(num_steps):
            metrics = self.learn_step()
            history.append(metrics)

            if verbose and (i + 1) % 5 == 0:
                _logger.info(
                    "Step %3d/%d | contrastive=%.4f concept=%.4f total=%.4f sim=%.4f text='%s'",
                    i + 1, num_steps,
                    metrics.contrastive_loss,
                    metrics.concept_loss,
                    metrics.total_loss,
                    metrics.encoding_similarity,
                    metrics.concept_text[:30]
                )

        return history

    def save_state(self, path: str):
        """保存学习状态"""
        state = {
            'vision_encoder': self.vision_encoder.state_dict(),
            'feature_projection': self.feature_projection.state_dict(),
            'cognitive_matrix': self.cognitive_matrix.state_dict(),
            'concept_decoder': self.concept_decoder.state_dict(),
            'optimizer': self._optimizer.state_dict(),
            'step_count': self._step_count,
            'metrics': self._metrics.__dict__,
        }
        torch.save(state, path)
        _logger.info("状态已保存: %s", path)

    def load_state(self, path: str):
        """加载学习状态"""
        if not os.path.exists(path):
            _logger.warning("状态文件不存在: %s", path)
            return

        state = torch.load(path, map_location=self.device)
        self.vision_encoder.load_state_dict(state['vision_encoder'])
        if 'feature_projection' in state:
            self.feature_projection.load_state_dict(state['feature_projection'])
        self.cognitive_matrix.load_state_dict(state['cognitive_matrix'])
        self.concept_decoder.load_state_dict(state['concept_decoder'])
        # [P1038-S30] 装载新权重后失效前缀状态缓存（旧状态对应旧权重）
        try:
            from common.L2_0_tools.concept_prefix_state_cache import (
                invalidate_prefix_cache)
            invalidate_prefix_cache(self.concept_decoder)
        except Exception as e:  # noqa: BLE001 — 失效失败不阻断装载
            _logger.error("load_state 执行失败: %s", e)
        self._optimizer.load_state_dict(state['optimizer'])
        self._step_count = state.get('step_count', 0)
        _logger.info("状态已加载: %s (step=%d)", path, self._step_count)
