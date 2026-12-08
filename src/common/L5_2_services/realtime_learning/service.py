# -*- coding: utf-8 -*-
"""
RealtimeLearningService — 全模态实时训练学习推理服务

核心职责:
  1. 后台线程持续从摄像头采集 + 训练
  2. 提供推理 API: 输入图像 → 输出概念文本
  3. 状态同步: 训练状态实时对外暴露
  4. 模型管理: 定期保存/加载 checkpoint

使用方式:
  # 启动服务
  service = RealtimeLearningService()
  service.start()

  # 推理
  result = service.inference(frame)  # {"concept_text": "...", "similarity": 0.95}

  # 获取状态
  status = service.get_status()  # {"steps": 100, "loss": 0.5, "mode": "dual"}

  # 停止服务
  service.stop()
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import threading
import time
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Callable
from datetime import datetime

import numpy as np
import torch

logger = logging.getLogger("RealtimeLearningService")


@dataclass
class LearningStatus:
    """学习状态"""
    running: bool = False
    steps: int = 0
    total_loss: float = 0.0
    contrastive_loss: float = 0.0
    temporal_loss: float = 0.0
    concept_loss: float = 0.0
    similarity: float = 0.0
    temporal_similarity: float = 0.0
    concept_text: str = ""
    camera_mode: str = "unknown"
    last_update: str = ""
    fps: float = 0.0


class RealtimeLearningService:
    """
    全模态实时训练学习推理服务

    数据流:
      摄像头 → AdapterDualCameraLearner → 认知矩阵 → 概念流
         ↓                                    ↓
      持续训练                           推理服务调用
    """

    def __init__(
        self,
        # 学习器配置
        backbone_mode: str = "lightweight",
        embedding_mode: str = "lightweight",
        vision_feature_dim: int = 128,
        state_dim: int = 128,
        vocab_size: int = 500,
        # 训练配置
        learning_rate: float = 0.001,
        checkpoint_interval: int = 100,  # 每 N 步保存一次
        checkpoint_path: str = path_canon.canonicalize("data/states/realtime_learning.pt"),
        # 推理配置
        device: str = "cpu",
    ):
        self.backbone_mode = backbone_mode
        self.embedding_mode = embedding_mode
        self.vision_feature_dim = vision_feature_dim
        self.state_dim = state_dim
        self.vocab_size = vocab_size
        self.learning_rate = learning_rate
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_path = checkpoint_path
        self.device = device

        # 状态
        self._status = LearningStatus()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # 学习器 (延迟初始化)
        self._learner = None

        # 训练回调 (可选, 用于外部监控)
        self._on_step_callback: Optional[Callable] = None

        logger.info("RealtimeLearningService 初始化完成")

    def _init_learner(self):
        """初始化 AdapterDualCameraLearner"""
        try:
            from common.L4_1_models.vision.adapter_dual_camera_learner import AdapterDualCameraLearner

            self._learner = AdapterDualCameraLearner(
                backbone_mode=self.backbone_mode,
                embedding_mode=self.embedding_mode,
                vision_feature_dim=self.vision_feature_dim,
                state_dim=self.state_dim,
                vocab_size=self.vocab_size,
                learning_rate=self.learning_rate,
                device=self.device,
            )

            # 尝试加载已有 checkpoint
            if os.path.exists(self.checkpoint_path):
                try:
                    self._learner.load_state(self.checkpoint_path)
                    logger.info("从 %s 加载 checkpoint 成功", self.checkpoint_path)
                except Exception as e:
                    logger.warning("加载 checkpoint 失败: %s", e)
        except Exception as e:
            logger.error("初始化 AdapterDualCameraLearner 失败: %s", e)
            raise

    def start(self) -> bool:
        """启动实时学习服务"""
        if self._status.running:
            logger.warning("服务已在运行")
            return True

        # 初始化学习器
        if self._learner is None:
            self._init_learner()

        # 检测摄像头
        cam_info = self._learner.detect_cameras()
        if cam_info['num_available'] == 0:
            logger.error("无可用摄像头, 无法启动")
            return False

        # 启动摄像头
        if not self._learner.start():
            logger.error("摄像头启动失败")
            return False

        # 启动训练线程
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._training_loop, daemon=True)
        self._thread.start()

        with self._lock:
            self._status.running = True

        logger.info("实时学习服务已启动 (摄像头模式: %s)", self._learner._camera_mode)
        return True

    def stop(self):
        """停止实时学习服务"""
        if not self._status.running:
            return

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

        if self._learner is not None:
            # 保存最终状态
            try:
                self._learner.save_state(self.checkpoint_path)
                logger.info("最终状态已保存到 %s", self.checkpoint_path)
            except Exception as e:
                logger.warning("保存状态失败: %s", e)
            self._learner.stop()

        with self._lock:
            self._status.running = False

        logger.info("实时学习服务已停止")

    def _training_loop(self):
        """后台训练循环"""
        logger.info("训练线程启动")
        frame_count = 0
        start_time = time.time()

        while not self._stop_event.is_set():
            try:
                # 从摄像头采集帧
                import cv2

                if self._learner._cam_a is not None:
                    ret_a, frame_a = self._learner._cam_a.read()
                    if not ret_a or frame_a is None:
                        time.sleep(0.01)
                        continue

                    # 双摄模式
                    frame_b = None
                    if self._learner._cam_b is not None:
                        ret_b, frame_b = self._learner._cam_b.read()
                        if not ret_b:
                            frame_b = None

                    # 添加帧
                    self._learner.add_frame(cam_a=frame_a, cam_b=frame_b)

                    # 执行学习步骤
                    metrics = self._learner.learn_step()

                    # 更新状态
                    frame_count += 1
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0

                    with self._lock:
                        self._status.steps = metrics.num_updates
                        self._status.total_loss = metrics.total_loss
                        self._status.contrastive_loss = metrics.contrastive_loss
                        self._status.temporal_loss = metrics.temporal_loss
                        self._status.concept_loss = metrics.concept_loss
                        self._status.similarity = metrics.encoding_similarity
                        self._status.temporal_similarity = metrics.temporal_similarity
                        self._status.concept_text = metrics.concept_text
                        self._status.camera_mode = metrics.camera_mode
                        self._status.last_update = datetime.now().isoformat()
                        self._status.fps = fps

                    # 定期保存 checkpoint
                    if frame_count % self.checkpoint_interval == 0:
                        try:
                            os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
                            self._learner.save_state(self.checkpoint_path)
                            logger.debug("Checkpoint 已保存 (step %d)", frame_count)
                        except Exception as e:
                            logger.warning("保存 checkpoint 失败: %s", e)

                    # 回调 (可选)
                    if self._on_step_callback is not None:
                        try:
                            self._on_step_callback(metrics)
                        except Exception as e:
                            logger.warning("回调执行失败: %s", e)

                else:
                    time.sleep(0.1)

            except Exception as e:
                logger.warning("训练循环异常: %s", e)
                time.sleep(0.5)

        logger.info("训练线程退出")

    def inference(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        推理接口: 输入图像帧 → 输出概念文本

        Args:
            frame: BGR 格式图像 (H, W, 3) uint8

        Returns:
            {
                "concept_text": str,
                "similarity": float,
                "loss": float,
                "steps": int,
            }
        """
        if self._learner is None:
            return {"error": "学习器未初始化", "concept_text": "", "similarity": 0.0}

        try:
            # 添加帧并执行一步学习
            self._learner.add_frame(cam_a=frame)
            metrics = self._learner.learn_step()

            return {
                "concept_text": metrics.concept_text,
                "similarity": metrics.encoding_similarity,
                "temporal_similarity": metrics.temporal_similarity,
                "loss": metrics.total_loss,
                "steps": metrics.num_updates,
                "camera_mode": metrics.camera_mode,
            }
        except Exception as e:
            logger.warning("推理失败: %s", e)
            return {"error": str(e), "concept_text": "", "similarity": 0.0}

    def get_status(self) -> Dict[str, Any]:
        """获取当前学习状态"""
        with self._lock:
            return {
                "running": self._status.running,
                "steps": self._status.steps,
                "total_loss": self._status.total_loss,
                "contrastive_loss": self._status.contrastive_loss,
                "temporal_loss": self._status.temporal_loss,
                "concept_loss": self._status.concept_loss,
                "similarity": self._status.similarity,
                "temporal_similarity": self._status.temporal_similarity,
                "concept_text": self._status.concept_text,
                "camera_mode": self._status.camera_mode,
                "last_update": self._status.last_update,
                "fps": self._status.fps,
            }

    def set_on_step_callback(self, callback: Callable):
        """设置训练步骤回调"""
        self._on_step_callback = callback

    def is_running(self) -> bool:
        """检查服务是否运行中"""
        return self._status.running


# 全局单例 (供 Web API 使用)
_INSTANCE: Optional[RealtimeLearningService] = None


def get_realtime_learning_service() -> RealtimeLearningService:
    """获取全局单例"""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = RealtimeLearningService()
    return _INSTANCE
