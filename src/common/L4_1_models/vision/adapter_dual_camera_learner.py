# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
AdapterDualCameraLearner — 双身份摄像头屏幕学习器

核心理念: 每个摄像头同时是信息眼和监督眼 (Dual-Identity Camera)

  - 双摄模式: 两个摄像头互为信息眼/监督眼 (交叉对比学习)
  - 单摄模式: 一个摄像头既是信息眼又是监督眼 (时序自监督)
  - 共享 BackboneAdapter: 所有摄像头共用一个视觉编码器

学习信号来源:
  1. 交叉对比 (Cross-View): 摄像头A编码 → 摄像头B编码, 双向对比损失
  2. 时序自监督 (Temporal): 当前帧 → 上一帧, 时序一致性损失
  3. 概念流损失: 认知矩阵 → 概念流解码器 → 语言输出

数据流:
  摄像头A ──┐
             ├→ BackboneAdapter → 认知矩阵 → ConceptStreamDecoder → 文本
  摄像头B ──┘
     ↑ 交叉对比 ↑    ↑ 时序自监督 ↑

使用模式:
  # 双摄模式 (2 个摄像头互为监督)
  learner = AdapterDualCameraLearner(backbone_mode="lightweight")
  learner.start()  # 自动检测双摄

  # 单摄模式 (1 个摄像头自己监督自己)
  learner = AdapterDualCameraLearner(backbone_mode="lightweight")
  learner.start()  # 只检测到 1 个摄像头也能工作
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.models_neural.module_builder import ModuleBuilder  # noqa
from common.L5_2_services.orchestrators.unified.training.adapter_registry import (
    AdapterRegistry,
    create_default_registry,
)

logger = logging.getLogger("AdapterDualCameraLearner")


@dataclass
class AdapterLearningMetrics:
    """Adapter 版学习指标"""
    contrastive_loss: float = 0.0
    temporal_loss: float = 0.0       # 时序自监督损失
    concept_loss: float = 0.0
    total_loss: float = 0.0
    encoding_similarity: float = 0.0
    temporal_similarity: float = 0.0  # 时序一致性
    concept_text: str = ""
    num_updates: int = 0
    last_update_time: float = 0.0
    backbone_mode: str = "lightweight"
    embedding_mode: str = "lightweight"
    adapter_summary: str = ""
    camera_mode: str = "unknown"      # "single" | "dual"


@dataclass
class DualIdentityFrame:
    """
    双身份帧: 每个帧都同时是信息帧和监督帧

    在双摄模式下:
      cam_a 是信息帧 (相对 cam_b 的监督)
      cam_b 是信息帧 (相对 cam_a 的监督)
    在单摄模式下:
      current 是信息帧
      previous 是监督帧 (时序自监督)
    """
    cam_a: Optional[np.ndarray] = None   # 摄像头 A (或当前帧)
    cam_b: Optional[np.ndarray] = None   # 摄像头 B (或 None)
    previous: Optional[np.ndarray] = None  # 上一帧 (时序自监督)
    timestamp: float = 0.0
    frame_id: int = 0


class AdapterDualCameraLearner:
    """[DEPRECATED P303] 适配器双摄像头学习器（独立训练器，待改造）

    ⚠️ 警告：此类创建独立optimizer并执行独立backward，属于训练孤岛。
    统一训练应通过 WholeBrainTrainingEngine + TrainableComponent 接口。
    改造方案见 docs/validation/P303_视觉组件孤岛事故记录与治理方案.md。
    此类仅保留用于向后兼容，后续版本将迁移到统一训练。

    基于 Adapter 架构的双摄像头屏幕学习器

    数据流:
      摄像头1/2 → BackboneAdapter → 认知矩阵 → ConceptStreamDecoder(EmbeddingAdapter) → 文本
    """

    def __init__(
        self,
        # 摄像头配置
        info_camera_id: int = 0,
        supervision_camera_id: int = 1,
        # 视觉 Backbone Adapter 配置
        backbone_mode: str = "lightweight",
        sota_backbone_weights: Optional[str] = None,
        vision_feature_dim: int = 128,
        freeze_backbone: bool = False,
        # 认知矩阵配置
        state_dim: int = 128,
        entity_dim: int = 64,
        relation_dim: int = 32,
        time_steps: int = 4,
        # 语言 Embedding Adapter 配置
        embedding_mode: str = "lightweight",
        llm_embedding_weights: Optional[str] = None,
        vocab_size: int = 500,
        text_embed_dim: int = 128,
        freeze_embedding: bool = False,
        # 训练配置
        learning_rate: float = 0.001,
        buffer_size: int = 30,
        device: str = "cpu",
    ):
        self.info_camera_id = info_camera_id
        self.supervision_camera_id = supervision_camera_id
        self.vision_feature_dim = vision_feature_dim
        self.text_embed_dim = text_embed_dim
        self.state_dim = state_dim
        self.buffer_size = buffer_size
        self.learning_rate = learning_rate
        self.device = device

        # 摄像头句柄
        self._cam_a = None   # 摄像头 A (主摄像头, 必须有)
        self._cam_b = None   # 摄像头 B (可选, 如果有则双摄模式)
        self._is_running = False
        self._lock = threading.Lock()
        self._frame_buffer: deque = deque(maxlen=buffer_size)
        self._previous_frame: Optional[np.ndarray] = None  # 上一帧 (时序自监督)
        self._camera_mode: str = "unknown"  # "single" | "dual"
        self._metrics = AdapterLearningMetrics()

        # ===== 1. 初始化 Adapter Registry =====
        logger.info("=" * 60)
        logger.info("初始化 AdapterDualCameraLearner")
        logger.info("=" * 60)
        self.adapter_registry = self._build_registry(
            backbone_mode=backbone_mode,
            sota_backbone_weights=sota_backbone_weights,
            vision_feature_dim=vision_feature_dim,
            freeze_backbone=freeze_backbone,
            embedding_mode=embedding_mode,
            llm_embedding_weights=llm_embedding_weights,
            vocab_size=vocab_size,
            text_embed_dim=text_embed_dim,
            freeze_embedding=freeze_embedding,
        )
        self._metrics.backbone_mode = backbone_mode
        self._metrics.embedding_mode = embedding_mode
        self._metrics.adapter_summary = self.adapter_registry.summary()

        # ===== 2. 初始化认知矩阵 =====
        from common.L4_1_models.matrix.core import CognitiveMatrixCore
        CognitiveMatrixCore._instance = None
        self.cognitive_matrix = CognitiveMatrixCore(
            time_steps=time_steps,
            entity_dim=entity_dim,
            relation_dim=relation_dim,
            state_dim=state_dim,
        )

        # ===== 3. 初始化概念流解码器 (注入 EmbeddingAdapter) =====
        from common.L4_1_models.matrix.concept_decoder import ConceptStreamDecoder
        embedding_adapter = self.adapter_registry.get("text_embedding")
        self.concept_decoder = ConceptStreamDecoder(
            vocab_size=vocab_size,
            embed_dim=text_embed_dim,
            hidden_dim=256,
            state_dim=state_dim * 2,
            num_layers=1,
            embedding_adapter=embedding_adapter,
        )

        # ===== 4. 统一优化器 (管理 Backbone Adapter + 投影 + 认知矩阵 + 解码器) =====
        all_params = []
        all_params.extend(self.adapter_registry.get_all_trainable_params())
        all_params.extend(self.cognitive_matrix.parameters())
        all_params.extend(self.concept_decoder.parameters())

        self._optimizer = torch.optim.Adam(all_params, lr=learning_rate)

        self._step_count = 0
        logger.info("AdapterDualCameraLearner 初始化完成")
        logger.info(self.adapter_registry.summary())

    def _build_registry(
        self,
        backbone_mode: str,
        sota_backbone_weights: Optional[str],
        vision_feature_dim: int,
        freeze_backbone: bool,
        embedding_mode: str,
        llm_embedding_weights: Optional[str],
        vocab_size: int,
        text_embed_dim: int,
        freeze_embedding: bool,
    ) -> L5TrainingAdapterRegistry:
        """根据 mode 构建 AdapterRegistry"""
        from common.L4_1_models.sensory.backbone_adapter import (
            LightweightBackboneAdapter, StubSOTABackboneAdapter,
        )
        from common.L4_1_models.matrix.embedding_adapter import (
            LightweightEmbeddingAdapter, StubLLMEmbeddingAdapter,
        )

        registry = L5TrainingAdapterRegistry()

        # 视觉 Backbone
        if backbone_mode == "lightweight":
            vision_adapter = LightweightBackboneAdapter(
                feature_dim=vision_feature_dim,
                freeze_backbone=freeze_backbone,
                device=self.device,
            )
        elif backbone_mode == "stub_sota":
            vision_adapter = StubSOTABackboneAdapter(
                sota_type="yolov8",
                feature_dim=vision_feature_dim,
                weights_path=sota_backbone_weights,
                freeze_backbone=freeze_backbone,
                device=self.device,
            )
        else:
            raise ValueError(f"未知的 backbone_mode: {backbone_mode}")
        registry.register_backbone(
            "vision_backbone", vision_adapter,
            mode=backbone_mode, weights_path=sota_backbone_weights, freeze=freeze_backbone,
        )

        # 语言 Embedding
        if embedding_mode == "lightweight":
            text_adapter = LightweightEmbeddingAdapter(
                vocab_size=vocab_size,
                embed_dim=text_embed_dim,
                freeze_embedding=freeze_embedding,
                device=self.device,
            )
        elif embedding_mode == "stub_llm":
            text_adapter = StubLLMEmbeddingAdapter(
                llm_type="qwen",
                vocab_size=vocab_size,
                embed_dim=text_embed_dim,
                weights_path=llm_embedding_weights,
                freeze_embedding=freeze_embedding,
                device=self.device,
            )
        else:
            raise ValueError(f"未知的 embedding_mode: {embedding_mode}")
        registry.register_embedding(
            "text_embedding", text_adapter,
            mode=embedding_mode, weights_path=llm_embedding_weights, freeze=freeze_embedding,
        )

        return registry

    # ===== 摄像头管理 (继承自 DualCameraScreenLearner) =====

    def detect_cameras(self, max_scan: int = 5) -> Dict[str, Any]:
        """检测可用摄像头"""
        try:
            import cv2
        except ImportError as e:
            logger.debug("detect_cameras 执行失败: %s", e)
            return {"success": False, "error": "cv2 not available"}

        available = []
        for idx in range(max_scan):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    available.append({"id": idx, "resolution": f"{w}x{h}"})
                cap.release()
        return {
            "success": len(available) >= 1,
            "cameras": available,
            "num_available": len(available),
        }

    def start(self) -> bool:
        """启动摄像头采集 (自动适配单摄/双摄)"""
        try:
            import cv2
        except ImportError as e:
            logger.debug("start 执行失败: %s", e)
            logger.error("cv2 not available")
            return False

        if self._is_running:
            return True

        # 尝试启动摄像头 A (主)
        self._cam_a = cv2.VideoCapture(self.info_camera_id, cv2.CAP_DSHOW)
        if not self._cam_a.isOpened():
            logger.warning("摄像头 A (id=%d) 启动失败", self.info_camera_id)
            return False

        # 尝试启动摄像头 B (可选)
        self._cam_b = cv2.VideoCapture(self.supervision_camera_id, cv2.CAP_DSHOW)
        if self._cam_b.isOpened():
            self._camera_mode = "dual"
            logger.info("双摄模式: 摄像头A(id=%d) + 摄像头B(id=%d), 互为信息眼/监督眼",
                        self.info_camera_id, self.supervision_camera_id)
        else:
            self._camera_mode = "single"
            self._cam_b = None
            logger.info("单摄模式: 摄像头A(id=%d), 时序自监督", self.info_camera_id)

        self._is_running = True
        return True

    def stop(self):
        """停止摄像头采集"""
        if self._cam_a is not None:
            self._cam_a.release()
            self._cam_a = None
        if self._cam_b is not None:
            self._cam_b.release()
            self._cam_b = None
        self._is_running = False
        self._camera_mode = "unknown"
        logger.info("摄像头已停止")

    def _preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """预处理帧: resize + normalize → (1, 3, 224, 224)"""
        try:
            import cv2
        except ImportError as e:
            logger.debug("_preprocess_frame 执行失败: %s", e)
            cv2 = None

        if cv2 is not None:
            frame = cv2.resize(frame, (224, 224))
        else:
            # 简单下采样 fallback
            from PIL import Image
            img = Image.fromarray(frame).resize((224, 224))
            frame = np.array(img)

        frame = frame.astype(np.float32) / 255.0
        frame = frame.transpose(2, 0, 1)  # HWC → CHW
        frame = np.expand_dims(frame, 0)  # add batch dim
        return torch.from_numpy(frame).to(self.device)

    def _encode_with_grad(self, frame: np.ndarray) -> torch.Tensor:
        """用 BackboneAdapter 编码帧 (保留梯度)"""
        x = self._preprocess_frame(frame)  # (1, 3, 224, 224)
        backbone = self.adapter_registry.get("vision_backbone")
        features = backbone.encode(x)  # (1, feature_dim)
        return features.squeeze(0)  # (feature_dim,)

    def encode_frame_no_grad(self, frame: np.ndarray) -> torch.Tensor:
        """编码监督帧 (不保留梯度)"""
        x = self._preprocess_frame(frame)
        backbone = self.adapter_registry.get("vision_backbone")
        with torch.no_grad():
            features = backbone.encode(x)
        return features.squeeze(0).detach()

    def get_frame_pair(self):
        """获取当前帧 (兼容旧接口)"""
        with self._lock:
            if len(self._frame_buffer) > 0:
                return self._frame_buffer[-1]
        return None

    def add_frame_pair(self, info_frame: np.ndarray, supervision_frame: np.ndarray):
        """添加帧对 (兼容旧接口, 映射为双身份帧)"""
        self.add_frame(cam_a=info_frame, cam_b=supervision_frame)

    def add_frame(
        self,
        cam_a: np.ndarray,
        cam_b: Optional[np.ndarray] = None,
    ):
        """
        添加帧到缓冲区 (双身份)

        - 双摄模式: 传入 cam_a + cam_b, 互为信息/监督
        - 单摄模式: 只传 cam_a, 自动使用上一帧做时序自监督
        """
        with self._lock:
            previous = self._previous_frame
            self._frame_buffer.append(DualIdentityFrame(
                cam_a=cam_a,
                cam_b=cam_b,
                previous=previous,
                timestamp=time.time(),
                frame_id=self._step_count,
            ))
            self._previous_frame = cam_a.copy()  # 更新时序缓存

    # ===== 学习循环 =====

    def learn_step(self) -> AdapterLearningMetrics:
        """
        执行一步双身份学习

        学习信号:
          - 双摄模式: A→B 交叉对比 + B→A 交叉对比 (双向)
          - 单摄模式: 当前帧→上一帧 时序自监督
          - 概念流损失 (始终)
        """
        if len(self._frame_buffer) < 1:
            return self._metrics

        with self._lock:
            frame = self._frame_buffer[-1]

        # ========== 1. 视觉编码 (共享 BackboneAdapter) ==========
        feat_a = self._encode_with_grad(frame.cam_a).unsqueeze(0)  # (1, F)

        feat_b = None
        if frame.cam_b is not None:
            feat_b = self.encode_frame_no_grad(frame.cam_b).unsqueeze(0)

        feat_prev = None
        if frame.previous is not None:
            feat_prev = self.encode_frame_no_grad(frame.previous).unsqueeze(0)

        # ========== 2. 认知矩阵前向 (以 cam_a 为主信息流) ==========
        processed_a = self.cognitive_matrix.forward(feat_a)

        # ========== 3. 对比学习 (双身份核心) ==========
        contrastive_loss = torch.tensor(0.0, device=self.device)
        temporal_loss = torch.tensor(0.0, device=self.device)
        similarity = 0.0
        temporal_sim = 0.0
        camera_mode = "single"

        if feat_b is not None:
            # ===== 双摄模式: 交叉对比 (双向) =====
            camera_mode = "dual"

            # A→B: cam_a 是信息眼, cam_b 是监督眼
            a_norm = F.normalize(processed_a[:, :self.state_dim], dim=-1)
            b_norm = F.normalize(feat_b[:, :self.state_dim], dim=-1)
            loss_a_to_b = 1.0 - F.cosine_similarity(a_norm, b_norm, dim=-1).mean()

            # B→A: cam_b 是信息眼, cam_a 是监督眼
            processed_b = self.cognitive_matrix.forward(feat_b)
            b2_norm = F.normalize(processed_b[:, :self.state_dim], dim=-1)
            a2_norm = F.normalize(feat_a[:, :self.state_dim], dim=-1)
            loss_b_to_a = 1.0 - F.cosine_similarity(b2_norm, a2_norm, dim=-1).mean()

            contrastive_loss = (loss_a_to_b + loss_b_to_a) / 2.0
            similarity = F.cosine_similarity(a_norm, b_norm, dim=-1).mean().item()

        if feat_prev is not None:
            # ===== 时序自监督: 当前帧 vs 上一帧 =====
            a_norm = F.normalize(processed_a[:, :self.state_dim], dim=-1)
            prev_norm = F.normalize(feat_prev[:, :self.state_dim], dim=-1)

            # 时序一致性: 短时间内特征不应剧烈变化
            temporal_loss = 1.0 - F.cosine_similarity(a_norm, prev_norm, dim=-1).mean()
            temporal_sim = F.cosine_similarity(a_norm, prev_norm, dim=-1).mean().item()

            # 单摄模式: 时序损失替代交叉对比损失
            if feat_b is None:
                camera_mode = "single"
                contrastive_loss = temporal_loss
                similarity = temporal_sim

        # ========== 4. 概念流生成 ==========
        compact = self.cognitive_matrix._get_compact_state()
        condition = self._build_condition(processed_a, compact)

        target_tokens = torch.randint(10, 480, (1, 8), device=self.device)
        concept_loss = self.cognitive_matrix.compute_end_to_end_loss(feat_a, target_tokens)

        with torch.no_grad():
            try:
                token_ids, _ = self.concept_decoder.generate(
                    state_condition=condition,
                    max_len=15, temperature=0.8, top_k=20,
                )
                concept_text = self._tokens_to_text(token_ids)
            except Exception as e:
                logger.debug("概念生成失败: %s", e)
                concept_text = ""

        # ========== 5. 联合优化 ==========
        total_loss = contrastive_loss + 0.05 * temporal_loss + 0.1 * concept_loss

        self._optimizer.zero_grad()
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.adapter_registry.get_all_trainable_params() +
            list(self.cognitive_matrix.parameters()) +
            list(self.concept_decoder.parameters()),
            1.0,
        )
        self._optimizer.step()

        self._step_count += 1
        self._metrics = AdapterLearningMetrics(
            contrastive_loss=float(contrastive_loss.item()),
            temporal_loss=float(temporal_loss.item()),
            concept_loss=float(concept_loss.item()) if isinstance(concept_loss, torch.Tensor) else 0.0,
            total_loss=float(total_loss.item()),
            encoding_similarity=float(similarity),
            temporal_similarity=float(temporal_sim),
            concept_text=concept_text,
            num_updates=self._step_count,
            last_update_time=time.time(),
            backbone_mode=self._metrics.backbone_mode,
            embedding_mode=self._metrics.embedding_mode,
            adapter_summary=self._metrics.adapter_summary,
            camera_mode=camera_mode,
        )
        return self._metrics

    def _build_condition(self, processed_info: torch.Tensor, compact: torch.Tensor) -> torch.Tensor:
        """构建概念流解码器的 condition 输入"""
        # 拼接 processed_info 和 compact 作为 condition
        # processed_info: (1, ...)  compact: (2*state_dim,)
        compact_full = compact.unsqueeze(0)  # (1, 2*state_dim)

        # 如果维度不匹配, 截断或填充
        target_dim = 2 * self.state_dim
        if compact_full.size(-1) < target_dim:
            pad = torch.zeros(1, target_dim - compact_full.size(-1), device=self.device)
            compact_full = torch.cat([compact_full, pad], dim=-1)
        elif compact_full.size(-1) > target_dim:
            compact_full = compact_full[:, :target_dim]

        # 融合 processed_info 的均值
        info_mean = processed_info.mean(dim=0, keepdim=True)  # (1, ...)
        if info_mean.size(-1) >= target_dim:
            info_part = info_mean[:, :target_dim]
        else:
            pad = torch.zeros(1, target_dim - info_mean.size(-1), device=self.device)
            info_part = torch.cat([info_mean, pad], dim=-1)

        condition = 0.7 * compact_full + 0.3 * info_part
        return condition

    def _tokens_to_text(self, token_ids: List[int]) -> str:
        """将 token 列表转换为文本 (简化版: 字符映射)"""
        if not token_ids:
            return ""
        chars = []
        for tid in token_ids:
            if 0 <= tid < 500:
                chars.append(chr(0x4E00 + (tid * 7) % 0x4DFF))
            else:
                chars.append("?")
        return "".join(chars)

    def get_latest_metrics(self) -> AdapterLearningMetrics:
        return self._metrics

    def save_state(self, path: str):
        """保存状态 (只保存 Adapter 的 projection, 不保存 SOTA 权重)"""
        state = {
            "adapter_registry": self.adapter_registry.state_dict(),
            "cognitive_matrix": self.cognitive_matrix.state_dict(),
            "concept_decoder": self.concept_decoder.state_dict(),
            "step_count": self._step_count,
        }
        torch.save(state, path)
        logger.info("状态已保存: %s", path)

    def load_state(self, path: str):
        """加载状态"""
        import os
        if not os.path.exists(path):
            logger.warning("状态文件不存在: %s", path)
            return
        state = torch.load(path, map_location=self.device)
        self.adapter_registry.load_state_dict(state.get("adapter_registry", {}))
        self.cognitive_matrix.load_state_dict(state.get("cognitive_matrix", {}))
        if "concept_decoder" in state:
            self.concept_decoder.load_state_dict(state["concept_decoder"], strict=False)
            # [P1038-S30] 装载新权重后失效前缀状态缓存（旧状态对应旧权重）
            try:
                from common.L2_0_tools.concept_prefix_state_cache import (
                    invalidate_prefix_cache)
                invalidate_prefix_cache(self.concept_decoder)
            except Exception as e:  # noqa: BLE001 — 失效失败不阻断装载
                logger.error("load_state 执行失败: %s", e)
        self._step_count = state.get("step_count", 0)
        logger.info("状态已加载: %s", path)
