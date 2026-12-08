# -*- coding: utf-8 -*-
"""
视频理解管道 — 时序建模 + 意识空间更新 Mixin

语义边界：从帧序列中提取时序模式，并在意识空间中排列概念
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict

import numpy as np

_logger = get_logger("video.temporal")


class TemporalConsciousnessMixin(BaseModule):
    """LSTM/Transformer 时序建模 + 希尔伯特意识空间概念排列"""

    def _init_temporal_model(self):
        try:
            import torch
            import torch.nn as nn

            input_dim = self._feature_dim + 1 + (
                1 if getattr(self._config, 'use_depth', False) else 0
            )
            # [P579] 检测语义通道（与光流/深度同构）：启用时每帧拼 detection_dim 维检测向量
            if getattr(self._config, 'use_detection_semantics', False):
                input_dim += int(getattr(self._config, 'detection_dim', 88))

            if self._config.temporal_model == "lstm":
                self._temporal_model = nn.LSTM(
                    input_size=input_dim,
                    hidden_size=self._feature_dim,
                    num_layers=2,
                    batch_first=True,
                    bidirectional=False,
                )
            else:
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=input_dim,
                    nhead=4,
                    dim_feedforward=input_dim * 4,
                )
                self._temporal_model = nn.TransformerEncoder(encoder_layer, num_layers=2)

            self._temporal_model.eval()

            # [P607] 统一设备决策：与 forward(:160) 输入张量同源 self._device，
            #   消除"模型按 torch.cuda.is_available() 探针 / 张量按 self._device 配置"双源分叉
            #   导致的模型-张量设备不一致（Expected all tensors on same device）。
            _dev = getattr(self, "_device", "cpu")
            if _dev not in ("cpu", None, ""):
                self._temporal_model = self._temporal_model.to(_dev)

            _logger.info("时序模型: %s, 输入维度=%d", self._config.temporal_model, input_dim)

        except Exception as e:
            _logger.warning("时序模型初始化失败: %s", e)
            self._temporal_model = None

    def _init_consciousness_space(self):
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry

            seeds = {
                "视频": 0.8, "运动": 0.7, "物体": 0.6,
                "场景": 0.6, "动作": 0.7, "变化": 0.5,
            }
            reg = ConsciousnessRegistry.get_instance()
            if reg is not None and reg.ok:
                # 全局意识空间统一：投影空间（统一概念表 + full 同步）
                self._consciousness_space = reg.create_projected_space(
                    "video_temporal", self._config.consciousness_dim, "full", seeds)
            else:
                # L8 降级：注册中心不可用，退回独立空间
                from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace
                self._consciousness_space = HilbertConsciousnessSpace(
                    dim=self._config.consciousness_dim
                )
                for name, weight in seeds.items():
                    self._consciousness_space.register_concept(name, prior_weight=weight)

            _logger.info("意识空间: 维度=%d", self._config.consciousness_dim)

        except Exception as e:
            _logger.warning("意识空间未找到，使用简化版本: %s", e)
            self._consciousness_space = None

    def _process_temporal(self, features: np.ndarray, flow: np.ndarray,
                          depth: np.ndarray = None,
                          detection_vec: np.ndarray = None) -> np.ndarray:
        import torch

        if self._temporal_model is None:
            return features

        self._feature_buffer.append(features)

        flow_scalar = float(np.linalg.norm(flow))
        self._flow_buffer.append(np.array([flow_scalar]))

        # [P509] 深度通道（与光流对称统一）：depth 非 None 时同流程进时序建模
        depth_buffer_used = False
        if depth is not None:
            self._depth_buffer.append(np.array([float(depth)]))
            depth_buffer_used = True

        # [P579] 检测语义通道（与深度通道完全同构）：use_detection_semantics 且
        # detection_vec 非 None 时进 detection 缓冲，后续补零对齐 + 拼列进时序输入。
        detection_buffer_used = False
        if (detection_vec is not None
                and getattr(self._config, 'use_detection_semantics', False)):
            det_dim = int(getattr(self._config, 'detection_dim', 88))
            det_arr = np.asarray(detection_vec, dtype=np.float32).reshape(-1)
            if det_arr.size >= det_dim:
                det_arr = det_arr[:det_dim]
            else:
                det_arr = np.pad(det_arr, (0, det_dim - det_arr.size))
            # 懒建缓冲（CVU __init__ 通常已建；此处兜底防 AttributeError）
            if not hasattr(self, '_detection_buffer') or self._detection_buffer is None:
                from collections import deque
                self._detection_buffer = deque(maxlen=self._config.sequence_length)
            self._detection_buffer.append(det_arr)
            detection_buffer_used = True

        if len(self._feature_buffer) < 2:
            return features

        seq_features = list(self._feature_buffer)
        seq_flows = list(self._flow_buffer)

        while len(seq_features) < self._config.sequence_length:
            seq_features.insert(0, np.zeros(self._feature_dim))
            seq_flows.insert(0, np.zeros(1))

        seq_features = np.array(seq_features)
        seq_flows = np.array(seq_flows)

        cols = [seq_features, seq_flows]

        if depth_buffer_used:
            seq_depths = list(self._depth_buffer)
            while len(seq_depths) < self._config.sequence_length:
                seq_depths.insert(0, np.zeros(1))
            cols.append(np.array(seq_depths))

        # [P579] 检测向量补零对齐到 sequence_length（与深度同一套插零逻辑）
        if detection_buffer_used:
            det_dim = int(getattr(self._config, 'detection_dim', 88))
            seq_dets = list(self._detection_buffer)
            while len(seq_dets) < self._config.sequence_length:
                seq_dets.insert(0, np.zeros(det_dim, dtype=np.float32))
            cols.append(np.array(seq_dets))

        combined = np.concatenate(cols, axis=1)

        tensor = torch.FloatTensor(combined).unsqueeze(0)

        # [P607] 与模型(:53)同源 self._device（L8 兜底 cpu），消除双源设备分叉
        _dev = getattr(self, "_device", "cpu")
        if _dev not in ("cpu", None, ""):
            tensor = tensor.to(_dev)

        with torch.no_grad():
            if self._config.temporal_model == "lstm":
                output, (h_n, c_n) = self._temporal_model(tensor)
                result = output[0, -1, :].cpu().numpy()
            else:
                output = self._temporal_model(tensor)
                result = output[0, -1, :].cpu().numpy()

        return result

    def _update_consciousness(self, temporal_features: np.ndarray) -> Dict[str, Any]:
        if self._consciousness_space is None:
            return {"coherence": 0.0, "entropy": 0.0}

        norm = np.linalg.norm(temporal_features)
        if norm > 0:
            normalized = temporal_features / norm
        else:
            normalized = temporal_features

        try:
            self._consciousness_space.fuse_concepts(
                normalized[:len(self._consciousness_space._concept_weights)]
            )

            state = self._consciousness_space.get_state()
            coherence = float(np.abs(state).mean())

            state_sq = np.abs(state) ** 2
            state_sq = np.clip(state_sq, 1e-10, 1.0)
            entropy = float(-np.sum(state_sq * np.log(state_sq)))

            return {
                "coherence": coherence,
                "entropy": entropy,
                "state_vector": state.tolist(),
            }
        except Exception as e:
            _logger.warning("_update_consciousness 执行失败: %s", e)
            return {"coherence": 0.0, "entropy": 0.0}
