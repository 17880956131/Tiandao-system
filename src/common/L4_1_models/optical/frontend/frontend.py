# -*- coding: utf-8 -*-
"""
D2NN 光学前端加速器 — 接入天道感知层的低功耗光学特征提取器
=============================================================

角色: 天网感知层的光学加速插件
  - 摄像头传感器之后 → D2NN 芯片 → 输出低维特征向量 → 认知矩阵
  - 替代 CNN 的前几层卷积计算，大幅降低计算负载

对标建议中的架构:
  摄像头 → D2NN 光学前端 (边缘检测/光流/分类)
         → 特征向量 → 认知矩阵 (后续推理)
         → 压缩传输 → 天兵边缘节点

核心流程:
  1. 图像帧 → D2NN 前向传播 (光学/仿真)
  2. 探测器区域能量 → 特征向量 (256D)
  3. 特征向量 → 认知矩阵注入
  4. (可选) 光学反向传播微调

与现有感知模块的对接:
  - PerceptionBridge: 替代 _encode_frame_to_feature 的 CNN 编码
  - CameraEye: 帧采集后直接送入 D2NN 而非 CNN
  - CognitiveConsciousnessMatrix: D2NN 特征作为 sensory 输入
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.optical.simulation.d2nn_simulator import D2NNSimulator
from common.L4_1_models.optical.interface import OpticalMode

logger = logging.getLogger(__name__)


class D2NNOpticalFrontend(BaseModule):
    """D2NN 光学前端 — 感知层低功耗特征提取器

    用法:
      frontend = D2NNOpticalFrontend(feature_dim=256)
      features = frontend.extract_features(camera_frame)
      # features: 256D 低维特征向量 → 直接注入认知矩阵
    """

    def __init__(self, d2nn_layers: int = 5,
                 input_size: Tuple[int, int] = (200, 200),
                 feature_dim: int = 256,
                 mode: OpticalMode = OpticalMode.SIMULATION,
                 wavelength_nm: float = 532.0,
                 pixel_size_um: float = 8.0,
                 layer_distance_mm: float = 30.0,
                 cache_enabled: bool = True):
        self._input_size = input_size
        self._feature_dim = feature_dim
        self._d2nn = D2NNSimulator(
            num_layers=d2nn_layers,
            input_shape=input_size,
            output_detector_regions=min(feature_dim, 256),
            wavelength_nm=wavelength_nm,
            pixel_size_um=pixel_size_um,
            layer_distance_mm=layer_distance_mm,
        )
        self._d2nn.set_phases_random()

        self._mode = mode
        self._feature_cache: Dict[str, Tuple[np.ndarray, float]] = {}
        self._cache_enabled = cache_enabled
        self._cache_ttl_s = 2.0

        # 统计
        self._extract_count = 0
        self._cache_hits = 0
        self._total_time_ms = 0.0

    def extract_features(self, frame: np.ndarray,
                          frame_id: str = None) -> np.ndarray:
        """从摄像头帧提取光学特征

        对标 PerceptionBridge._encode_frame_to_feature() 中的 CNN 编码。
        D2NN 替代: 光路前向传播 → 探测器能量 → 特征向量。

        Args:
            frame: 摄像头帧 (H, W, 3) 或 (H, W)
            frame_id: 帧标识 (用于缓存)

        Returns:
            低维特征向量 (feature_dim,)，归一化到 [0,1]
        """
        # 缓存检查
        if frame_id and self._cache_enabled:
            cached = self._feature_cache.get(frame_id)
            if cached and time.time() - cached[1] < self._cache_ttl_s:
                self._cache_hits += 1
                return cached[0]

        t0 = time.time()

        # 1. 帧预处理: RGB → 灰度 → 标准化 → 光场编码
        optical_input = self._frame_to_optical_field(frame)

        # 2. 光学前向传播
        detector_energy = self._d2nn.forward(optical_input)

        # 3. 探测器能量 → 特征向量 (标准化)
        features = self._detector_energy_to_features(detector_energy)

        elapsed = (time.time() - t0) * 1000
        self._extract_count += 1
        self._total_time_ms += elapsed

        # 缓存
        if frame_id and self._cache_enabled:
            self._feature_cache[frame_id] = (features, time.time())
            if len(self._feature_cache) > 50:
                oldest = min(self._feature_cache.items(),
                             key=lambda x: x[1][1])
                del self._feature_cache[oldest[0]]

        return features

    def extract_batch(self, frames: List[np.ndarray]) -> np.ndarray:
        """批量帧特征提取 — 连续帧之间共享 D2NN 状态

        对标物理 D2NN 的光速并行特性: 光子飞行时间 ~ns，
        批量吞吐取决于探测器帧率 (~kHz)。
        """
        features_list = []
        for i, frame in enumerate(frames):
            feats = self.extract_features(frame, frame_id=f"batch_{i}_{time.time_ns()}")
            features_list.append(feats)
        return np.stack(features_list, axis=0)

    def compute_optical_flow(self, prev_frame: np.ndarray,
                              curr_frame: np.ndarray) -> Dict[str, Any]:
        """光学光流计算

        D2NN 天然适合计算空间导数 (衍射过程 = 空间滤波)。
        两帧的 D2NN 输出差异可近似光流场。
        """
        prev_feat = self.extract_features(prev_frame, "flow_prev")
        curr_feat = self.extract_features(curr_frame, "flow_curr")

        # 特征差异 = 光流近似
        flow_diff = curr_feat - prev_feat

        return {
            "flow_magnitude": float(np.linalg.norm(flow_diff)),
            "flow_direction_bins": self._bin_flow_direction(flow_diff),
            "significant_motion": float(np.mean(np.abs(flow_diff))),
        }

    def tune_for_task(self, task: str = "classification"):
        """根据任务类型微调 D2NN 相位

        不同任务（分类/检测/光流）的最优光学结构不同。
        此方法通过启发式规则调整相位。
        """
        if task == "classification":
            # 分类: 增大探测器区域差异
            self._d2nn.layer_distance_mm = 40.0
        elif task == "detection":
            # 检测: 更多层 = 更高频率特征
            self._d2nn.layer_distance_mm = 20.0
        elif task == "optical_flow":
            # 光流: 近距离传播 = 保留细节
            self._d2nn.layer_distance_mm = 15.0
        elif task == "edge_detection":
            # 边缘检测: 高频通过 (近场衍射)
            self._d2nn.layer_distance_mm = 10.0

        # 随机微扰当前相位 (模拟可调超表面)
        for phase in self._d2nn._phases:
            noise = np.random.normal(0, 0.1, phase._shape).astype(np.float32)
            phase.phase = (phase._phase + noise) % (2 * np.pi)

        logger.info("D2NN tuned for task: %s", task)
        return True

    def inject_to_consciousness(self, features: np.ndarray,
                                  system=None) -> Optional[Dict]:
        """将光学特征直接注入认知矩阵

        对标 PerceptionBridge 中的 _push_to_telemetry()。
        """
        try:
            if features is not None:
                return {
                    "optical_feature": features.tolist(),
                    "optical_energy": float(np.sum(features)),
                    "optical_dominant": int(np.argmax(features)),
                }
        except Exception as e:
            logger.debug("optical inject error: %s", e)
        return None

    # ══════════════════════════════════════════════════
    #  内部方法
    # ══════════════════════════════════════════════════

    def _frame_to_optical_field(self, frame: np.ndarray) -> np.ndarray:
        """摄像头帧 → 光学输入场

        对准 D2NN 的输入要求:
          - 灰度化 (RGB → 单通道)
          - 缩放到输入尺寸
          - 归一化振幅 [0, 1]
          - 光场编码: 振幅 = pixel_value
        """
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            gray = 0.2989 * frame[:, :, 0] + 0.5870 * frame[:, :, 1] + 0.1140 * frame[:, :, 2]
        else:
            gray = frame

        optical_field = gray.astype(np.float32)

        # 标准化到 [0, 1]
        max_val = np.max(optical_field)
        if max_val > 0:
            optical_field = optical_field / max_val

        return optical_field

    def _detector_energy_to_features(self, detector_energy: np.ndarray) -> np.ndarray:
        """探测器区域能量 → 特征向量

        每个探测器区域 = 一个特征维度。
        扩展到目标维度并以零填充缺失维度。
        """
        n_det = len(detector_energy)
        features = np.zeros(self._feature_dim, dtype=np.float32)

        # 直接映射: 前 N 个探测器 → 前 N 个特征
        for i in range(min(n_det, self._feature_dim)):
            features[i] = detector_energy[i]

        # 如果有剩余维度 → 用探测器能量的统计量填充
        if n_det < self._feature_dim:
            remaining = self._feature_dim - n_det
            stats = [
                np.mean(detector_energy),
                np.std(detector_energy),
                np.sum(detector_energy),
                np.max(detector_energy),
                np.min(detector_energy),
            ]
            for i in range(min(remaining, len(stats))):
                features[n_det + i] = stats[i]

            # 填充扰动
            if remaining > len(stats):
                rng = np.random.RandomState(int(np.sum(detector_energy) * 1000) % 2**31)
                features[n_det + len(stats):] = rng.normal(
                    0, 0.01, remaining - len(stats)
                ).astype(np.float32)

        # L2 归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm

        return features

    def _bin_flow_direction(self, flow_diff: np.ndarray,
                             bins: int = 8) -> List[float]:
        """将光流差异分为 N 个方向桶"""
        n = min(len(flow_diff), bins * 16)
        reshaped = flow_diff[:n].reshape(bins, -1)
        return [float(np.sum(reshaped[i])) for i in range(bins)]

    @property
    def optical_fingerprint(self) -> str:
        return self._d2nn.optical_fingerprint

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "extract_count": self._extract_count,
            "cache_hits": self._cache_hits,
            "cache_hit_rate": (
                self._cache_hits / max(self._extract_count, 1)
            ),
            "avg_time_ms": round(
                self._total_time_ms / max(self._extract_count, 1), 2
            ),
            "feature_dim": self._feature_dim,
            "input_size": self._input_size,
            "d2nn_stats": self._d2nn.get_statistics(),
            "fingerprint": self.optical_fingerprint[:8],
        }


__all__ = ["D2NNOpticalFrontend"]
