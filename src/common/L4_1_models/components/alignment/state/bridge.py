# -*- coding: utf-8 -*-
"""认知状态↔世界模型表征 双向状态桥接器

核心功能：将认知矩阵的状态空间与表示级世界模型的潜在空间精确对齐。

两种空间的维度对应:
  认知状态空间 (可变维度，取决于认知矩阵输出):
    [energy, attention, entropy, intent_emb(128D), frequency(100D), ...]  → 约 ~240D
    
  世界模型潜在空间 (固定维度 latent_dim=256):
    [z_0, z_1, ..., z_255]  → 256D

  双向投影：不需要手动 pad 填充，而是学习两个投影矩阵：
    cognitive_proj:  认知状态 → latent ( [cognitive_dim] → [latent_dim] )
    inverse_proj:    latent → 认知状态 ( [latent_dim] → [cognitive_dim] )

  投影质量通过重建误差检测：Encode→Decode 往返误差越小 → 对齐质量越高。

与现有 pad-based 方案的区别:
  现有: np.pad(state, (0, 256 - len(state)))  # 粗暴填充，丢失维度语义
  新增: @cognitive_proj                     # 学习投影，保留维度语义

用法:
  bridge = StateBridge(cognitive_dim=240, latent_dim=256)
  latent = bridge.cognitive_to_latent(cognitive_state)    # 投影到latent
  cognitive = bridge.latent_to_cognitive(latent)          # 投影回认知
  quality = bridge.alignment_quality(cognitive_state)      # 评估对齐质量
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("StateBridge")


class StateBridge(BaseModule):
    """认知状态 ↔ 世界模型潜在空间双向桥接器

    [P444] 研究原型：numpy 在线学习，未接入 autograd 训练。
    全工程无真实实例化消费方（prediction_mode.py 中仅为 get_recommended_config() 的
    字符串声明 "module": "state_bridge.StateBridge"，非动态加载；component_set/.../bridge.py
    仅 `from ... import *` re-export）。_cognitive_proj/_inverse_proj 为 ndarray，
    online_improve 用 numpy 梯度外积手动更新，未注册为 torch.nn.Parameter，forward
    路径全为 numpy（@/np.linalg），不在任何计算图/优化器内。当前保持行为不变。

    学习两个投影矩阵，在两种状态空间之间进行精确的双向映射。
    支持在线微调以改善对齐质量。
    """

    def __init__(self, cognitive_dim: int = 240,
                 latent_dim: int = 256,
                 learnable: bool = True):
        self.cognitive_dim = cognitive_dim
        self.latent_dim = latent_dim
        self.learnable = learnable

        s = np.sqrt(2.0 / (cognitive_dim + latent_dim))
        self._cognitive_proj = np.random.randn(
            latent_dim, cognitive_dim).astype(np.float32) * s
        self._inverse_proj = np.random.randn(
            cognitive_dim, latent_dim).astype(np.float32) * s

        self._step = 0
        self._alignment_history: List[float] = []
        self._max_history = 100

    def cognitive_to_latent(self, cognitive_state: np.ndarray) -> np.ndarray:
        """认知状态 → 世界模型 latent

        Args:
            cognitive_state: [cognitive_dim] 认知状态向量
              结构: [energy(1D), attention(1D), entropy(1D),
                      intent_emb(128D), frequency(100D), ...残余]

        Returns:
            latent: [latent_dim] 世界模型潜在向量
        """
        cs = cognitive_state.ravel().astype(np.float32)

        if len(cs) < self.cognitive_dim:
            cs = np.pad(cs, (0, self.cognitive_dim - len(cs)))
        cs = cs[:self.cognitive_dim]

        latent = self._cognitive_proj @ cs

        norm = np.linalg.norm(latent) + 1e-8
        if norm > 15.0:
            latent = latent / norm * 15.0

        return latent.astype(np.float32)

    def latent_to_cognitive(self, latent: np.ndarray) -> np.ndarray:
        """世界模型 latent → 认知状态

        Args:
            latent: [latent_dim] 世界模型预测的潜在向量

        Returns:
            cognitive_state: [cognitive_dim]
        """
        z = latent.ravel().astype(np.float32)[:self.latent_dim]
        if len(z) < self.latent_dim:
            z = np.pad(z, (0, self.latent_dim - len(z)))

        cognitive = self._inverse_proj @ z
        return cognitive.astype(np.float32)

    def cognitive_to_latent_batch(self,
                                   cognitive_batch: np.ndarray) -> np.ndarray:
        """批量投影"""
        batch = np.atleast_2d(cognitive_batch).astype(np.float32)
        batch = batch[:, :self.cognitive_dim]
        if batch.shape[1] < self.cognitive_dim:
            batch = np.pad(
                batch, ((0, 0), (0, self.cognitive_dim - batch.shape[1])))
        return (batch @ self._cognitive_proj.T).astype(np.float32)

    def latent_to_cognitive_batch(self,
                                   latent_batch: np.ndarray) -> np.ndarray:
        """批量反向投影"""
        batch = np.atleast_2d(latent_batch).astype(np.float32)
        batch = batch[:, :self.latent_dim]
        if batch.shape[1] < self.latent_dim:
            batch = np.pad(
                batch, ((0, 0), (0, self.latent_dim - batch.shape[1])))
        return (batch @ self._inverse_proj.T).astype(np.float32)

    def alignment_quality(self, cognitive_state: np.ndarray) -> float:
        """评估对齐质量：往返重建误差

        cognitive → latent → cognitive' → 比较 |cognitive' - cognitive|
        往返误差越小 → 对齐质量越高 → 信息损失越少
        """
        cs = cognitive_state.ravel().astype(np.float32)[:self.cognitive_dim]
        latent = self.cognitive_to_latent(cs)
        reconstructed = self.latent_to_cognitive(latent)
        reconstructed = reconstructed[:len(cs)]

        error = float(np.linalg.norm(cs - reconstructed))
        norm = float(np.linalg.norm(cs)) + 1e-8
        quality = 1.0 / (1.0 + error / norm)

        self._alignment_history.append(quality)
        if len(self._alignment_history) > self._max_history:
            self._alignment_history.pop(0)

        return round(quality, 4)

    def online_improve(self, cognitive_state: np.ndarray,
                        lr: float = 0.005):
        """在线改进投影质量 — 最小化往返重建误差

        在线学习版本：每次处理时逐步优化投影矩阵。
        适合长期运行中自适应改善。
        """
        if not self.learnable:
            return

        self._step += 1
        cs = cognitive_state.ravel().astype(np.float32)[:self.cognitive_dim]

        latent = self.cognitive_to_latent(cs)
        reconstructed = self.latent_to_cognitive(latent)[:len(cs)]

        error = cs - reconstructed

        d_inverse = np.outer(error, latent) * lr
        d_cognitive = self._inverse_proj.T @ error
        d_cognitive = np.outer(d_cognitive, cs) * lr

        self._inverse_proj += d_inverse.astype(np.float32)
        self._cognitive_proj += d_cognitive.astype(np.float32)

        proj_norm = np.linalg.norm(self._cognitive_proj) + 1e-8
        inv_norm = np.linalg.norm(self._inverse_proj) + 1e-8
        if proj_norm > 50.0:
            self._cognitive_proj *= 50.0 / proj_norm
        if inv_norm > 50.0:
            self._inverse_proj *= 50.0 / inv_norm

    def extract_cognitive_dimensions(self, latent: np.ndarray
                                      ) -> Dict[str, float]:
        """从 latent 向量中提取可解释的认知维度

        将投影矩阵的第一行用作解码器，提取：
          - predicted_energy: 下一步能量
          - predicted_attention: 下一步注意力量
          - predicted_entropy: 下一步熵

        Returns:
            {"predicted_energy": 0.72, "predicted_attention": 0.65, ...}
        """
        cognitive = self.latent_to_cognitive(latent)
        result = {}
        if len(cognitive) >= 3:
            result["predicted_energy"] = round(
                float(np.clip(cognitive[0], 0, 1)), 4)
            result["predicted_attention"] = round(
                float(np.clip(cognitive[1], 0, 1)), 4)
            result["predicted_entropy"] = round(
                float(np.clip(cognitive[2], 0, 1)), 4)
        return result

    def compute_latent_gradient(self, cognitive_delta: np.ndarray
                                 ) -> np.ndarray:
        """计算认知状态变化对应的 latent 变化

        用于：认知矩阵检测到变化 → 指导世界模型往哪个方向预测。

        Args:
            cognitive_delta: 认知变化向量 [cognitive_dim]

        Returns:
            latent 空间中的梯度方向 [latent_dim]
        """
        delta = cognitive_delta.ravel().astype(np.float32)[:self.cognitive_dim]
        return self._cognitive_proj @ delta

    def get_average_alignment_quality(self) -> float:
        if not self._alignment_history:
            return 1.0
        return round(float(np.mean(self._alignment_history)), 4)

    def get_params(self) -> Dict[str, np.ndarray]:
        return {
            "cognitive_proj": self._cognitive_proj.copy(),
            "inverse_proj": self._inverse_proj.copy(),
        }

    def set_params(self, params: Dict[str, np.ndarray]):
        if "cognitive_proj" in params:
            self._cognitive_proj = params["cognitive_proj"].astype(np.float32)
        if "inverse_proj" in params:
            self._inverse_proj = params["inverse_proj"].astype(np.float32)

    def save(self, path: str):
        np.savez_compressed(
            path,
            cognitive_proj=self._cognitive_proj,
            inverse_proj=self._inverse_proj,
            cognitive_dim=np.int32(self.cognitive_dim),
            latent_dim=np.int32(self.latent_dim),
        )

    @classmethod
    def load(cls, path: str) -> StateBridge:
        data = np.load(path, allow_pickle=True)
        inst = cls(
            cognitive_dim=int(data["cognitive_dim"]),
            latent_dim=int(data["latent_dim"]))
        inst._cognitive_proj = data["cognitive_proj"].astype(np.float32)
        inst._inverse_proj = data["inverse_proj"].astype(np.float32)
        return inst

    def reset(self):
        self._step = 0
        self._alignment_history.clear()
