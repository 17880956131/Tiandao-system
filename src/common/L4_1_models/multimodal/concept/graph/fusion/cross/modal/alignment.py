#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨模态对齐模块 - 对齐不同模态的特征表示
"""

import numpy as np
import logging
import time
from typing import List, Tuple
from common.L1_0_definitions.types.multimodal.cross_modal_types import ModalityType
_logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("alignment 执行失败: %s", e)
    _HAS_TORCH = False
    import types
    torch = None
    nn = types.SimpleNamespace(Module=object, Parameter=object, ParameterDict=dict)


from common.L3_0_base import BaseModule
class CrossModalAlignment(nn.Module, BaseModule):
    """跨模态对齐模块

    [P444] 对齐矩阵更新为 numpy 自研梯度（对比学习风格），非 autograd，研究原型，未接入 unified_training
    [P444-torch化 2026-10-01] 六对对齐矩阵已注册 nn.ParameterDict（str key 如 "text_VISUAL"，
        内部保留 tuple→str 映射 _tuple_to_str）；align_features/compute_similarity 双分支
        （torch 张量输入走 autograd，numpy 输入走原 numpy 兼容路径）；update_alignment 仍为
        对比学习风格手动梯度更新，经 no_grad copy_ 写回 Parameter.data；未接入 unified_training
    """

    #: 与原实现一致的六对模态（两两：TEXT/VISUAL/AUDIO/CONCEPT）
    _PAIRS = (
        (ModalityType.TEXT, ModalityType.VISUAL),
        (ModalityType.TEXT, ModalityType.AUDIO),
        (ModalityType.VISUAL, ModalityType.AUDIO),
        (ModalityType.TEXT, ModalityType.CONCEPT),
        (ModalityType.VISUAL, ModalityType.CONCEPT),
        (ModalityType.AUDIO, ModalityType.CONCEPT),
    )

    @staticmethod
    def _str_key(src_modality: ModalityType, tgt_modality: ModalityType) -> str:
        return f"{src_modality.value}_{tgt_modality.value}"

    def __init__(self, embedding_dim: int = 512, alignment_method: str = "contrastive"):
        """
        初始化跨模态对齐模块

        Args:
          embedding_dim: 嵌入维度
          alignment_method: 对齐方法
        """
        nn.Module.__init__(self)
        self.embedding_dim = embedding_dim
        self.alignment_method = alignment_method

        # tuple→str 映射（ParameterDict 仅接受 str key）
        self._tuple_to_str = {
            (a, b): self._str_key(a, b) for a, b in self._PAIRS
        }

        # 对齐矩阵：torch 可用时注册为 nn.Parameter（可微可训练），否则 L8 降级为 numpy
        if _HAS_TORCH:
            self.alignment_matrices = nn.ParameterDict({
                self._str_key(a, b): nn.Parameter(torch.eye(embedding_dim))
                for a, b in self._PAIRS
            })
        else:
            self.alignment_matrices = {
                self._str_key(a, b): np.eye(embedding_dim)
                for a, b in self._PAIRS
            }

        # 对齐历史
        self.alignment_history = []

        logging.info(f"跨模态对齐模块初始化完成,方法: {alignment_method}")

    def _resolve_key(self, src_modality: ModalityType, tgt_modality: ModalityType):
        """解析 (src,tgt) 对应的矩阵 str key；原实现找不到时回退查反向对。

        Returns:
          (str_key, is_reverse)；两者均查不到时返回 (None, False)
        """
        k = self._str_key(src_modality, tgt_modality)
        if k in self.alignment_matrices:
            return k, False
        kr = self._str_key(tgt_modality, src_modality)
        if kr in self.alignment_matrices:
            return kr, True
        return None, False

    def _matrix_as_numpy(self, key: str) -> np.ndarray:
        m = self.alignment_matrices[key]
        if _HAS_TORCH:
            return m.detach().cpu().numpy()
        return m

    @staticmethod
    def _as_np(x) -> np.ndarray:
        if _HAS_TORCH and isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def align_features(self, src_features: np.ndarray, src_modality: ModalityType,
                       tgt_modality: ModalityType) -> np.ndarray:
        """对齐特征到目标模态空间"""
        if src_modality == tgt_modality:
            if _HAS_TORCH and isinstance(src_features, torch.Tensor):
                return src_features.clone()
            return src_features.copy()

        key, _ = self._resolve_key(src_modality, tgt_modality)
        if key is None:
            if _HAS_TORCH and isinstance(src_features, torch.Tensor):
                return src_features.clone()
            return src_features.copy()

        if _HAS_TORCH and isinstance(src_features, torch.Tensor):
            # autograd 路径：矩阵乘经 nn.Parameter，参与计算图
            aligned = src_features @ self.alignment_matrices[key]
            norm = aligned.norm()
            if norm > 0:
                aligned = aligned / norm
            return aligned

        # numpy 兼容路径（行为与原实现一致）
        alignment_matrix = self._matrix_as_numpy(key)
        aligned = np.dot(src_features, alignment_matrix)

        norm = np.linalg.norm(aligned)
        if norm > 0:
            aligned = aligned / norm

        return aligned

    def compute_similarity(self, features1: np.ndarray, features2: np.ndarray,
                           modality1: ModalityType, modality2: ModalityType) -> float:
        """计算跨模态相似度"""
        if modality1 != modality2:
            features1_aligned = self.align_features(features1, modality1, modality2)
        else:
            if _HAS_TORCH and isinstance(features1, torch.Tensor):
                features1_aligned = features1.clone()
            else:
                features1_aligned = features1.copy()

        if _HAS_TORCH and (isinstance(features1_aligned, torch.Tensor)
                           or isinstance(features2, torch.Tensor)):
            f1 = features1_aligned if isinstance(features1_aligned, torch.Tensor) \
                else torch.as_tensor(np.asarray(features1_aligned), dtype=torch.float32)
            f2 = features2 if isinstance(features2, torch.Tensor) \
                else torch.as_tensor(np.asarray(features2), dtype=torch.float32)
            dot_product = (f1 * f2).sum()
            norm1 = f1.norm()
            norm2 = f2.norm()
            if norm1 > 0 and norm2 > 0:
                return max(0.0, float((dot_product / (norm1 * norm2))))
            return 0.0

        dot_product = np.dot(features1_aligned, features2)
        norm1 = np.linalg.norm(features1_aligned)
        norm2 = np.linalg.norm(features2)

        if norm1 > 0 and norm2 > 0:
            return max(0.0, dot_product / (norm1 * norm2))
        return 0.0

    def update_alignment(self, src_modality: ModalityType, tgt_modality: ModalityType,
                         pairs: List[Tuple[np.ndarray, np.ndarray]], learning_rate: float = 0.01):
        """更新对齐矩阵(对比学习风格)

        权重本体已是 nn.Parameter；此处仍保留原手动梯度更新语义，
        通过 no_grad copy_ 写回 Parameter.data（不创建计算图）。
        """
        key, _ = self._resolve_key(src_modality, tgt_modality)
        if key is None:
            logging.warning(f"未找到{(src_modality, tgt_modality)}的对齐矩阵")
            return

        current_matrix = self._matrix_as_numpy(key).copy()
        gradient = np.zeros_like(current_matrix)

        for src_feat, tgt_feat in pairs:
            src_feat_np = self._as_np(src_feat)
            tgt_feat_np = self._as_np(tgt_feat)
            aligned = np.dot(src_feat_np, current_matrix)
            error = aligned - tgt_feat_np
            gradient += np.outer(src_feat_np, error)

        updated_matrix = current_matrix - learning_rate * gradient

        for i in range(updated_matrix.shape[1]):
            col_norm = np.linalg.norm(updated_matrix[:, i])
            if col_norm > 0:
                updated_matrix[:, i] /= col_norm

        if _HAS_TORCH:
            with torch.no_grad():
                self.alignment_matrices[key].copy_(
                    torch.as_tensor(updated_matrix, dtype=torch.float32))
        else:
            self.alignment_matrices[key] = updated_matrix

        self.alignment_history.append({
            'time': time.time(),
            'pairs': len(pairs),
            'update': np.linalg.norm(gradient)
        })

        logging.info(f"更新{key}对齐矩阵,梯度范数: {np.linalg.norm(gradient):.4f}")
