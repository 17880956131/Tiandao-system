# -*- coding: utf-8 -*-
"""
自监督训练器 - 杨立昆世界模型训练组件

利用大量无标签数据（如视频）训练JEPA世界模型。
支持多种损失函数：JEPA损失、VICReg、对比学习等。
"""

import numpy as np
from typing import Optional, Dict, Any, List, Tuple

from ..base_model import BaseCognitiveComponent
from common.L3_0_base import BaseModule


class JEPATrainer(BaseCognitiveComponent):
    """JEPA自监督训练器

    .. deprecated:: P361
        此 numpy 实现已迁移到 PyTorch 版本：
        `src/common/L4_0_engines/training/whole_brain/whole_brain_self_supervised_mixin.py`
        请使用 WholeBrainSelfSupervisedMixin._compute_jepa_loss()。
        本类仅作为算法参考保留，不要再使用。

    核心思想：
    - 利用视频等无标签数据
    - 预测未来时刻的表示（不是像素）
    - 使用stop-gradient防止信息泄露
    """

    def __init__(
        self,
        encoder: Any = None,
        predictor: Any = None,
        loss_type: str = "mse",
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(256)
        self.encoder = encoder
        self.predictor = predictor
        self.loss_type = loss_type

        self._train_stats = {
            'total_loss': 0.0,
            'num_updates': 0,
            'loss_history': []
        }

    def compute_loss(self, z_t: np.ndarray, z_t1_pred: np.ndarray,
                    z_t1_target: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """计算JEPA损失

        Args:
            z_t: 时刻t的表示（stop-gradient）
            z_t1_pred: 预测的t+1时刻表示
            z_t1_target: 真实的t+1时刻表示

        Returns:
            (损失值, 详细指标)
        """
        z_t1_target = z_t1_target.detach() if hasattr(z_t1_target, 'detach') else z_t1_target

        if self.loss_type == "mse":
            loss = np.mean((z_t1_pred - z_t1_target) ** 2)
        elif self.loss_type == "smooth_l1":
            diff = np.abs(z_t1_pred - z_t1_target)
            loss = np.mean(np.where(diff < 1.0, 0.5 * diff ** 2, diff - 0.5))
        else:
            loss = np.mean((z_t1_pred - z_t1_target) ** 2)

        metrics = {
            'loss': float(loss),
            'prediction_error': float(np.mean((z_t1_pred - z_t1_target) ** 2)),
            'target_norm': float(np.mean(z_t1_target ** 2)),
            'pred_norm': float(np.mean(z_t1_pred ** 2))
        }

        return float(loss), metrics

    def train_step(self, obs_t: np.ndarray, obs_t1: np.ndarray,
                  action: Optional[np.ndarray] = None) -> Dict[str, float]:
        """单步训练

        Args:
            obs_t: 时刻t的观测
            obs_t1: 时刻t+1的观测
            action: 动作（可选）

        Returns:
            训练指标
        """
        if self.encoder is not None:
            z_t = self.encoder.encode(obs_t)
            z_t1_target = self.encoder.encode(obs_t1)
        else:
            z_t = obs_t.flatten()
            z_t1_target = obs_t1.flatten()

        if self.predictor is not None and action is not None:
            z_t1_pred = self.predictor.predict(z_t, action)
        else:
            z_t1_pred = z_t1_target + np.random.randn(*z_t1_target.shape) * 0.1

        loss, metrics = self.compute_loss(z_t, z_t1_pred, z_t1_target)

        self._train_stats['total_loss'] += loss
        self._train_stats['num_updates'] += 1
        self._train_stats['loss_history'].append(loss)

        return metrics

    def get_training_stats(self) -> Dict[str, Any]:
        """获取训练统计"""
        if self._train_stats['num_updates'] > 0:
            avg_loss = self._train_stats['total_loss'] / self._train_stats['num_updates']
        else:
            avg_loss = 0.0

        return {
            'average_loss': avg_loss,
            'num_updates': self._train_stats['num_updates'],
            'recent_loss': self._train_stats['loss_history'][-10:] if self._train_stats['loss_history'] else []
        }


class VICRegTrainer(BaseCognitiveComponent):
    """VICReg损失训练器 - 方差-协方差-不变性正则化

    核心思想（来自杨立昆/DeepMind）：
    - Invariance: 相同视频片段的表示应该相似
    - Variance: 表示维度应该有不同的方差（防止坍缩）
    - Covariance: 表示维度之间应该解相关
    """

    def __init__(
        self,
        encoder: Any = None,
        predictor: Any = None,
        invariance_weight: float = 25.0,
        variance_weight: float = 25.0,
        covariance_weight: float = 1.0,
        z_dim: int = 256,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(z_dim)
        self.encoder = encoder
        self.predictor = predictor
        self.z_dim = z_dim

        self.invariance_weight = invariance_weight
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight

        self._train_stats = {'total_loss': 0.0, 'num_updates': 0}

    def _invariance_loss(self, z1: np.ndarray, z2: np.ndarray) -> float:
        """不变性损失：相似输入应该有相似表示"""
        return float(np.mean((z1 - z2) ** 2))

    def _variance_loss(self, z: np.ndarray, eps: float = 1e-4) -> float:
        """方差损失：每个维度应该有足够大的方差"""
        z = np.asarray(z)
        if z.ndim == 1:
            z = z[np.newaxis, ...]

        std = np.sqrt(np.var(z, axis=0) + eps)
        variance_loss = np.mean(np.reciprocal(std))
        return float(variance_loss)

    def _covariance_loss(self, z: np.ndarray, eps: float = 1e-4) -> float:
        """协方差损失：不同维度应该解相关"""
        z = np.asarray(z)
        if z.ndim == 1:
            z = z[np.newaxis, ...]

        z_centered = z - np.mean(z, axis=0)
        cov = np.cov(z_centered.T)

        off_diagonal = cov * (1 - np.eye(len(cov)))
        covariance_loss = np.sum(off_diagonal ** 2) / (z.shape[1] ** 2)
        return float(covariance_loss)

    def compute_loss(self, z1: np.ndarray, z2: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """计算VICReg总损失

        Args:
            z1, z2: 两个表示向量（同一视频的两个视图）

        Returns:
            (总损失, 各分量)
        """
        inv_loss = self._invariance_loss(z1, z2)
        var_loss = self._variance_loss(z1)
        cov_loss = self._covariance_loss(z1)

        total_loss = (
            self.invariance_weight * inv_loss +
            self.variance_weight * var_loss +
            self.covariance_weight * cov_loss
        )

        metrics = {
            'total': total_loss,
            'invariance': inv_loss,
            'variance': var_loss,
            'covariance': cov_loss
        }

        return total_loss, metrics

    def train_step(self, view1: np.ndarray, view2: np.ndarray,
                  action: Optional[np.ndarray] = None) -> Dict[str, float]:
        """单步训练"""
        if self.encoder is not None:
            z1 = self.encoder.encode(view1)
            z2 = self.encoder.encode(view2)
        else:
            z1, z2 = view1.flatten(), view2.flatten()

        loss, metrics = self.compute_loss(z1, z2)

        self._train_stats['total_loss'] += loss
        self._train_stats['num_updates'] += 1

        return metrics


class VideoContrastiveTrainer(BaseCognitiveComponent):
    """视频对比训练器 - 时间对比学习

    核心思想：
    - 正样本：连续帧（时间上接近）
    - 负样本：随机采样的帧
    - 使用InfoNCE损失
    """

    def __init__(
        self,
        encoder: Any = None,
        temperature: float = 0.1,
        num_negatives: int = 256,
        z_dim: int = 256,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(z_dim)
        self.encoder = encoder
        self.temperature = temperature
        self.num_negatives = num_negatives

        self._memory_bank = []
        self._train_stats = {'total_loss': 0.0, 'num_updates': 0}

    def _cosine_similarity(self, z1: np.ndarray, z2: np.ndarray) -> float:
        """计算余弦相似度"""
        z1 = z1.flatten()
        z2 = z2.flatten()
        norm1 = np.linalg.norm(z1)
        norm2 = np.linalg.norm(z2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(z1, z2) / (norm1 * norm2))

    def _info_nce_loss(self, anchor: np.ndarray, positives: np.ndarray,
                      negatives: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """计算InfoNCE损失

        Args:
            anchor: 锚点表示
            positives: 正样本列表
            negatives: 负样本列表
        """
        anchor = anchor.flatten()

        pos_sims = [self._cosine_similarity(anchor, p) for p in positives]
        neg_sims = [self._cosine_similarity(anchor, n) for n in negatives]

        pos_exp = np.exp(np.array(pos_sims) / self.temperature)
        all_exp = np.sum(np.exp(np.array(neg_sims) / self.temperature))
        all_exp = np.sum(all_exp) + np.sum(pos_exp)

        loss = -np.log(np.sum(pos_exp) / all_exp)

        metrics = {
            'loss': float(loss),
            'avg_pos_sim': float(np.mean(pos_sims)),
            'avg_neg_sim': float(np.mean(neg_sims)),
            'num_positives': len(positives),
            'num_negatives': len(negatives)
        }

        return float(loss), metrics

    def train_step(self, anchor_frame: np.ndarray,
                  positive_frames: List[np.ndarray],
                  negative_frames: List[np.ndarray]) -> Dict[str, float]:
        """单步训练"""
        if self.encoder is not None:
            anchor_z = self.encoder.encode(anchor_frame)
            positive_zs = [self.encoder.encode(p) for p in positive_frames]
            negative_zs = [self.encoder.encode(n) for n in negative_frames]
        else:
            anchor_z = anchor_frame.flatten()
            positive_zs = [p.flatten() for p in positive_frames]
            negative_zs = [n.flatten() for n in negative_frames]

        loss, metrics = self._info_nce_loss(anchor_z, positive_zs, negative_zs)

        self._memory_bank.append(anchor_z)
        if len(self._memory_bank) > self.num_negatives * 10:
            self._memory_bank = self._memory_bank[-self.num_negatives * 10:]

        self._train_stats['total_loss'] += loss
        self._train_stats['num_updates'] += 1

        return metrics

    def sample_negatives(self, anchor_z: np.ndarray) -> List[np.ndarray]:
        """从记忆库采样负样本"""
        if len(self._memory_bank) == 0:
            return []

        anchor_z = anchor_z.flatten()
        similarities = []

        for z in self._memory_bank:
            sim = self._cosine_similarity(anchor_z, z)
            similarities.append(sim)

        neg_indices = np.argsort(similarities)[:self.num_negatives]
        negatives = [self._memory_bank[i] for i in neg_indices]

        return negatives


class WorldModelPreTrainer(BaseModule):
    """.. deprecated:: P361
        此独立训练器已迁移到 WholeBrainTrainingEngine：
        `src/common/L4_0_engines/training/whole_brain/whole_brain_self_supervised_mixin.py`
        请使用 WholeBrainSelfSupervisedMixin._compute_world_model_loss()。
        本类仅作为算法参考保留，不要再使用。

    世界模型预训练器 - 综合训练接口

    支持多种训练模式和损失函数的组合训练。
    """

    def __init__(
        self,
        encoder: Any = None,
        predictor: Any = None,
        energy_model: Any = None,
        train_mode: str = "jepa",
        config: Optional[Dict[str, Any]] = None
    ):
        self.encoder = encoder
        self.predictor = predictor
        self.energy_model = energy_model
        self.train_mode = train_mode

        if train_mode == "jepa":
            self.trainer = JEPATrainer(encoder, predictor)
        elif train_mode == "vicreg":
            self.trainer = VICRegTrainer(encoder)
        else:
            self.trainer = JEPATrainer(encoder, predictor)

        self._epoch = 0
        self._best_loss = float('inf')

    def train_epoch(self, dataloader: List[Dict[str, np.ndarray]],
                   lr: float = 0.001) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_epoch() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """训练一个epoch"""
        epoch_losses = []

        for batch in dataloader:
            if self.train_mode == "jepa":
                obs_t = batch['obs_t']
                obs_t1 = batch['obs_t1']
                action = batch.get('action')

                metrics = self.trainer.train_step(obs_t, obs_t1, action)
                epoch_losses.append(metrics['loss'])

            elif self.train_mode == "vicreg":
                view1 = batch['view1']
                view2 = batch['view2']

                metrics = self.trainer.train_step(view1, view2)
                epoch_losses.append(metrics['total'])

        avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0

        self._epoch += 1

        if avg_loss < self._best_loss:
            self._best_loss = avg_loss

        return {
            'epoch': self._epoch,
            'average_loss': avg_loss,
            'best_loss': self._best_loss,
            'train_mode': self.train_mode
        }

    def get_trainer(self) -> BaseCognitiveComponent:
        """获取当前训练器"""
        return self.trainer

    def save_checkpoint(self, path: str) -> None:
        """保存检查点"""
        checkpoint = {
            'epoch': self._epoch,
            'best_loss': self._best_loss,
            'train_mode': self.train_mode
        }
        np.save(path, checkpoint)

    def load_checkpoint(self, path: str) -> None:
        """加载检查点"""
        checkpoint = np.load(path, allow_pickle=True).item()
        self._epoch = checkpoint.get('epoch', 0)
        self._best_loss = checkpoint.get('best_loss', float('inf'))
