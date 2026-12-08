# -*- coding: utf-8 -*-
"""
# [P526 归位合并 2026-10-09] 本文件为 SNN 训练器（历史训练孤岛）：
#   - 训练循环机制已由 WholeBrainTrainingEngine + TrainableComponent.train_step()
#     统一承担（P145/P360 规则），不独立运行训练
#   - 保留价值：SimpleClassificationDataset / create_simple_classification_dataloaders
#     数据集工具（SNN 组件验证数据），由 snn/learning/__init__.py 导出使用
#   - 归位合并处理：修复缺失 import（BaseTrainableComponent），训练逻辑标注为引擎统一训练
#   - 原 [P360] DEPRECATED — 训练孤岛标注维持
"""

import logging
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # [P526] 归位修复：缺 import → NameError
from ..processor import SNNProcessor
from common.L2_0_tools.training.config_loader import get_training_config

_logger = logging.getLogger("SNNTrainer")


class SimpleClassificationDataset(Dataset):
    """
    简单分类数据集 - 用于SNN窄任务训练验证

    生成固定维度的向量样本和对应的分类标签。
    每个类别有一个中心向量，样本在中心周围加噪声生成。
    """

    def __init__(self, num_classes: int = 5, input_size: int = 100,
                 samples_per_class: int = 50, noise_std: float = 0.3,
                 seed: int = 42):
        self.num_classes = num_classes
        self.input_size = input_size
        self.samples_per_class = samples_per_class
        self.noise_std = noise_std

        rng = np.random.RandomState(seed)

        self._class_centers = rng.randn(num_classes, input_size).astype(np.float32)
        self._class_centers = self._class_centers / np.linalg.norm(
            self._class_centers, axis=1, keepdims=True
        )

        self.samples = []
        self.labels = []

        for cls_idx in range(num_classes):
            center = self._class_centers[cls_idx]
            for _ in range(samples_per_class):
                noise = rng.randn(input_size).astype(np.float32) * noise_std
                sample = center + noise
                sample = np.clip(sample, -1.0, 1.0)
                self.samples.append(sample)
                self.labels.append(cls_idx)

        indices = list(range(len(self.samples)))
        rng.shuffle(indices)
        self.samples = [self.samples[i] for i in indices]
        self.labels = [self.labels[i] for i in indices]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = torch.from_numpy(self.samples[idx]).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return sample, label


class SNNTrainer(BaseTrainableComponent):
    """
    SNN 训练器 - 窄任务训练管理（已改造为 TrainableComponent）

    支持训练 SNNProcessor 中的 temporal/generic 模型进行分类任务。

    [P297 定位] 窄任务验证训练器（持外部 SNNProcessor + 自建 optimizer + train_epoch 循环）。
    [P346 改造] 新增 train_step() 统一训练接口，窄任务验证逻辑保留为过渡期方法。
    全脑统一训练由 WholeBrainTrainingEngine 负责。
    """

    def get_component_name(self) -> str:
        return "snn"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：SNN 分类损失

        batch 键名：
          - spike_input: 脉冲输入 [B, T, N]
          - labels: 分类标签 [B]
        """
        spike_input = batch.get("spike_input")
        labels = batch.get("labels")
        if spike_input is None or labels is None:
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

        # 前向计算
        output = self.snn(spike_input)
        loss = F.cross_entropy(output, labels)

        return TrainStepResult(loss=loss, metrics={"snn_loss": float(loss.item())})

    def __init__(self, snn_processor: SNNProcessor,
                 task_type: str = 'generic',
                 num_classes: int = 5,
                 learning_rate: Optional[float] = None,
                 device: Optional[torch.device] = None):
        self.snn = snn_processor
        self.task_type = task_type
        self.num_classes = num_classes
        self.device = device or snn_processor._snn_device

        config_loader = get_training_config()
        optimizer_cfg = config_loader.get_optimizer_config()

        if learning_rate is None:
            learning_rate = optimizer_cfg.base_lr

        if task_type == 'temporal':
            self._model = snn_processor.spiking_models['temporal']
        elif task_type == 'vision':
            self._model = snn_processor.spiking_models['vision']
        else:
            self._model = snn_processor.spiking_models['generic']

        self._classifier = nn.Linear(
            self._get_output_size(), num_classes
        ).to(self.device)

        all_params = list(self._model.parameters()) + list(self._classifier.parameters())
        self.optimizer = config_loader.build_optimizer(
            all_params,
            lr=learning_rate,
            weight_decay=optimizer_cfg.base_weight_decay,
        )
        self.criterion = nn.CrossEntropyLoss()

        self.train_losses: List[float] = []
        self.train_accs: List[float] = []
        self.val_losses: List[float] = []
        self.val_accs: List[float] = []

    def _get_output_size(self) -> int:
        if self.task_type == 'temporal':
            return self._model.output_size
        elif self.task_type == 'vision':
            return self._model.num_classes if hasattr(self._model, 'num_classes') else 10
        else:
            layer = self._model
            if hasattr(layer, 'linear') and hasattr(layer.linear, 'out_features'):
                return layer.linear.out_features
            if hasattr(layer, 'out_features'):
                return layer.out_features
            return 50

    def _forward_with_classifier(self, x: torch.Tensor) -> torch.Tensor:
        self._model.reset_state()

        if self.task_type == 'temporal':
            output_spikes, _ = self._model(x)
        elif self.task_type == 'vision':
            output_spikes = self._model(x)
        else:
            output_spikes = self._model(x)

        if output_spikes.dim() == 3:
            pooled = output_spikes.mean(dim=-1)
        elif output_spikes.dim() == 4:
            pooled = output_spikes.mean(dim=(-1, -2, -3))
        else:
            pooled = output_spikes

        logits = self._classifier(pooled)
        return logits

    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:

        import warnings as _w; _w.warn(f"[P360] train_epoch() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        self._model.train()
        self._classifier.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            spike_inputs = self.snn.pulse_encoder.encode(
                inputs, encoding_type='rate'
            )

            if spike_inputs.dim() == 2:
                spike_inputs = spike_inputs.unsqueeze(0)
            if spike_inputs.dim() == 3 and spike_inputs.shape[0] != inputs.shape[0]:
                pass

            if self.task_type != 'vision':
                if spike_inputs.dim() == 2:
                    spike_inputs = spike_inputs.unsqueeze(-1).expand(
                        -1, -1, self.snn.time_steps
                    )
                elif spike_inputs.dim() == 3 and spike_inputs.shape[-1] != self.snn.time_steps:
                    spike_inputs = spike_inputs.unsqueeze(-1).expand(
                        -1, -1, self.snn.time_steps
                    )

            self.optimizer.zero_grad()
            logits = self._forward_with_classifier(spike_inputs)
            loss = self.criterion(logits, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / len(dataloader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        self._model.eval()
        self._classifier.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                spike_inputs = self.snn.pulse_encoder.encode(
                    inputs, encoding_type='rate'
                )

                if self.task_type != 'vision':
                    if spike_inputs.dim() == 2:
                        spike_inputs = spike_inputs.unsqueeze(-1).expand(
                            -1, -1, self.snn.time_steps
                        )
                    elif spike_inputs.dim() == 3 and spike_inputs.shape[-1] != self.snn.time_steps:
                        spike_inputs = spike_inputs.unsqueeze(-1).expand(
                            -1, -1, self.snn.time_steps
                        )

                logits = self._forward_with_classifier(spike_inputs)
                loss = self.criterion(logits, targets)

                total_loss += loss.item()
                _, predicted = logits.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / len(dataloader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 20, verbose: bool = True) -> Dict[str, Any]:
        best_val_acc = 0.0
        best_state = None

        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {
                    'model': {k: v.clone() for k, v in self._model.state_dict().items()},
                    'classifier': {k: v.clone() for k, v in self._classifier.state_dict().items()},
                    'epoch': epoch,
                    'val_acc': val_acc,
                }

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                _logger.info(
                    f'Epoch {epoch+1}/{epochs} - '
                    f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - '
                    f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%'
                )

        if best_state is not None:
            self._model.load_state_dict(best_state['model'])
            self._classifier.load_state_dict(best_state['classifier'])

        return {
            'best_val_acc': best_val_acc,
            'best_epoch': best_state['epoch'] if best_state else -1,
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
        }

    def get_trainable_params(self):
        return list(self._model.parameters()) + list(self._classifier.parameters())

    def state_dict(self):
        return {
            'model': self._model.state_dict(),
            'classifier': self._classifier.state_dict(),
            'task_type': self.task_type,
            'num_classes': self.num_classes,
        }

    def load_state_dict(self, state_dict: Dict):
        self._model.load_state_dict(state_dict['model'])
        self._classifier.load_state_dict(state_dict['classifier'])

    def get_flat_state_dict(self) -> Dict[str, torch.Tensor]:
        """获取扁平化的 state_dict，用于 StorageLayer 保存"""
        flat = {}
        for k, v in self._model.state_dict().items():
            flat[f'{self.task_type}_model.{k}'] = v.detach().cpu()
        for k, v in self._classifier.state_dict().items():
            flat[f'{self.task_type}_classifier.{k}'] = v.detach().cpu()
        return flat

    def load_flat_state_dict(self, flat_state: Dict[str, torch.Tensor]):
        """从扁平化的 state_dict 加载"""
        model_state = {}
        clf_state = {}
        prefix_model = f'{self.task_type}_model.'
        prefix_clf = f'{self.task_type}_classifier.'

        for k, v in flat_state.items():
            if k.startswith(prefix_model):
                model_state[k[len(prefix_model):]] = v
            elif k.startswith(prefix_clf):
                clf_state[k[len(prefix_clf):]] = v

        if model_state:
            self._model.load_state_dict(model_state)
        if clf_state:
            self._classifier.load_state_dict(clf_state)

    def save_to_storage(self, storage, name: str, version: str = None,
                        step: int = None, loss: float = None) -> Optional[str]:
        """通过 StorageLayer 保存权重

        Args:
            storage: StorageLayer 实例
            name: 模型标识名
            version: 版本号
            step: 训练步数
            loss: 当前 loss

        Returns:
            保存路径，失败返回 None
        """
        state_dict = self.get_flat_state_dict()
        arch = f'snn_{self.task_type}_classes{self.num_classes}'
        return storage.save_model_weights(
            name=name,
            state_dict=state_dict,
            version=version,
            arch=arch,
            step=step,
            loss=loss,
        )

    def load_from_storage(self, storage, name: str,
                          version: str = None,
                          verify_hash: bool = True) -> bool:
        """从 StorageLayer 加载权重

        Args:
            storage: StorageLayer 实例
            name: 模型标识名
            version: 版本号
            verify_hash: 是否校验哈希

        Returns:
            是否成功加载
        """
        state_dict = storage.load_model_weights(
            name=name,
            version=version,
            verify_hash=verify_hash,
        )
        if state_dict is None:
            return False
        self.load_flat_state_dict(state_dict)
        return True


def create_simple_classification_dataloaders(
    num_classes: int = 5,
    input_size: int = 100,
    samples_per_class: int = 50,
    batch_size: int = 16,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    创建简单分类任务的训练/验证数据加载器

    Args:
        num_classes: 类别数
        input_size: 输入向量维度
        samples_per_class: 每类样本数
        batch_size: 批大小
        val_split: 验证集比例
        seed: 随机种子

    Returns:
        (train_loader, val_loader)
    """
    full_dataset = SimpleClassificationDataset(
        num_classes=num_classes,
        input_size=input_size,
        samples_per_class=samples_per_class,
        seed=seed,
    )

    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=DeviceAdapter.get_instance().get_generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
