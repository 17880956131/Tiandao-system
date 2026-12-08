# -*- coding: utf-8 -*-
"""
# [P526 归位合并 2026-10-09] 本文件为主模型语言训练器（历史训练孤岛）：
#   - 真实 NTP 训练机制已由全脑引擎统一语言训练承担
#     （whole_brain_standard_lang_mixin / E2ELanguageBridge 四头自回归，
#     P520-522 训练→checkpoint 闭环）
#   - 保留价值：构造有规律文本序列的数据集工具 + NTP 训练参数参考
#   - 归位合并处理：修复缺失 import（BaseTrainableComponent），训练逻辑标注为引擎统一训练
#   - 原 [P360] DEPRECATED — 训练孤岛标注维持
"""

import logging
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # [P526] 归位修复：缺 import → NameError
from common.L4_0_engines.modeling import SelfAssemblingModel
from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
from common.L2_0_tools.training.config_loader import get_training_config

_logger = logging.getLogger("MainLMTrainer")


# ═══════════════════════════════════════════════════
# 数据集：有规律的文本序列
# ═══════════════════════════════════════════════════

class SimpleTextDataset(Dataset):
    """
    简单文本数据集 - 用于主模型语言模型训练验证

    生成有规律的 token 序列，确保模型可以学到模式并实现 loss 下降。
    直接使用整数 token ID，与模型 vocab_size 对齐。

    模式类型：
    - 重复模式：周期性重复的 token 序列
    - 递增模式：0,1,2,3,4,... 的递增序列
    - 交替模式：两种模式交替出现
    - 镜像模式：前半部分与后半部分对称
    """

    def __init__(self, num_samples: int = 200, seq_len: int = 32,
                 vocab_size: int = 500, seed: int = 42):
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.samples = []

        rng = np.random.RandomState(seed)

        for i in range(num_samples):
            mode = rng.randint(0, 4)
            target_len = seq_len + 1

            if mode == 0:
                pattern_len = rng.randint(3, min(10, seq_len // 3))
                pattern = rng.randint(0, vocab_size, size=pattern_len).tolist()
                tokens = (pattern * (target_len // pattern_len + 1))[:target_len]

            elif mode == 1:
                start = rng.randint(0, max(1, vocab_size - target_len))
                tokens = list(range(start, start + target_len))
                tokens = [t % vocab_size for t in tokens]

            elif mode == 2:
                half_len = target_len // 2
                first = rng.randint(0, vocab_size, size=half_len).tolist()
                tokens = first + first[:target_len - half_len]
                if len(tokens) < target_len:
                    tokens = tokens + [tokens[-1]] * (target_len - len(tokens))

            else:
                a = rng.randint(0, vocab_size)
                b = rng.randint(0, vocab_size)
                tokens = [a if j % 2 == 0 else b for j in range(target_len)]

            assert len(tokens) == target_len, f"len={len(tokens)}, target={target_len}"
            self.samples.append(tokens)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens = self.samples[idx]
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)
        return input_ids, target_ids


# ═══════════════════════════════════════════════════
# 训练器
# ═══════════════════════════════════════════════════

class MainLMTrainer(BaseTrainableComponent):
    """
    主模型语言训练器（已改造为 TrainableComponent）

    用真实的下一词预测训练 SelfAssemblingModel，
    让 loss 脱离 ln(vocab_size) 随机基线。

    [P297 定位] 独立训练控制器（持外部 model + 自建 optimizer + train_epoch 循环）。
    [P346 改造] 新增 train_step() 统一训练接口，窄任务验证逻辑保留为过渡期方法。
    全脑统一训练由 WholeBrainTrainingEngine 负责。
    """

    def get_component_name(self) -> str:
        return "main_lm"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：下一词预测损失

        batch 键名：
          - input_ids: 输入 token [B, T]
          - labels: 目标 token [B, T]
        """
        input_ids = batch.get("input_ids")
        labels = batch.get("labels")
        if input_ids is None or labels is None:
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

        # 前向计算
        logits = self.model(input_ids)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))

        return TrainStepResult(loss=loss, metrics={"lm_loss": float(loss.item())})

    def __init__(self, model: SelfAssemblingModel,
                 learning_rate: Optional[float] = None,
                 max_grad_norm: Optional[float] = None,
                 device: Optional[torch.device] = None):
        self.model = model

        self._config_loader = get_training_config()
        optimizer_cfg = self._config_loader.get_optimizer_config()
        orchestrator_cfg = self._config_loader.get_orchestrator_config()
        scheduler_cfg = self._config_loader.get_scheduler_config()

        if learning_rate is None:
            learning_rate = optimizer_cfg.base_lr
        if max_grad_norm is None:
            max_grad_norm = orchestrator_cfg.grad_clip

        self.max_grad_norm = max_grad_norm

        if device is None:
            self.device = next(model.parameters()).device
        else:
            self.device = device
            model.to(device)

        self.optimizer = self._config_loader.build_optimizer(
            model.parameters(),
            lr=learning_rate,
            weight_decay=optimizer_cfg.base_weight_decay,
            betas=optimizer_cfg.betas,
        )

        self.scheduler = self._config_loader.build_scheduler(
            self.optimizer,
            T_0=scheduler_cfg.T_0,
        )

        self.global_step = 0
        self.train_losses: List[float] = []
        self.best_loss = float('inf')

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_epoch() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_idx, (input_ids, target_ids) in enumerate(dataloader):
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)

            self.optimizer.zero_grad()

            logits, hidden = self.model.lm_forward(input_ids, return_hidden=True)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            )

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            self.train_losses.append(loss.item())

            if batch_idx % 10 == 0:
                _logger.info(
                    "Step %d | loss=%.4f | lr=%.6f",
                    self.global_step, loss.item(),
                    self.scheduler.get_last_lr()[0]
                )

        avg_loss = total_loss / max(num_batches, 1)
        self.scheduler.step()

        if avg_loss < self.best_loss:
            self.best_loss = avg_loss

        return {
            "loss": avg_loss,
            "best_loss": self.best_loss,
            "num_batches": num_batches,
            "global_step": self.global_step,
        }

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        total_correct = 0
        total_tokens = 0

        with torch.no_grad():
            for input_ids, target_ids in dataloader:
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)

                logits, _ = self.model.lm_forward(input_ids, return_hidden=True)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    target_ids.reshape(-1)
                )

                preds = logits.argmax(dim=-1)
                correct = (preds == target_ids).sum().item()
                total_correct += correct
                total_tokens += target_ids.numel()

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        accuracy = total_correct / max(total_tokens, 1)

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "num_batches": num_batches,
        }

    def save_weights(self, storage_layer=None, name: str = "tiandao_main") -> bool:
        """保存权重到 StorageLayer"""
        try:
            if storage_layer is not None:
                weights_dict = {}
                seen_keys = set()
                for k, v in self.model.state_dict().items():
                    if k in seen_keys:
                        continue
                    weights_dict[k] = v.cpu().detach().clone()
                    seen_keys.add(k)
                result = storage_layer.save_model_weights(
                        name=name,
                        state_dict=weights_dict,
                        arch="SelfAssemblingModel",
                        step=self.global_step,
                        loss=self.best_loss,
                    )
                return bool(result)
            else:
                import safetensors.torch
                weights_dict = {}
                seen_keys = set()
                for k, v in self.model.state_dict().items():
                    if k in seen_keys:
                        continue
                    weights_dict[k] = v.clone()
                    seen_keys.add(k)
                out_path = Path(path_canon.canonicalize(f"data/weights/{name}.safetensors"))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                safetensors.torch.save_file(weights_dict, str(out_path))
                return True
        except Exception as e:
            _logger.error("保存权重失败: %s", e)
            return False

    def generate_sample(self, prompt: str, max_new_tokens: int = 20,
                        temperature: float = 0.8) -> str:
        """生成样本（用于训练过程中观察）"""
        self.model.eval()
        try:
            result = self.model.respond(
                prompt, max_new_tokens=max_new_tokens,
                temperature=temperature
            )
            return result
        except Exception as e:
            _logger.warning("生成样本失败: %s", e)
            return ""


# ═══════════════════════════════════════════════════
# 便捷函数
# ═══════════════════════════════════════════════════

def create_trainer_and_data(
    hardware: Optional[HardwareProfile] = None,
    num_samples: int = 200,
    seq_len: int = 32,
    batch_size: int = 8,
    learning_rate: float = 0.001,
    seed: int = 42,
) -> Tuple[MainLMTrainer, DataLoader, DataLoader]:
    """
    创建训练器和数据集

    Returns:
        (trainer, train_loader, val_loader)
    """
    if hardware is None:
        hardware = HardwareProfile(
            cpu_cores=4, ram_mb=8192,
            gpu_type='none', gpu_mem_mb=0,
        )

    model = SelfAssemblingModel(hardware=hardware, task='general', seed=seed)

    vocab_size = model.vocab_size

    train_dataset = SimpleTextDataset(
        num_samples=num_samples, seq_len=seq_len,
        vocab_size=vocab_size, seed=seed
    )
    val_dataset = SimpleTextDataset(
        num_samples=max(num_samples // 5, 20), seq_len=seq_len,
        vocab_size=vocab_size, seed=seed + 1000
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    trainer = MainLMTrainer(
        model=model,
        learning_rate=learning_rate,
    )

    return trainer, train_loader, val_loader

