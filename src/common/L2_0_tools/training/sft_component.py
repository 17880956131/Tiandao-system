# -*- coding: utf-8 -*-
"""
SFTDataset — 指令微调数据集加载器
===================================

[P356] #9 SFT/RLHF 管线 — SFT 阶段
主流大模型标准三阶段：预训练 → SFT → RLHF/DPO
本组件实现 SFT 阶段，接入 WholeBrainTrainingEngine（P145）。

数据格式（Alpaca 风格 JSONL，每行一条）：
  {"instruction": "用一句话解释什么是AI", "input": "", "output": "AI是让机器模拟人类智能的技术"}
  {"instruction": "翻译为英文", "input": "今天天气很好", "output": "The weather is nice today"}

配置（unified_training.yaml: sft）：
  enabled: true
  data_path: "data/sft/train.jsonl"
  max_seq_len: 256
  batch_size: 4
  learning_rate: 5.0e-5

创建时间：2026-09-20
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger("SFT")


class SFTDataset(Dataset):
    """Alpaca 风格指令微调数据集

    每条样本: instruction + input + output → tokenized → input_ids + labels
    只对 output 部分计算 loss（instruction/input 部分 label=-100 被忽略）。
    """

    def __init__(self, data_path: str, tokenizer=None, max_seq_len: int = 256):
        self.samples: List[Dict[str, str]] = []
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        if os.path.exists(data_path):
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            item = json.loads(line)
                            if "output" in item:
                                self.samples.append(item)
                        except json.JSONDecodeError:
                            continue
            logger.info("[SFT] 加载 %d 条指令样本 from %s", len(self.samples), data_path)
        else:
            logger.warning("[SFT] 数据集不存在: %s（空数据集，训练将跳过）", data_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        instruction = item.get("instruction", "")
        inp = item.get("input", "")
        output = item.get("output", "")

        # 构造 prompt + response
        if inp:
            prompt = f"### Instruction:\n{instruction}\n### Input:\n{inp}\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n### Response:\n"
        full_text = prompt + output

        # 如果有 tokenizer 就用真实 tokenizer，否则用字符级 fallback
        if self.tokenizer is not None:
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            full_ids = self.tokenizer.encode(full_text, add_special_tokens=True)
        else:
            # Fallback: 简单 hash 到 vocab 空间（测试用）
            prompt_ids = [hash(c) % 32000 for c in prompt]
            full_ids = [hash(c) % 32000 for c in full_text]

        # 截断
        if len(full_ids) > self.max_seq_len:
            full_ids = full_ids[:self.max_seq_len]

        # labels: prompt 部分 = -100（不计算 loss），output 部分 = token id
        labels = list(full_ids)
        prompt_len = min(len(prompt_ids), len(full_ids))
        for i in range(prompt_len):
            labels[i] = -100

        # padding
        pad_len = self.max_seq_len - len(full_ids)
        input_ids = full_ids + [0] * pad_len
        labels = labels + [-100] * pad_len
        attention_mask = [1] * len(full_ids) + [0] * pad_len

        return {
            "input_ids": torch.tensor(input_ids[:self.max_seq_len], dtype=torch.long),
            "labels": torch.tensor(labels[:self.max_seq_len], dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask[:self.max_seq_len], dtype=torch.long),
        }


class SFTTrainableComponent:
    """SFT 训练组件（P145 接口实现）

    不继承 nn.Module — 它包装现有的语言模型，提供 train_step。
    语言模型本身的参数通过 get_trainable_params() 返回给全脑优化器。

    用法：
        sft = SFTTrainableComponent(language_model, dataset)
        engine.register_component(sft, "sft")
    """

    def __init__(self, language_model: nn.Module, dataset: SFTDataset,
                 loss_weight: float = 1.0):
        self.language_model = language_model
        self.dataset = dataset
        self.loss_weight = loss_weight
        self._train_config = None
        # [P505 修复] 空参数模型安全兜底：next(iter, default) 的 default 若是
        # torch.device 对象再取 .device 会 AttributeError → SFT 钩子静默跳过（间歇）。
        _first_param = next(language_model.parameters(), None)
        self._device = (_first_param.device if _first_param is not None
                        else torch.device("cpu"))

        # DataLoader
        self._dataloader = DataLoader(
            dataset, batch_size=4, shuffle=True,
            collate_fn=self._collate,
        )
        self._iter = iter(self._dataloader)

    @staticmethod
    def _collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """将多个样本合并为 batch"""
        return {
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch]),
            "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        }

    # ── P145 接口 ──────────────────────────────────

    def get_component_name(self) -> str:
        return "sft"

    def is_trainable(self) -> bool:
        return len(self.dataset) > 0 and self.language_model is not None

    def get_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.language_model.parameters() if p.requires_grad]

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if self._train_config is None:
            self._train_config = ComponentTrainConfig(
                name="sft", learning_rate=5e-5, loss_weight=self.loss_weight,
            )
        return self._train_config

    def set_train_config(self, config):
        self._train_config = config

    def train_step(self, batch: Dict[str, Any], global_step: int):
        """SFT 训练步：计算因果语言模型 loss（只对 output token）"""
        from common.L1_0_definitions.trainer_types import TrainStepResult

        # 从 dataloader 取一批 SFT 数据
        try:
            sft_batch = next(self._iter)
        except StopIteration:
            self._iter = iter(self._dataloader)
            sft_batch = next(self._iter)

        sft_batch = {k: v.to(self._device) for k, v in sft_batch.items()}

        # 前向：language_model 前向计算
        try:
            outputs = self.language_model(
                input_ids=sft_batch["input_ids"],
                attention_mask=sft_batch["attention_mask"],
            )
            # 兼容不同输出格式
            if hasattr(outputs, "logits"):
                logits = outputs.logits
            elif isinstance(outputs, torch.Tensor):
                logits = outputs
            else:
                logits = outputs.get("logits", outputs.get("last_hidden_state"))

            # Shift: 预测下一个 token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = sft_batch["labels"][..., 1:].contiguous()

            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

            return TrainStepResult(
                loss=loss * self.loss_weight,
                metrics={"sft_loss": loss.item(), "sft_samples": len(self.dataset)},
            )
        except Exception as e:
            logger.debug("[SFT] 前向计算失败: %s", e)
            # 返回零 loss（不阻断训练循环）
            zero_loss = torch.tensor(0.0, device=self._device, requires_grad=True)
            return TrainStepResult(loss=zero_loss, metrics={"sft_error": 1})
