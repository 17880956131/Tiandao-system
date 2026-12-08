# -*- coding: utf-8 -*-
"""
MOSS-TTS 统一训练组件适配器（P1038 §43 / P145 / P0-2 / P371）

【边界声明】本模块只把 :class:`MossTTSModel` 包装成
:class:`WholeBrainTrainingEngine` 可装配的标准 TrainableComponent（接口资格改造）：
补齐 ``get_component_name / train_step / get_trainable_params /
get_default_train_config / get_train_config / is_trainable`` 六方法。

本轮**不解决**发声链路：vocoder（RVQ 解码 → 波形合成）、文本前端（分词/音素对齐）、
已训练权重仍缺；本组件不产生波形。发声主链路仍走 Piper
（``common.L4_0_engines.cognitive.third_party_tts``）。

【装配资格 / 零回归】
- 适配器默认 ``enabled=False``；注册表分片 ``enabled: false`` 且不在训练白名单内，
  生产装配路径不实例化、不进训练循环。
- 内部模型懒构造（``self._model=None``）：未被启用时不占内存、不导入重模型权重。
- 不自带优化器 / 训练循环 / 独立 backward；只前向返回 ``TrainStepResult``。

【MRO 裁决】不做 ``MossTTSModel`` 与 ``BaseTrainableComponent`` 多继承：
``PreTrainedModel`` 自带 ``post_init`` / ``_init_weights`` / config / tie_weights
机制，与 ABC+nn.Module 谱系菱形交汇时 ``super().__init__`` 协作顺序脆弱；
按 P371 走适配器包装（仓内 ``AuditoryEncoder(nn.Module)`` 同范式），老模型类与
导入路径行为保持不变。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    TrainStepResult,
)

logger = logging.getLogger(__name__)

_COMPONENT_NAME = "moss_tts_voice"

# 微型缺省语言模型结构（仅用于 smoke / 资格验证，非生产结构）。
# 真实结构与词表须由配置注入；当前缺省值保证未启用时不构造、smoke 内存极小。
_DEFAULT_HIDDEN_SIZE = 64
_DEFAULT_INTERMEDIATE_SIZE = 128
_DEFAULT_NUM_HIDDEN_LAYERS = 1
_DEFAULT_NUM_ATTENTION_HEADS = 2
_DEFAULT_NUM_KEY_VALUE_HEADS = 2
_DEFAULT_MAX_POSITIONS = 64
_DEFAULT_VOCAB_SIZE = 1024


class MossTTSVoiceComponent(nn.Module):
    """MOSS-TTS 全脑训练组件适配器（包装内部 :class:`MossTTSModel`）。

    Args:
        config: 注册表 ``default_config`` / ``config`` 合并后的超参字典，键名与下方
            显式 kwargs 同名；显式 kwargs 优先于 ``config`` 字典。
        enabled: 是否启用训练（默认 False，零回归）。
        learning_rate / weight_decay / freeze: 训练配置项。
        hidden_size: 语言模型隐藏维（配置化，P363）。
        intermediate_size: 语言模型 FFN 维。
        num_hidden_layers: 语言模型层数。
        num_attention_heads: 注意力头数。
        num_key_value_heads: KV 头数。
        max_position_embeddings: 最大位置长度。
        vocab_size: 文本词表大小。
        audio_vocab_size: 音频词表大小。
        n_vq: 音频 RVQ 路数。
        sampling_rate: 采样率（记录用；本轮无 vocoder，不参与合成）。
        device: 模型设备（默认 CPU；笔记本内存硬约束，规则 W）。
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        enabled: bool = False,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        freeze: bool = False,
        hidden_size: int = _DEFAULT_HIDDEN_SIZE,
        intermediate_size: int = _DEFAULT_INTERMEDIATE_SIZE,
        num_hidden_layers: int = _DEFAULT_NUM_HIDDEN_LAYERS,
        num_attention_heads: int = _DEFAULT_NUM_ATTENTION_HEADS,
        num_key_value_heads: int = _DEFAULT_NUM_KEY_VALUE_HEADS,
        max_position_embeddings: int = _DEFAULT_MAX_POSITIONS,
        vocab_size: int = _DEFAULT_VOCAB_SIZE,
        audio_vocab_size: int = 1024,
        n_vq: int = 4,
        sampling_rate: int = 24000,
        device: str = "cpu",
        **kwargs: Any,
    ):
        super().__init__()
        # 配置字典合并（注册表注入）；显式 kwargs 优先于 config 字典。
        cfg = dict(config or {})
        explicit: Dict[str, Any] = {
            "enabled": enabled,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "freeze": freeze,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_key_value_heads,
            "max_position_embeddings": max_position_embeddings,
            "vocab_size": vocab_size,
            "audio_vocab_size": audio_vocab_size,
            "n_vq": n_vq,
            "sampling_rate": sampling_rate,
            "device": device,
        }
        cfg.update(explicit)
        cfg.update(kwargs)

        self._hidden_size = int(cfg.get("hidden_size", hidden_size))
        self._intermediate_size = int(cfg.get("intermediate_size", intermediate_size))
        self._num_hidden_layers = int(cfg.get("num_hidden_layers", num_hidden_layers))
        self._num_attention_heads = int(cfg.get("num_attention_heads", num_attention_heads))
        self._num_key_value_heads = int(cfg.get("num_key_value_heads", num_key_value_heads))
        self._max_positions = int(cfg.get("max_position_embeddings", max_position_embeddings))
        self._vocab_size = int(cfg.get("vocab_size", vocab_size))
        self._audio_vocab_size = int(cfg.get("audio_vocab_size", audio_vocab_size))
        self._n_vq = int(cfg.get("n_vq", n_vq))
        self._sampling_rate = int(cfg.get("sampling_rate", sampling_rate))
        self._device = str(cfg.get("device", device))

        self._train_config = ComponentTrainConfig(
            name=_COMPONENT_NAME,
            enabled=bool(cfg.get("enabled", enabled)),
            learning_rate=float(cfg.get("learning_rate", learning_rate)),
            weight_decay=float(cfg.get("weight_decay", weight_decay)),
            freeze=bool(cfg.get("freeze", freeze)),
            loss_weight=1.0,
            train_every_n_steps=1,
        )

        # 内部模型懒构造：未启用/未前向时保持 None，不占参数、不占内存。
        self._model: Optional[nn.Module] = None
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # TrainableComponent 协议（鸭子类型，不强制继承 ABC）
    # ------------------------------------------------------------------

    def get_component_name(self) -> str:
        """返回组件名（注册表 id / 引擎装配键）。"""
        return _COMPONENT_NAME

    def get_default_train_config(self) -> ComponentTrainConfig:
        """返回缺省训练配置（默认 disabled，零回归）。"""
        return ComponentTrainConfig(
            name=_COMPONENT_NAME,
            enabled=False,
            learning_rate=self._train_config.learning_rate,
            weight_decay=self._train_config.weight_decay,
            freeze=False,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        return self._train_config

    def set_train_config(self, config: ComponentTrainConfig) -> None:
        self._train_config = config

    def get_trainable_params(self) -> List[nn.Parameter]:
        """返回内部模型可训练参数；模型未构造时返回空列表。"""
        if self._model is None:
            return []
        return [p for p in self._model.parameters() if p.requires_grad]

    def is_trainable(self) -> bool:
        """enabled 且未冻结且存在可训练参数。"""
        if not self._train_config.enabled or self._train_config.freeze:
            return False
        return len(self.get_trainable_params()) > 0

    def freeze(self) -> None:
        self._train_config.freeze = True
        if self._model is not None:
            for p in self._model.parameters():
                p.requires_grad_(False)

    def unfreeze(self) -> None:
        self._train_config.freeze = False
        if self._model is not None:
            for p in self._model.parameters():
                p.requires_grad_(True)

    # ------------------------------------------------------------------
    # 内部模型懒构造
    # ------------------------------------------------------------------

    def _ensure_model(self) -> nn.Module:
        """懒构造内部 MossTTSModel（幂等）。局部导入避免顶层循环依赖。"""
        if self._model is not None:
            return self._model

        from transformers.models.qwen3 import Qwen3Config

        from common.L4_1_models.cognitive.moss_tts.architecture import MossTTSModel
        from common.L4_1_models.cognitive.moss_tts.config import MossTTSConfig

        language_config = Qwen3Config(
            vocab_size=self._vocab_size,
            hidden_size=self._hidden_size,
            intermediate_size=self._intermediate_size,
            num_hidden_layers=self._num_hidden_layers,
            num_attention_heads=self._num_attention_heads,
            num_key_value_heads=self._num_key_value_heads,
            max_position_embeddings=self._max_positions,
            torch_dtype="float32",
        )
        moss_config = MossTTSConfig(
            language_config=language_config,
            audio_vocab_size=self._audio_vocab_size,
            n_vq=self._n_vq,
            sampling_rate=self._sampling_rate,
            torch_dtype="float32",
        )
        self._model = MossTTSModel(moss_config)
        self._model.to(self._device)
        return self._model

    def _zero_loss(self) -> torch.Tensor:
        """带 grad_fn 的零损失载体（P0-2：禁止 leaf ``torch.tensor(0.0, requires_grad=True)``）。

        存在可训练参数时用 ``0.0 * params.pow(2).sum()`` 保持梯度连通；
        模型未构造时返回无梯度 leaf——此路径只会在引擎 P891 前置校验判定无可训练参数
        并跳过后出现，不会进入统一 backward。
        """
        params = [p for p in self.parameters() if p.requires_grad]
        if params:
            return 0.0 * sum(p.pow(2).sum() for p in params)
        return torch.zeros((), requires_grad=False)

    # ------------------------------------------------------------------
    # 训练步
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_inputs(batch: Dict[str, Any]) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """从标准 batch 键名取 ``input_ids`` / ``labels``，None 检查并降级。

        标准键：``brain_state / waveform / images / input_ids / labels /
        multi_source_inputs / latent_state``；文本-音频 token 序列走 ``input_ids``。
        """
        input_ids = batch.get("input_ids")
        labels = batch.get("labels")
        if (input_ids is None or labels is None):
            msi = batch.get("multi_source_inputs")
            if isinstance(msi, dict):
                if input_ids is None:
                    input_ids = msi.get("input_ids")
                if labels is None:
                    labels = msi.get("labels")
        return input_ids, labels

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """单步训练：前向计算 token 级交叉熵，返回 :class:`TrainStepResult`。

        本方法不执行 backward、不创建优化器、不持有训练循环（P145）。
        """
        self._step_count += 1
        input_ids, labels = self._extract_inputs(batch)

        if not isinstance(input_ids, torch.Tensor):
            return TrainStepResult(
                loss=self._zero_loss(),
                metrics={"status": "no_input", "component": _COMPONENT_NAME},
                auxiliary_losses={},
            )

        try:
            model = self._ensure_model()
            # 计算图安全：detach + clone，避免 in-place 修改共享批次张量。
            input_ids = input_ids.detach().clone().to(self._device)
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().clone().to(self._device)

            # 通道维对齐：最后一维须为 n_vq + 1（文本通道 + 各 RVQ 路）。
            expected = self._n_vq + 1
            if input_ids.dim() == 2:
                input_ids = input_ids.unsqueeze(0)
            if input_ids.size(-1) < expected:
                pad = expected - input_ids.size(-1)
                input_ids = nn.functional.pad(input_ids, (0, pad), value=0)
            elif input_ids.size(-1) > expected:
                input_ids = input_ids[..., :expected]
            if isinstance(labels, torch.Tensor):
                if labels.dim() == 2:
                    labels = labels.unsqueeze(0)
                if labels.size(-1) < expected:
                    labels = nn.functional.pad(labels, (0, expected - labels.size(-1)), value=0)
                elif labels.size(-1) > expected:
                    labels = labels[..., :expected]

            output = model(input_ids=input_ids, labels=labels)
            loss = getattr(output, "loss", None)

            if loss is None or not loss.requires_grad:
                loss = self._zero_loss()
                status = "degraded_no_grad"
            else:
                status = "trained"

            metrics: Dict[str, float] = {
                "loss": float(loss.item()) if loss.numel() == 1 else float(loss.mean().item()),
                "n_vq": float(self._n_vq),
                "seq_len": float(input_ids.size(1)),
                "status": status,
                "step": float(global_step),
            }
            return TrainStepResult(
                loss=loss,
                metrics=metrics,
                auxiliary_losses={},
                logits=getattr(output, "logits", None),
            )
        except Exception as exc:  # noqa: BLE001 — L8 降级：前向异常不炸穿统一训练循环
            logger.debug("[P1038] moss_tts_voice train_step 降级跳过: %s", exc)
            return TrainStepResult(
                loss=self._zero_loss(),
                metrics={"status": "degraded_error", "component": _COMPONENT_NAME},
                auxiliary_losses={},
            )

    # ------------------------------------------------------------------
    # 状态协议（P0-2：跨步状态全部 detach，不持有带计算图张量）
    # ------------------------------------------------------------------

    def get_state(self, batch_size: int = 1) -> torch.Tensor:
        """返回脑区状态嵌入占位（detach）；模型未构造时返回无梯度零张量。"""
        if self._model is None:
            return torch.zeros(batch_size, self._hidden_size, dtype=torch.float32)
        with torch.no_grad():
            state = torch.zeros(batch_size, self._hidden_size, dtype=torch.float32, device=self._device)
        return state.detach()

    def save_state(self) -> Dict[str, Any]:
        """导出可持久化状态（不含带图张量）。"""
        return {
            "component": _COMPONENT_NAME,
            "step_count": self._step_count,
            "model_built": self._model is not None,
            "train_config": {
                "enabled": self._train_config.enabled,
                "freeze": self._train_config.freeze,
                "learning_rate": self._train_config.learning_rate,
            },
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """从状态字典恢复元信息；权重加载不在本轮范围。"""
        if not isinstance(state, dict):
            return
        self._step_count = int(state.get("step_count", 0))
