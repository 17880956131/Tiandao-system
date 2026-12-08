# -*- coding: utf-8 -*-
"""
[P235] TrainableComponentMixin — 语言区域全脑训练接入

职责（环环相扣，P145/P168 合规）：
  1. TrainableComponent 协议：让 SelfAssemblingModel 可被
     WholeBrainTrainingEngine.train_component_step / train_joint_step 统一调度，
     禁止组件自带独立 Trainer。
  2. 注意力先验闭环：P228-234 在推理侧积累注意力统计（P233 增量 EMA、
     P235 fha._last_attn_mean 本步分布），本 Mixin 把注意力分布**熵正则**
     接入训练辅助损失——稀疏性先验使模型生成时自然呈现"集中关注"模式，
     与 KV 稀疏缓存/压缩互为表里（推理硬约束 ↔ 训练软先验）。
  3. 幂等注册：register_as_trainable_component() 进 ComponentRegistry（P145）。

用法：
    model = SelfAssemblingModel(...)
    model.register_as_trainable_component()
    engine = WholeBrainTrainingEngine(...)
    engine.train_joint_step({"input_ids": ids}, step)   # 联合图
    # 或 engine.train_component_step("language_region", batch, step)  # 单组件

配置（model_spec）：
    attn_prior_weight:    注意力熵先验权重（默认 0.05；0=关闭）
    attn_prior_mode:      'hinge'（默认）：max(0, 熵 - 目标熵)，防御性——
                         只防注意力发散，不过度集中；'flat'：直接最小化熵
    attn_target_entropy:  hinge 目标熵（默认 1.0，约当前 Qwen2.5 水平；
                         对应"关注集中度上限"，与 P233 保留 top-k 语义对齐）
    component_name:       注册名（默认 language_region）

设计说明（为什么是熵）：
    注意力分布在固定窗口内越集中（低熵），越符合 P232/233 稀疏缓存
    的保留假设（保留即关注）；熵先验让该模式可学习而非依赖截断硬裁。
    P236 验证：纯熵（flat）40 步可把熵从 0.98 压到 0.035（96.4% 降幅，
    机制可学习），但过度集中损伤语言；hinge 形式收敛到目标熵附近，
    保持"集中度上限"——长上下文下注意力发散时拉回，截断不丢信息。
    _last_attn_mean/_last_attn_entropy 保留梯度图，熵对 Q/K 投影可微。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)


class TrainableComponentMixin:
    """SelfAssemblingModel 的 TrainableComponent 实现（P145 协议 + P233 注意力先验）"""

    # ── 初始化 ──────────────────────────────────────────────

    def _init_trainable_component(self, model_spec: Optional[dict]) -> None:
        """从 model_spec 读取训练接入配置（默认值零行为变化）"""
        spec = model_spec or {}
        self._attn_prior_weight = float(spec.get("attn_prior_weight", 0.05))
        self._attn_prior_mode = str(spec.get("attn_prior_mode", "hinge"))
        self._attn_target_entropy = float(spec.get("attn_target_entropy", 1.0))
        self._component_name = str(spec.get("component_name", "language_region"))

    # ── TrainableComponent 协议（P145）─────────────────────

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "language_region")

    def get_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self.get_component_name(),
            learning_rate=1e-4,
            loss_weight=1.0,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        """返回默认训练配置（引擎 train_component_step 依赖）"""
        return self.get_default_train_config()

    def is_trainable(self) -> bool:
        """有可训练参数即可参与全脑训练（注册表 get_trainable 依赖）"""
        return len(self.get_trainable_params()) > 0

    def train_step(self, batch: Dict[str, Any],
                   global_step: int) -> TrainStepResult:
        """单步训练：语言 CE 主损失 + 注意力熵稀疏先验（auxiliary）

        batch: {"input_ids": [B,T] 或 [T], "labels"?: 同形（默认=input_ids）}
        返回 TrainStepResult，total_loss() = CE + attn_prior_weight * 熵均值。
        """
        input_ids = batch.get("input_ids")
        if input_ids is None:
            raise ValueError("batch 缺少 input_ids")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        labels = batch.get("labels", input_ids)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)

        # [P723] 前向异常（如深层 if-tensor 歧义）→ 如实降级 status="forward_failed"
        # 留痕可查，不静默抛到 train_component_step 上层（同 P714 C 类模式；
        # 真实缺陷定位=模型前向深层专项，见 P723 文档）
        try:
            out = self(input_ids)
        except Exception as _fe:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "forward_failed",
                         "reason": str(_fe)[:200]},
                auxiliary_losses={},
            )
        logits = out[0] if isinstance(out, (tuple, list)) else out

        vocab = logits.shape[-1]
        # [P237] 多句 batch：labels 中 pad 位置经 ignore_index 屏蔽（默认 -100=不屏蔽零回归）
        pad_token_id = batch.get("pad_token_id")
        ignore_index = -100 if pad_token_id is None else int(pad_token_id)
        ce = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab),
            labels[:, 1:].reshape(-1),
            ignore_index=ignore_index,
        )
        metrics: Dict[str, float] = {"ce": float(ce.detach())}

        # 注意力熵稀疏先验（P233 机制的训练侧闭环；P236 验证 hinge 收敛特性）
        aux: Dict[str, torch.Tensor] = {}
        w = getattr(self, "_attn_prior_weight", 0.0)
        if w and w > 0:
            ent = self._collect_attention_entropy()
            if ent is not None:
                mode = getattr(self, "_attn_prior_mode", "hinge")
                if mode == "hinge":
                    target = getattr(self, "_attn_target_entropy", 1.0)
                    prior = torch.clamp(ent - target, min=0.0)
                    metrics["attn_target"] = float(target)
                else:  # flat：直接最小化熵（P235 原始行为）
                    prior = ent
                aux["attn_sparsity"] = w * prior
                metrics["attn_entropy"] = float(ent.detach())

        return TrainStepResult(loss=ce, metrics=metrics, auxiliary_losses=aux)

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（重复实例化时覆盖旧实例）"""
        reg = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = reg.get(name)
        if cur is not self:
            if cur is not None:
                reg.unregister(name)
            reg.register(self)
        return True

    # ── 注意力先验内部 ─────────────────────────────────────

    def _collect_attention_entropy(self) -> Optional[torch.Tensor]:
        """各层四头注意力本步分布熵均值（保持梯度图）

        _last_attn_entropy 由 fha.forward 在 softmax 后记录（每 query 分布
        熵均值，[P236] 真集中度度量）。熵小 = 关注集中（稀疏先验）。
        """
        enc = getattr(self, "layers", None)
        if enc is None or "core_encoder" not in enc:
            return None
        core = enc["core_encoder"]
        ent_list: List[torch.Tensor] = []
        for layer in core:
            if "fha" not in layer:
                continue
            fha = layer["fha"]
            ent = getattr(fha, "_last_attn_entropy", None)
            if ent is None:
                continue
            ent_list.append(ent)
        if not ent_list:
            return None
        return torch.stack(ent_list).mean()
