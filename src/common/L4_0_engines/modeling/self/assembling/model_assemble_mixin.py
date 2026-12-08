# -*- coding: utf-8 -*-
"""
SelfAssemblingModel 架构装配 Mixin — P168 代码长度治理提取

从 model.py 提取：assemble_from_fingerprint / _rebuild_transformer_layers
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger("SelfAssemblingModel")


class SelfAssembleMixin:
    """自装配模型 Mixin：架构指纹装配 + transformer 层重建"""

    def assemble_from_fingerprint(self, fingerprint: dict) -> dict:
        """根据架构指纹重新配置模型超参，实现架构驱动装配。

        流程：
          1. 从 fingerprint 提取 hidden_dim/num_layers/num_heads/vocab_size
          2. 硬约束 L36: n_layers = max(1, min(num_layers, 6))
          3. 硬约束 L22: W_I 不注入外部权重（此方法只配置超参，不注入权重）
          4. 如果超参变化 → 重建 transformer 层
          5. 更新 architecture_spec

        Args:
            fingerprint: ArchitectureFingerprint.identify() 返回的指纹字典

        Returns:
            装配报告 dict
        """
        report = {
            "fingerprint_arch": fingerprint.get("arch_family", "unknown"),
            "fingerprint_confidence": fingerprint.get("confidence", 0.0),
            "reconfigured": False,
            "old_config": {
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "vocab_size": self.vocab_size,
            },
            "new_config": {},
            "layers_rebuilt": False,
        }

        # 从指纹提取目标配置
        fp_hidden = int(fingerprint.get("hidden_dim", 0))
        fp_layers = int(fingerprint.get("num_layers", 0))
        fp_heads = int(fingerprint.get("num_heads", 0))
        fp_vocab = int(fingerprint.get("vocab_size", 0))

        # [补丁12 P0-2] 架构上限配置驱动（与 __init__ 一致；L8 回退安全缺省）
        try:
            from common.L1_0_definitions.config.architecture_limits import get_limits
            _lim = get_limits()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("assemble_from_fingerprint 执行失败: %s", e)
            _lim = {"max_d_model": 1024, "max_vocab_cpu": 200000,
                    "max_vocab_gpu": 300000, "max_layers": 6}
        hw_max_d_model = int(_lim.get("max_d_model", 1024))
        hw_max_layers = max(1, min(int(_lim.get("max_layers", 24)), 24))  # [2026-08-31] 从6提升到24，对齐Qwen2.5完整层数
        _has_gpu = (
            self.hardware.gpu_type in ("nvidia", "intel_arc", "amd")
            and self.hardware.gpu_mem_mb > 1024
        )
        hw_max_vocab = int(_lim.get("max_vocab_gpu", 300000)) if _has_gpu \
            else int(_lim.get("max_vocab_cpu", 200000))

        # 硬约束 L36: n_layers ≤ hw_max_layers（配置驱动，默认 6）
        target_n_layers = max(1, min(fp_layers if fp_layers > 0 else self.n_layers, hw_max_layers))

        # d_model: 受硬件上限约束，超出时硬件自适降维（复用 __init__ 的降维+整除逻辑）
        if fp_hidden > 0:
            if fp_hidden <= hw_max_d_model:
                target_d_model = fp_hidden
            else:
                # 降维到硬件上限，并保持在硬件基线之上（避免过度裁剪）
                target = hw_max_d_model
                _base = getattr(self, "_hw_d_model", 0) or hw_max_d_model // 2
                while target > _base and fp_hidden % target != 0:
                    target -= 64
                target_d_model = max(target, _base)
                logger.info(
                    "[Phase3 assemble_from_fingerprint] d_model %d → %d (硬件上限 %d)",
                    fp_hidden, target_d_model, hw_max_d_model,
                )
            # 确保 d_model 能被 n_heads 整除
            if fp_heads > 0:
                candidate_heads = min(fp_heads, target_d_model // 16)
                while candidate_heads > 0 and target_d_model % candidate_heads != 0:
                    candidate_heads -= 1
                target_n_heads = max(candidate_heads, 1)
            else:
                target_n_heads = self.n_heads
        else:
            target_d_model = self.d_model
            target_n_heads = self.n_heads

        # vocab_size: 受硬件上限约束（[补丁12 P0-2] 配置驱动：CPU 200000 / GPU 300000）
        target_vocab = min(fp_vocab, hw_max_vocab) if fp_vocab > 0 else self.vocab_size

        report["new_config"] = {
            "d_model": target_d_model,
            "n_heads": target_n_heads,
            "n_layers": target_n_layers,
            "vocab_size": target_vocab,
        }

        # 判断是否需要重建
        config_changed = (
            target_d_model != self.d_model
            or target_n_heads != self.n_heads
            or target_n_layers != self.n_layers
            or target_vocab != self.vocab_size
        )

        if not config_changed:
            report["reconfigured"] = False
            logger.info(
                "[Phase3 assemble_from_fingerprint] arch=%s 配置未变化 "
                "(d_model=%d n_heads=%d n_layers=%d vocab=%d)",
                fingerprint.get("arch_family", "?"),
                self.d_model, self.n_heads, self.n_layers, self.vocab_size,
            )
            return report

        # 保存旧层引用（用于权重迁移）
        old_layers = self.layers

        # 更新超参
        self.d_model = target_d_model
        self.n_heads = target_n_heads
        self.n_layers = target_n_layers
        self.vocab_size = target_vocab
        # [P274 统一词表] fingerprint 重建同样恒用 char 2048（禁 BPE 泄漏）
        try:
            from common.L1_0_definitions.config.vocab_config import (
                get_vocab_capacity)
            _uv = get_vocab_capacity()
            if _uv > 0:
                self.vocab_size = int(_uv)
        except Exception as e:
            logger.warning("assemble_from_fingerprint 执行失败: %s", e)
        self.sensory_dim = self.d_model * 2
        self.d_k = max(16, self.d_model // self.n_heads)

        # 重建 transformer 层
        self._rebuild_transformer_layers(old_layers)
        report["reconfigured"] = True
        report["layers_rebuilt"] = True

        # 更新 architecture_spec
        self.architecture_spec.update({
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "vocab_size": self.vocab_size,
            "n_layers": self.n_layers,
            "sensory_dim": self.sensory_dim,
            "assembly_mode": "fingerprint_driven",
            "fingerprint": fingerprint,
            "total_params": sum(p.numel() for p in self.parameters()),
        })

        logger.info(
            "[Phase3 assemble_from_fingerprint] arch=%s 重新装配: "
            "d_model %s→%d n_heads %s→%d n_layers %s→%d vocab %s→%d",
            fingerprint.get("arch_family", "?"),
            report["old_config"]["d_model"], self.d_model,
            report["old_config"]["n_heads"], self.n_heads,
            report["old_config"]["n_layers"], self.n_layers,
            report["old_config"]["vocab_size"], self.vocab_size,
        )

        return report

    def _rebuild_transformer_layers(self, old_layers: nn.ModuleDict) -> None:
        """重建 transformer 层（embedding / core_encoder / lm_head / sensory 等）。

        保留不需要重建的模块（vision_encoder / audio_encoder / snn），
        只重建维度敏感的层。

        Args:
            old_layers: 旧的 layers ModuleDict（用于保留不重建的模块）
        """
        layers = nn.ModuleDict()

        # embedding（维度变化 → 重建）
        layers["embedding"] = nn.Embedding(self.vocab_size, self.d_model)

        # 保留 vision_encoder / audio_encoder（不依赖 d_model 重建）
        for preserve_key in ("vision_encoder", "audio_encoder"):
            if preserve_key in old_layers:
                layers[preserve_key] = old_layers[preserve_key]

        # core_encoder（维度变化 → 重建）
        try:
            from common.L4_1_models.transformer.four.head.compat import FourHeadAttention
            _has_four_head = True
        except Exception as e:
            logger.warning("_rebuild_transformer_layers 执行失败: %s", e)
            _has_four_head = False

        if self.hardware.gpu_type != "none" or self.hardware.ram_mb > 4000:
            # [P226] 重建层时也支持标准注意力模式 + GQA
            _rebuild_num_kv = getattr(self, '_spec_num_kv_heads', self.n_heads)
            _rebuild_rope_base = getattr(self, '_spec_rope_freq_base', 10000.0)
            _rebuild_ff_dim = getattr(self, '_spec_ff_dim', self.d_model * 4)
            _rebuild_attention_bias = getattr(self, '_spec_attention_bias', True)
            _rebuild_has_qk_norm = getattr(self, '_spec_has_qk_norm', False)
            _rebuild_num_cycles = getattr(self, '_spec_num_cycles', 1)
            _rebuild_q_dim = getattr(self, '_spec_q_dim', None)
            _use_std = getattr(self, '_use_standard_attention', False)
            # [P228-opt14] Qwen全系FFN无bias（SwiGLU）
            _rebuild_ffn_bias = getattr(self, '_spec_ffn_bias', False)
            try:
                from common.L4_1_models.transformer.components.components import RMSNorm as _RMSNorm2
            except Exception as e:
                logger.warning("_rebuild_transformer_layers 执行失败: %s", e)
                _RMSNorm2 = nn.LayerNorm
            def _make_encoder_layer():
                return nn.ModuleDict({
                    "fha": (
                        FourHeadAttentionStandard(
                            d_model=self.d_model, num_heads=self.n_heads,
                            num_kv_heads=_rebuild_num_kv, dropout=0.1,
                            bias=_rebuild_attention_bias,
                            rope_base=_rebuild_rope_base,
                            qk_norm=_rebuild_has_qk_norm,
                            num_cycles=_rebuild_num_cycles,
                            q_dim=_rebuild_q_dim,
                        )
                        if _use_std
                        else (
                            FourHeadAttention(
                                d_model=self.d_model, d_k=self.d_k,
                                num_heads=self.n_heads, dropout=0.1,
                                intent_observe_only=True,
                            )
                            if _has_four_head
                            else nn.MultiheadAttention(self.d_model, self.n_heads, batch_first=True)
                        )
                    ),
                    "norm1": (_RMSNorm2(self.d_model) if _use_std else nn.LayerNorm(self.d_model)),
                    "ff1": nn.Linear(self.d_model, _rebuild_ff_dim, bias=_rebuild_ffn_bias),
                    "gate_proj": nn.Linear(self.d_model, _rebuild_ff_dim, bias=_rebuild_ffn_bias),
                    "act": nn.SiLU(),  # [P228-opt9] Qwen全系列(SwiGLU)用SiLU
                    "ff2": nn.Linear(_rebuild_ff_dim, self.d_model, bias=_rebuild_ffn_bias),
                    "norm2": (_RMSNorm2(self.d_model) if _use_std else nn.LayerNorm(self.d_model)),
                    "dropout": nn.Dropout(0.1),
                })

            if self.n_layers > 1:
                layers["core_encoder"] = nn.ModuleList([
                    _make_encoder_layer() for _ in range(self.n_layers)
                ])
            else:
                layers["core_encoder"] = _make_encoder_layer()

            layers["core_stack_depth"] = nn.ModuleDict({
                "gate": nn.Linear(self.d_model, self.d_model),
                "act": nn.GELU(),
            })
        else:
            layers["lstm"] = nn.LSTM(self.d_model, self.d_model, batch_first=True)
            if self.n_heads > 1:
                layers["self_attn"] = nn.MultiheadAttention(
                    self.d_model, self.n_heads, batch_first=True
                )

        # lm_head（维度变化 → 重建）
        layers["lm_head"] = nn.Linear(self.d_model, self.vocab_size)
        # [P227] tie_embeddings: lm_head与embedding共享权重
        if getattr(self, '_spec_tie_embeddings', True):
            layers["lm_head"].weight = layers["embedding"].weight

        # cognitive_to_language / hidden_to_cognitive（维度可能变化 → 重建）
        layers["cognitive_to_language"] = nn.Linear(256, self.d_model)
        layers["hidden_to_cognitive"] = nn.Linear(256, 256)
        self._hidden_proj_in_dim = 256

        # sensory_encoder / sensory_decoder（维度变化 → 重建）
        layers["sensory_encoder"] = nn.Sequential(
            nn.Linear(self.sensory_dim, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        layers["sensory_decoder"] = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.sensory_dim),
        )

        # 保留 MoE（如果旧模型有且维度匹配）
        if "moe" in old_layers:
            old_moe = old_layers["moe"]
            old_moe_input_dim = getattr(old_moe, "input_dim", 0)
            if old_moe_input_dim == self.d_model:
                layers["moe"] = old_moe
            else:
                logger.info(
                    "[Phase3] MoE 维度不匹配 (%d→%d)，重建 MoE",
                    old_moe_input_dim, self.d_model,
                )
                try:
                    from common.L4_1_models.transformer.mix.of.experts import MixtureOfExperts
                    n_experts = min(4, max(2, self.hardware.ram_mb // 4000))
                    top_k = min(2, n_experts)
                    layers["moe"] = MixtureOfExperts(
                        input_dim=self.d_model,
                        hidden_dim=self.d_model * 4,
                        output_dim=self.d_model,
                        num_experts=n_experts,
                        top_k=top_k,
                        noise_std=0.1,
                        aux_loss_weight=0.01,
                    )
                except Exception as e:
                    logger.warning("_rebuild_transformer_layers 执行失败: %s", e)
                    logger.warning("[Phase3] MoE 重建失败，跳过 MoE")

        self.recon_criterion = nn.MSELoss()
        self.layers = layers

        # 属性代理
        self.sensory_encoder = layers["sensory_encoder"]
        self.sensory_decoder = layers["sensory_decoder"]

        logger.info(
            "[Phase3 _rebuild_transformer_layers] 重建完成: "
            "d_model=%d n_heads=%d n_layers=%d vocab=%d layers=%s",
            self.d_model, self.n_heads, self.n_layers, self.vocab_size,
            list(layers.keys()),

        )
