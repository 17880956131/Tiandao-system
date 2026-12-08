# -*- coding: utf-8 -*-
"""LiquidOovGenerator — 推理期 OOV/生僻词词向量生成器

[P439 O1 / P435 §4.2 方向③] 音意双通输入法"双库并行"映射：
- 热词直查：高频词走静态词表（已落地，P423 活跃子词表）
- OOV 兜底：生僻词/新词用液态突触按"邻域语义种子 + 语境脉冲"现场生成

接入定位（P435 收敛结论）：
- 纯推理期辅助，不参与训练期 CE 打分（回路拟合弱，不能替代静态表）
- 静态表告诉"这个词通常是什么"；回路告诉"这个词在这个语境里是什么"
- 非训练组件（不注册 unified_training），P145/P363 合规；配置驱动（规则 E）

配置：configs/model/liquid_oov.yaml（config_router 自动注册为 model_liquid_oov）
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_DEFAULT_EMBED_DIM = 128
_DEFAULT_CONTEXT_AMP = 0.01


class LiquidOovGenerator:
    """推理期 OOV 词向量生成器（热词直查 + 液态生成双路的"生成兜底"侧）

    用法：
        gen = LiquidOovGenerator(embed_dim=128)   # 加载 model_liquid_oov 配置
        vec = gen.generate(seed_vector, context_vector)   # (embed_dim,) 或 None
    """

    def __init__(self, embed_dim: int = _DEFAULT_EMBED_DIM,
                 config_name: str = "model_liquid_oov"):
        self.embed_dim = max(1, int(embed_dim))
        self.enabled = False
        self.context_amp = _DEFAULT_CONTEXT_AMP
        self.liquid: Optional[nn.Module] = None
        self._load_config(config_name)

    def _load_config(self, config_name: str) -> None:
        """配置驱动：从 model_liquid_oov 读取开关与参数（缺配置/关闭时降级禁用）"""
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            cfg = load_yaml_config(config_name, required=False) or {}
        except Exception as e:  # noqa: BLE001
            logger.warning("_load_config 执行失败: %s", e)
            logger.warning("LiquidOovGenerator 配置加载失败，已禁用")
            return
        section = cfg.get("liquid_oov") or {}
        if not section.get("enabled", False):
            logger.info("LiquidOovGenerator 配置关闭（enabled=false），禁用")
            return
        from common.L4_1_models.snn.liquid_synapse import LiquidSynapse
        self.context_amp = float(section.get("context_amp", _DEFAULT_CONTEXT_AMP))
        delta_beta = float(section.get("delta_beta", 0.1))
        delta_decay = float(section.get("delta_decay", 0.99))
        amplitude = float(section.get("amplitude", 0.5))
        amp_init = float(section.get("amp_init", 0.3))
        self.liquid = LiquidSynapse(
            in_f=self.embed_dim, out_f=self.embed_dim,
            delta_enabled=True, delta_beta=delta_beta, delta_decay=delta_decay,
            amplitude=amplitude, amp_init=amp_init,
        )
        self.liquid.eval()
        self.enabled = True
        logger.info("LiquidOovGenerator 就绪（dim=%d, amp=%.3f）",
                    self.embed_dim, self.context_amp)

    def generate(self, seed_vector: torch.Tensor,
                 context_vector: Optional[torch.Tensor] = None
                 ) -> Optional[torch.Tensor]:
        """OOV 词向量生成：种子 + 语境脉冲 → 调制后向量

        Args:
            seed_vector: (embed_dim,) 邻域语义种子（如相近词均值 / UNK 向量）
            context_vector: (embed_dim,) 语境脉冲（当前上下文向量；None=仅种子）

        Returns:
            (embed_dim,) 生成向量；未启用或输入异常返回 None（调用方回退 UNK）
        """
        if not self.enabled or self.liquid is None:
            return None
        if seed_vector is None:
            return None
        try:
            seed = seed_vector.detach().float().reshape(-1)
            if seed.shape[0] != self.embed_dim:
                logger.warning("OOV 种子维度 %d != embed_dim %d，回退 None",
                               seed.shape[0], self.embed_dim)
                return None
            with torch.no_grad():
                if context_vector is None:
                    return seed.clone()
                ctx = context_vector.detach().float().reshape(-1)
                if ctx.shape[0] != self.embed_dim:
                    ctx = torch.zeros(self.embed_dim)
                # 每次生成前重置 STP 状态：保证同输入同输出（OOV 向量需稳定可复现；
                # delta 记忆 S_mem 未启用，重置无副作用）
                self.liquid.reset()
                mod_out, _ = self.liquid(ctx, seed)  # (embed_dim,) 语境调制输出
                out = seed + self.context_amp * mod_out
                return out.clone()
        except Exception as e:  # noqa: BLE001
            logger.warning("OOV 向量生成失败: %s，回退 None", e)
            return None

    def forward(self, seed_vector: torch.Tensor,
                context_vector: Optional[torch.Tensor] = None
                ) -> Optional[torch.Tensor]:
        """矩阵编码器兼容入口（register_encoder 要求 forward/encode 方法）

        CognitiveMatrixCore.encode('oov_liquid', seed) 直接消费；
        等价于 generate(seed, context)。
        """
        return self.generate(seed_vector, context_vector)

    def encode(self, data: torch.Tensor,
               context: Optional[torch.Tensor] = None
               ) -> Optional[torch.Tensor]:
        """矩阵 encode(data) 调用入口（对齐 PinyinSceneEncoder 的 encode 约定）"""
        return self.generate(data, context)

    def resolve(self, token: str,
                lookup=None,
                context: Optional[torch.Tensor] = None,
                seed: Optional[torch.Tensor] = None
                ) -> Optional[torch.Tensor]:
        """[P439 O1 双路] 热词直查 → OOV 生成 分流判定（推理期词向量解析）

        Args:
            token: 待解析词（生僻词/OOV 走生成兜底）
            lookup: 词表查询函数 lookup(token) -> np.ndarray|None（热词直查；
                    None 时退化为纯生成，零回归）
            context: (embed_dim,) 语境脉冲（可选，OOV 生成的语义调制）
            seed: (embed_dim,) 语义种子（邻域相似词加权均值）；
                  为 None 时依次回退 lookup('<UNK>') → token 确定性哈希

        Returns:
            (embed_dim,) 向量；lookup 命中返回直查结果；OOV 返回液态生成；
            生成器未启用/失败返回 None（调用方回退 UNK）
        """
        if lookup is not None:
            try:
                emb = lookup(token)
                if emb is not None:
                    return torch.as_tensor(emb, dtype=torch.float32).reshape(-1)
            except Exception as e:  # noqa: BLE001
                logger.warning("热词直查失败 %s: %s", token, e)
        if not self.enabled or self.liquid is None:
            return None
        if seed is None:
            # 邻域种子优先（调用方传入相似词加权均值）；否则 UNK → 确定性哈希
            if lookup is not None:
                try:
                    unk = lookup("<UNK>")
                    if unk is not None:
                        seed = torch.as_tensor(unk, dtype=torch.float32)
                except Exception as e:  # noqa: BLE001
                    logger.warning("resolve 执行失败: %s", e)
        if seed is None:
            # 确定性哈希种子（无邻域/UNK 可用时非零可复现，避免全零向量）
            seed = self._hash_vector(token)
        if context is None:
            # 无真实语境时：用 token 确定性哈希作伪语境调制，
            # 避免 OOV 向量退化为 seed（==UNK/邻域原样）失去调制
            context = self._hash_vector(token)
        return self.generate(seed, context)

    def _hash_vector(self, text: str) -> torch.Tensor:
        """token 确定性哈希向量（[-0.5, 0.5]，repeat 至 embed_dim，非零可复现）"""
        import hashlib
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vec = torch.as_tensor(list(digest), dtype=torch.float32) / 255.0 - 0.5
        return vec.repeat(4)[: self.embed_dim]

    def reset(self) -> None:
        """重置液态记忆（新会话/新语境起点）"""
        if self.liquid is not None:
            self.liquid.reset()
