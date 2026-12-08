# -*- coding: utf-8 -*-
"""引擎层通用 KV 压缩收纳（[P559] 训练方向 KV 优化统一下沉）

现状：项目存在多条"可微 KV 潜空间压缩"实现，各写一套、部分未接线：
  1. MLALatentCompressor  (L4_0_engines/language/mla_attention.py, P332)
     —— KV→latent→K/V，但模型前向未接线（死代码，待标记）。
  2. KVRopeCompression    (L4_1_models/transformer/variants/rope.py)
     —— K/V 拼接→kv_down_proj 压缩，训练时 kv_up_proj 重建（训练/推理两用）。
  3. LearnableKVMergeComponent (L4_0_engines/inference/kv_merge_learn.py)
     —— 合并相邻高相似对→merge_proj_down/up 压缩重建（训练+推理门控）。

三者本质都是"可微 KV 潜空间压缩：encode(K,V)→latent / decode(latent)→(K,V)"。
本模块把该通用原语**统一收纳到引擎层**（规则 E：复用现有机制，不各写一套）：
  - KVLatentCompressor      ：抽象接口（encode / decode_k / decode_v）
  - LinearKVLatentCompressor：线性可微潜空间压缩的通用实现（覆盖 MLA / Rope 的压缩形式）
模型架构特有部分（RoPE 耦合、注意力前向、合并门控）保留在各自位置，但压缩原语统一下沉于此。
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class KVLatentCompressor(nn.Module):
    """统一 KV 潜空间压缩抽象（训练方向 KV 优化的通用收纳接口）。

    语义：把可微 KV 压缩表示 encode 成低维 latent，再 decode 回 K/V。
    推理可只存 latent（省内存），训练经重建损失学习压缩表示。
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = int(latent_dim)

    def encode(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """KV → latent（可微）。k/v 形状 [..., heads, head_dim] 或展平 [..., dim]。"""
        raise NotImplementedError

    def decode_k(self, latent: torch.Tensor) -> torch.Tensor:
        """latent → K。"""
        raise NotImplementedError

    def decode_v(self, latent: torch.Tensor) -> torch.Tensor:
        """latent → V。"""
        raise NotImplementedError

    def forward(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """压缩（=encode），供模型前向按需调用。"""
        return self.encode(k, v)


class LinearKVLatentCompressor(KVLatentCompressor):
    """线性可微 KV 潜空间压缩（通用实现）。

    覆盖 MLALatentCompressor 与 KVRopeCompression 的压缩形式：
      encode: cat(K,V) → Linear(2*d → latent)
      decode: latent → Linear(latent → d) 分别得 K、V
    支持 [..., heads, head_dim] 与 [..., heads*head_dim]（展平）两种输入。
    """

    def __init__(self, kv_dim: int, latent_dim: int):
        """Args:
            kv_dim: 单 token 的 KV 展平维（n_kv_heads * head_dim，或 d_model）
            latent_dim: 潜空间维（压缩后维）
        """
        super().__init__(latent_dim)
        self.kv_dim = int(kv_dim)
        self.kv_to_latent = nn.Linear(kv_dim * 2, latent_dim, bias=False)
        self.latent_to_k = nn.Linear(latent_dim, kv_dim, bias=False)
        self.latent_to_v = nn.Linear(latent_dim, kv_dim, bias=False)

    def encode(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        kf = k.reshape(*k.shape[:-2], -1) if k.dim() > 2 else k
        vf = v.reshape(*v.shape[:-2], -1) if v.dim() > 2 else v
        return self.kv_to_latent(torch.cat([kf, vf], dim=-1))

    def decode_k(self, latent: torch.Tensor) -> torch.Tensor:
        return self.latent_to_k(latent)

    def decode_v(self, latent: torch.Tensor) -> torch.Tensor:
        return self.latent_to_v(latent)

    def compress_kv(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """别名（兼容 MLA 命名）：KV → latent。"""
        return self.encode(k, v)

    def decompress_k(self, latent: torch.Tensor) -> torch.Tensor:
        """别名（兼容 MLA 命名）：latent → K。"""
        return self.decode_k(latent)

    def decompress_v(self, latent: torch.Tensor) -> torch.Tensor:
        """别名（兼容 MLA 命名）：latent → V。"""
        return self.decode_v(latent)
