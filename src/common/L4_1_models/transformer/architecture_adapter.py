# -*- coding: utf-8 -*-
"""
ArchitectureAdapter — 语言区域架构自适应核心（[P191]）

解决"架构更新→旧权重断裂"的根本问题：
- 第三方异构架构（Qwen2.5/3/3.5）→ 标准语言层
- 自身架构演化（扩层/扩维/扩词表/head_dim变化）→ 旧权重无缝迁移

迁移策略（逐键）：
  copy        — 形状完全匹配，直接复制
  crop        — 目标小于源，截断（取前N维，假设高频维在前）
  extend      — 目标大于源，旧权重放左上角+新增部分小噪声（保留已有信息）
  layer_copy  — 层数扩展：新层复制最近旧层（warm-start，保留能力）
  layer_init  — 层数扩展：新层随机初始化（小噪声）
  vocab_ext   — 词表扩展：旧行保留+新token随机初始化
  block_map   — head_dim等按块映射（Q/K/V投影按head维对齐）
  skip        — 结构不兼容（SSM等），跳过（新初始化）

设计原则：
1. 权重继承：任何架构变化都最大化保留旧信息（不破坏已学能力）
2. 新增部分小噪声初始化（std=0.02，GPT标准），可继续训练
3. 每键迁移方式可审计（migration_report）
4. 自组装标准层：兼容任意架构描述，未来架构更新不产生参数断裂

依赖：torch
创建：2026-09-06 [P191]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# 新增部分初始化标准差（GPT标准）
_INIT_STD = 0.02


@dataclass
class ArchitectureDescriptor:
    """架构描述符：语言区域架构的完整参数描述"""
    d_model: int
    n_layers: int
    n_heads: int
    num_kv_heads: int
    d_ff: int
    vocab_size: int
    head_dim: Optional[int] = None  # None=d_model//n_heads推导

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.d_model // self.n_heads

    @classmethod
    def from_model(cls, model: Any) -> "ArchitectureDescriptor":
        """从模型实例提取架构描述"""
        return cls(
            d_model=model.d_model,
            n_layers=model.n_layers,
            n_heads=model.n_heads,
            num_kv_heads=model.num_kv_heads,
            d_ff=getattr(model, 'd_ff', model.d_model * 4),
            vocab_size=model.vocab_size,
            head_dim=getattr(model, 'head_dim', None),
        )

    @classmethod
    def from_gguf(cls, gguf_path: str) -> "ArchitectureDescriptor":
        """从GGUF元数据提取架构描述"""
        from common.L4_1_models.transformer.gguf_weight_loader import (
            GGUFWeightLoader,
        )
        meta = GGUFWeightLoader(gguf_path).get_metadata()
        return cls(
            d_model=meta['hidden_size'],
            n_layers=meta['num_layers'],
            n_heads=meta['num_attention_heads'],
            num_kv_heads=meta['num_kv_heads'],
            d_ff=meta['intermediate_size'],
            vocab_size=meta['vocab_size'],
            head_dim=meta.get('head_dim'),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "num_kv_heads": self.num_kv_heads,
            "d_ff": self.d_ff,
            "vocab_size": self.vocab_size,
            "head_dim": self.head_dim,
        }

    def diff(self, other: "ArchitectureDescriptor") -> Dict[str, Any]:
        """与目标架构的差异报告"""
        return {
            "d_model": (self.d_model, other.d_model),
            "n_layers": (self.n_layers, other.n_layers),
            "n_heads": (self.n_heads, other.n_heads),
            "num_kv_heads": (self.num_kv_heads, other.num_kv_heads),
            "d_ff": (self.d_ff, other.d_ff),
            "vocab_size": (self.vocab_size, other.vocab_size),
            "head_dim": (self.head_dim, other.head_dim),
        }


class ArchitectureAdapter:
    """跨架构权重迁移引擎（[P191] 语言区域架构自适应核心）"""

    # 层权重键模式（含层索引）
    LAYER_KEYS = ("layers.", "blk.")

    # 词表相关键（embedding / lm_head）
    VOCAB_KEYS = ("embedding.weight", "lm_head.weight")

    # 输出投影键（Q/K/V/O，head_dim相关）
    HEAD_PROJ_KEYS = ("W_Q", "W_K", "W_V", "out_proj")

    def __init__(self, src_desc: ArchitectureDescriptor,
                 dst_desc: ArchitectureDescriptor):
        self.src = src_desc
        self.dst = dst_desc
        self.report: Dict[str, Any] = {
            "src": self.src.to_dict(),
            "dst": self.dst.to_dict(),
            "diff": self.src.diff(self.dst),
            "migrations": [],
            "stats": {"copy": 0, "crop": 0, "extend": 0,
                      "layer_copy": 0, "layer_init": 0,
                      "vocab_ext": 0, "skip": 0},
        }

    # ── 层索引映射：源层 → 目标层 ──────────────────────────

    def _layer_map(self, dst_layer: int) -> str:
        """判断目标层的迁移方式（[P191] 以目标架构为基准）：
        - dst_layer < 源层数：直接copy源对应层
        - dst_layer >= 源层数：新层→layer_copy(复制最近旧层warm-start)
          或layer_init(随机初始化，远离旧层时用)
        """
        if dst_layer < self.src.n_layers:
            return "copy"
        # 新层：前半段复制最近旧层（warm-start保留能力），
        # 后半段随机初始化（提供多样性的新容量）
        half = (self.dst.n_layers - self.src.n_layers) // 2
        if dst_layer < self.src.n_layers + max(half, 1):
            return "layer_copy"
        return "layer_init"

    # ── 权重适配核心 ──────────────────────────────────────

    def _adapt_2d(self, w: torch.Tensor, src_d: int, dst_d: int,
                  src_v: int, dst_v: int, key: str) -> Tuple[torch.Tensor, str]:
        """2D权重适配：[out, in] 维度迁移
        同时处理 d_model / d_ff / vocab 三个维度
        （gate_proj/up_proj: [d_ff, d_model]；down_proj: [d_model, d_ff]）
        """
        out_d, in_d = w.shape
        method = "copy"
        src_ff, dst_ff = self.src.d_ff, self.dst.d_ff
        # 判断各维语义：输出维可能是 vocab / d_model / d_ff
        # vocab维（第0维=词表或输出维）
        if out_d == src_v and dst_v != src_v:
            if dst_v < src_v:
                w = w[:dst_v]
                method = "crop"
            else:
                pad = torch.randn(dst_v - src_v, in_d) * _INIT_STD
                w = torch.cat([w, pad])
                method = "vocab_ext"
            out_d = w.shape[0]
        # d_ff输出维（gate/up：out=d_ff）
        elif out_d == src_ff and dst_ff != src_ff:
            if dst_ff < src_ff:
                w = w[:dst_ff]
                method = "crop"
            else:
                pad = torch.randn(dst_ff - src_ff, in_d) * _INIT_STD
                w = torch.cat([w, pad])
                method = "extend"
            out_d = w.shape[0]
        # d_model输出维
        elif out_d == src_d and dst_d != src_d:
            if dst_d < src_d:
                w = w[:dst_d]
                method = "crop"
            else:
                pad = torch.randn(dst_d - src_d, in_d) * _INIT_STD
                w = torch.cat([w, pad])
                method = "extend"
            out_d = w.shape[0]
        # d_model输入维
        if in_d == src_d and dst_d != src_d:
            if dst_d < src_d:
                w = w[:, :dst_d]
                method = "crop"
            else:
                pad = torch.randn(out_d, dst_d - src_d) * _INIT_STD
                w = torch.cat([w, pad], dim=1)
                method = "extend" if method == "copy" else method
        # d_ff输入维（down：in=d_ff）
        elif in_d == src_ff and dst_ff != src_ff:
            if dst_ff < src_ff:
                w = w[:, :dst_ff]
                method = "crop"
            else:
                pad = torch.randn(out_d, dst_ff - src_ff) * _INIT_STD
                w = torch.cat([w, pad], dim=1)
                method = "extend" if method == "copy" else method
        return w, method

    def _adapt_1d(self, w: torch.Tensor, src_d: int, dst_d: int,
                  is_norm: bool) -> Tuple[torch.Tensor, str]:
        """1D权重适配（norm/bias）：
        norm扩展→填充1.0（保持归一化语义），bias扩展→填充0.0
        """
        if dst_d == src_d:
            return w, "copy"
        if dst_d < src_d:
            return w[:dst_d], "crop"
        fill = 1.0 if is_norm else 0.0
        pad = torch.full((dst_d - src_d,), fill) * _INIT_STD
        return torch.cat([w, pad]), "extend"

    def _adapt_head_proj(self, w: torch.Tensor, key: str) -> Tuple[torch.Tensor, str]:
        """head_dim相关投影适配（W_Q/W_K/W_V/out_proj）
        按head块映射：head_dim变化时，把旧权重按head维重排
        """
        # [P191] out_proj方向相反：out维=d_model，in维=heads*head_dim
        # 需转置→按head块处理→转置回，或直接按in维做块映射
        if "out_proj" in key and w.dim() == 2:
            return self._adapt_out_proj(w, key)
        src_hd, dst_hd = self.src.head_dim, self.dst.head_dim
        if src_hd == dst_hd:
            # head_dim相同但n_heads变化 → 按head块截断/扩展
            src_heads = self.src.n_heads if "W_Q" in key or "out_proj" in key \
                else self.src.num_kv_heads
            dst_heads = self.dst.n_heads if "W_Q" in key or "out_proj" in key \
                else self.dst.num_kv_heads
            if src_heads == dst_heads:
                return w, "copy"
            if w.dim() == 2:
                out_d, in_d = w.shape
                src_total = src_heads * src_hd
                dst_total = dst_heads * dst_hd
                if out_d == src_total:
                    if dst_total < src_total:
                        return w[:dst_total], "crop"
                    pad = torch.randn(dst_total - src_total, in_d) * _INIT_STD
                    return torch.cat([w, pad]), "extend"
            return w, "copy"
        # head_dim不同 → 按head块映射（块内复制/截断）
        if w.dim() != 2:
            return w, "copy"
        out_d, in_d = w.shape
        src_heads = self.src.n_heads if "W_Q" in key or "out_proj" in key \
            else self.src.num_kv_heads
        dst_heads = self.dst.n_heads if "W_Q" in key or "out_proj" in key \
            else self.dst.num_kv_heads
        src_total = src_heads * src_hd
        dst_total = dst_heads * dst_hd
        if out_d != src_total:
            return w, "copy"
        # 按head块迁移：每个head的块可独立复制/截断/扩展
        blocks = []
        for h in range(min(src_heads, dst_heads)):
            src_block = w[h * src_hd:(h + 1) * src_hd]
            if dst_hd < src_hd:
                blocks.append(src_block[:dst_hd])
            elif dst_hd > src_hd:
                pad = torch.randn(dst_hd - src_hd, in_d) * _INIT_STD
                blocks.append(torch.cat([src_block, pad]))
            else:
                blocks.append(src_block)
        # 目标head多于源head → 新head块小噪声
        for h in range(src_heads, dst_heads):
            blocks.append(torch.randn(dst_hd, in_d) * _INIT_STD)
        w = torch.cat(blocks)
        # [P191] 输入维适配：
        # out_proj 的 in维 = 目标head_total（n_heads*head_dim）
        # W_Q/W_K/W_V 的 in维 = d_model
        if w.dim() == 2:
            if "out_proj" in key:
                dst_in = dst_heads * dst_hd
            else:
                dst_in = self.dst.d_model
            if w.shape[1] != dst_in:
                if dst_in < w.shape[1]:
                    w = w[:, :dst_in]
                else:
                    pad = torch.randn(w.shape[0],
                                      dst_in - w.shape[1]) * _INIT_STD
                    w = torch.cat([w, pad], dim=1)
        return w, "block_map"

    def _adapt_out_proj(self, w: torch.Tensor,
                        key: str) -> Tuple[torch.Tensor, str]:
        """out_proj适配：out维=d_model，in维=n_heads*head_dim

        转置→按head块映射（in维的head块）→转置回
        """
        # w: [d_model, heads*hd]（源）
        src_heads = self.src.n_heads
        dst_heads = self.dst.n_heads
        src_hd, dst_hd = self.src.head_dim, self.dst.head_dim
        out_d, in_d = w.shape
        src_total = src_heads * src_hd
        dst_total = dst_heads * dst_hd

        # 转置为 [heads*hd, d_model]，按head块处理（与W_Q同方向）
        wt = w.T  # [src_total, src_d]
        # 复用head块逻辑：按源head数取块，扩展到目标
        blocks = []
        for h in range(min(src_heads, dst_heads)):
            src_block = wt[h * src_hd:(h + 1) * src_hd]
            if dst_hd < src_hd:
                blocks.append(src_block[:dst_hd])
            elif dst_hd > src_hd:
                pad = torch.randn(dst_hd - src_hd,
                                  src_d := self.src.d_model) * _INIT_STD
                blocks.append(torch.cat([src_block, pad]))
            else:
                blocks.append(src_block)
        for h in range(src_heads, dst_heads):
            blocks.append(torch.randn(dst_hd, self.src.d_model) * _INIT_STD)
        wt = torch.cat(blocks)  # [dst_total, src_d]

        # out维（原in维已处理）：d_model 896→1024
        if wt.shape[1] != self.dst.d_model:
            if self.dst.d_model < wt.shape[1]:
                wt = wt[:, :self.dst.d_model]
            else:
                pad = torch.randn(wt.shape[0],
                                  self.dst.d_model - wt.shape[1]) * _INIT_STD
                wt = torch.cat([wt, pad], dim=1)
        # 转置回 [d_model, dst_total]
        return wt.T, "block_map"

    # ── 主入口 ───────────────────────────────────────────

    def _parse_layer_idx(self, key: str) -> Optional[int]:
        """从键名解析层索引（layers.N.xxx → N）"""
        parts = key.split('.')
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
        return None

    def _adapt_by_shape(self, w: torch.Tensor, key: str) -> Tuple[torch.Tensor, str]:
        """按形状适配（非head投影的2D/1D权重）"""
        if w.dim() == 2:
            return self._adapt_2d(
                w, self.src.d_model, self.dst.d_model,
                self.src.vocab_size, self.dst.vocab_size, key)
        if w.dim() == 1:
            is_norm = "norm" in key
            return self._adapt_1d(
                w, self.src.d_model, self.dst.d_model, is_norm)
        return w, "copy"

    def migrate_state_dict(
        self,
        target_model_sd: Dict[str, torch.Tensor],
        source_sd: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """迁移源权重到目标架构（[P191] 以目标模型为遍历基准）

        对目标模型的每个键：
        - 目标层 < 源层数：从源同层取权重，按形状适配
        - 目标层 >= 源层数（新层）：layer_copy(复制最近旧层warm-start)
          或layer_init(随机初始化)
        - 非层键：直接按形状适配
        - 源中无对应键：跳过（保持目标模型默认初始化）
        """
        result: Dict[str, torch.Tensor] = {}
        migrations: List[Dict[str, str]] = []
        stats = self.report["stats"]

        for key, dst_w in target_model_sd.items():
            method = "copy"
            src_layer = self._parse_layer_idx(key)

            if src_layer is not None:
                # ── 层权重 ──
                layer_map = self._layer_map(src_layer)
                if layer_map == "layer_init":
                    # 新层后半段：随机初始化（保留目标模型默认值）
                    method = "layer_init"
                    stats[method] = stats.get(method, 0) + 1
                    migrations.append({"key": key, "method": method})
                    continue
                if layer_map == "layer_copy":
                    # 新层前半段：复制最近旧层（warm-start）
                    src_layer_s = min(src_layer, self.src.n_layers - 1)
                    src_key = key.replace(
                        f".{src_layer}.", f".{src_layer_s}.")
                    if src_key not in source_sd:
                        continue
                    w = source_sd[src_key].clone()
                    method = "layer_copy"
                else:
                    # copy：从源同层取
                    if key not in source_sd:
                        # 源层存在但键名不同（如源无out_proj.bias）→ 跳过
                        continue
                    w = source_sd[key].clone()

                # head投影（W_Q/W_K/W_V/out_proj）按head块适配
                # [P191] 语义优先级：layer_copy/layer_init > 形状适配方式
                if any(pk in key for pk in self.HEAD_PROJ_KEYS):
                    w, adapt_m = self._adapt_head_proj(w, key)
                else:
                    w, adapt_m = self._adapt_by_shape(w, key)
                if method not in ("layer_copy", "layer_init"):
                    method = adapt_m

                # 适配后形状必须匹配目标
                if w.shape != dst_w.shape:
                    continue
                result[key] = w
                stats[method] = stats.get(method, 0) + 1
                migrations.append({"key": key, "method": method})
            else:
                # ── 非层权重 ──
                if key in source_sd:
                    w = source_sd[key].clone()
                    if any(pk in key for pk in self.HEAD_PROJ_KEYS):
                        w, method = self._adapt_head_proj(w, key)
                    else:
                        w, method = self._adapt_by_shape(w, key)
                    if w.shape != dst_w.shape:
                        continue
                    result[key] = w
                    stats[method] = stats.get(method, 0) + 1
                    migrations.append({"key": key, "method": method})
                # 源无此键（loop_gate等新组件）→ 跳过，保持默认初始化

        self.report["migrations"] = migrations
        return result

    def load_into(
        self,
        target_model: Any,
        source_sd: Dict[str, torch.Tensor],
        strict: bool = False,
        freeze_loaded: bool = False,
    ) -> Dict[str, Any]:
        """迁移并加载到目标模型

        Args:
            target_model: 目标模型（FourHeadLanguageModel）
            source_sd: 源权重state_dict
            strict: 严格模式（不匹配报错）
            freeze_loaded: 冻结加载的权重

        Returns:
            迁移报告（含每键方式、加载统计）
        """
        migrated = self.migrate_state_dict(
            target_model.state_dict(), source_sd)

        # 加载（迁移键已按目标形状适配）
        compatible = migrated
        skipped = []
        result = target_model.load_state_dict(compatible, strict=strict)

        if freeze_loaded:
            for name, param in target_model.named_parameters():
                if name in compatible:
                    param.requires_grad = False

        self.report["loaded_keys"] = len(compatible)
        self.report["skipped_keys"] = skipped[:50]
        self.report["missing_keys"] = (
            list(result.missing_keys)[:50]
            if hasattr(result, "missing_keys") else []
        )
        self.report["unexpected_keys"] = (
            list(result.unexpected_keys)[:50]
            if hasattr(result, "unexpected_keys") else []
        )
        return self.report


__all__ = ["ArchitectureDescriptor", "ArchitectureAdapter"]
