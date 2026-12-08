# -*- coding: utf-8 -*-
"""DimensionExtensionMixin — [P423] 符号-表征矩阵扩容器（列轴：维度扩展执行器）

设计（P423 二章/三章）：
  - 触发：should_extend_dimensions() 判定器（P324-4，_dim_extension_counter ≥ threshold 且 d < max）
  - 执行：残差流维度 d_model 扩展（896→1024），**head_dim 固定不变**（RoPE 几何不变，freq_cis 无需重建）
  - 协议：老参数保留 + 新维度初始化（P423 2.2：输出侧新列零、输入侧新行小方差、norm 新分量=1）
  - 接线：forward 入口调用 _maybe_extend_dimensions()（训练时），扩展后循环机制继续工作

通用形状扫描（而非逐层硬编码）：
  遍历 named_modules，按模块类型 + 角色规则重建所有维度依赖层——
    后续新增任何依赖 d_model 的层自动被覆盖（统一协议）。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

_logger = logging.getLogger("DimExtMixin")


class DimensionExtensionMixin:
    """维度列轴扩展执行器（[P423] EmbeddingGrower 列轴接线）"""

    # ── 装配 ──────────────────────────────────────────────
    def _setup_dim_extension(self, enabled: bool = False,
                             threshold: int = 5,
                             max_d_model: int = 1024) -> None:
        """[P421] 配置化维度扩展开关（由 __init__ 调用）"""
        self._dim_extension_enabled = bool(enabled)
        self._dim_extension_threshold = int(threshold)
        self._max_d_model = int(max_d_model)
        self._dim_extension_counter = 0
        _logger.info("[P423] 维度扩展执行器就绪: enabled=%s threshold=%d max_d_model=%d",
                     enabled, threshold, max_d_model)

    # ── 触发（forward 入口调用）────────────────────────────
    def _maybe_extend_dimensions(self) -> bool:
        """训练时检查判定器：达到阈值且未达上限 → 执行列轴扩展"""
        if not getattr(self, "_dim_extension_enabled", False) or not self.training:
            return False
        extend, new_d = self.should_extend_dimensions(self.d_model, self._max_d_model)
        if not extend:
            return False
        self._extend_dimensions(int(new_d))
        self._dim_extension_counter = 0
        return True

    # ── 执行（列轴：残差流扩展，head_dim 固定）────────────
    def _extend_dimensions(self, new_d: int) -> None:
        """扩展残差流维度：老参数保留 + 新维度按角色初始化（P423 2.2 协议）"""
        old_d = int(self.d_model)
        delta = int(new_d) - old_d
        if delta <= 0:
            _logger.warning("[P423] 扩展目标 %d ≤ 当前 %d，跳过", new_d, old_d)
            return

        _logger.info("[P423] 列轴扩展: d_model %d → %d (delta=%d, head_dim=%d 不变)",
                     old_d, new_d, delta, self.head_dim)

        # 1) embedding 列扩展（新列零：残差流输出侧从零成长）+ lm_head 重新绑定
        old_emb = self.embedding.weight.data          # (vocab, old_d)
        new_emb = torch.cat([old_emb,
                             torch.zeros(old_emb.shape[0], delta,
                                         dtype=old_emb.dtype, device=old_emb.device)],
                            dim=1)
        self.embedding = nn.Embedding(old_emb.shape[0], new_d)
        with torch.no_grad():
            self.embedding.weight.copy_(new_emb)
        if hasattr(self, "lm_head"):
            # 绑定保持：lm_head 重建为 (vocab, new_d) 后重新绑定 embedding
            self.lm_head = nn.Linear(new_d, old_emb.shape[0], bias=False)
            self.lm_head.weight = self.embedding.weight

        # 2) 通用扫描重建：遍历所有模块，按角色扩展维度依赖参数
        for name, module in self.named_modules():
            if module is self.embedding or module is self.lm_head:
                continue
            self._resize_module(module, old_d, delta, name)

        # 3) 更新元数据
        self.d_model = new_d
        if hasattr(self, "_last_num_loops"):
            pass  # 循环次数不受维度影响
        _logger.info("[P423] 列轴扩展完成: d_model=%d, 绑定保持=%s",
                     self.d_model,
                     (self.lm_head.weight is self.embedding.weight))

    def _resize_module(self, module: nn.Module, old_d: int, delta: int,
                       name: str = "") -> None:
        """按角色扩展单个模块（统一协议：不认识的层安全跳过）

        角色规则：
          - attention 投影（W_Q/W_K/W_V/out_proj）输出侧 = head 空间（head_dim 固定）→ 只扩输入侧
          - 其余 Linear：in==old_d 扩输入列（小方差）；out==old_d 扩输出行（零，残差流从零成长）
        """
        try:
            # RMSNorm / LayerNorm：weight (d,) → 新分量=1；bias (d,) → 新分量=0
            # 仅当维度 == old_d 才扩展（防误伤 loop_controller 内部小 LN）
            is_norm_like = isinstance(module, (nn.LayerNorm,)) or \
                (hasattr(module, "weight") and isinstance(module.weight, nn.Parameter)
                 and not isinstance(module, nn.Linear))
            if is_norm_like and hasattr(module, "weight") and \
               tuple(module.weight.shape) == (old_d,):
                w = module.weight.data
                nw = torch.cat([w, torch.ones(delta, dtype=w.dtype, device=w.device)])
                module.weight = nn.Parameter(nw)
                if hasattr(module, "bias") and module.bias is not None and \
                   tuple(module.bias.shape) == (old_d,):
                    b = module.bias.data
                    nb = torch.cat([b, torch.zeros(delta, dtype=b.dtype, device=b.device)])
                    module.bias = nn.Parameter(nb)
                return

            # nn.Linear：weight (out, in)；先列扩展（输入侧）再行扩展（输出侧），链式更新
            if isinstance(module, nn.Linear):
                w = module.weight.data
                out, in_ = w.shape
                is_qkv = name.endswith(("W_Q", "W_K", "W_V"))   # 输入=残差流/输出=head空间
                is_out_proj = name.endswith("out_proj")          # 输入=head空间/输出=残差流
                changed = False
                if in_ == old_d and not is_out_proj:  # 输入侧扩展（残差流输入）→ 新列小方差
                    w = torch.cat([w, torch.randn(out, delta, dtype=w.dtype,
                                                  device=w.device) * 0.02], dim=1)
                    changed = True
                if out == old_d and not is_qkv:       # 输出侧扩展（残差流输出）→ 新行零
                    w = torch.cat([w, torch.zeros(delta, w.shape[1], dtype=w.dtype,
                                                  device=w.device)], dim=0)
                    changed = True
                    if module.bias is not None:       # bias 输出侧同步（新分量 0）
                        b = module.bias.data
                        module.bias = nn.Parameter(torch.cat(
                            [b, torch.zeros(delta, dtype=b.dtype, device=b.device)]))
                if changed:
                    module.weight = nn.Parameter(w)
                return

            # 其他 2D 参数（loop_position_encoding (pe, old_d) 等）→ 新列小方差
            for pname, p in list(module._parameters.items()):
                if p is None or not isinstance(p, nn.Parameter):
                    continue
                if tuple(p.shape) == (old_d,):
                    np_ = torch.cat([p.data, torch.ones(delta, dtype=p.dtype,
                                                        device=p.device)])
                    setattr(module, pname, nn.Parameter(np_))
                elif len(p.shape) == 2 and p.shape[1] == old_d and p.shape[0] != old_d:
                    np_ = torch.cat([p.data, torch.randn(p.shape[0], delta,
                                                         dtype=p.dtype,
                                                         device=p.device) * 0.02],
                                    dim=1)
                    setattr(module, pname, nn.Parameter(np_))
        except Exception as e:  # noqa: BLE001 — L8 单模块失败不影响整体
            _logger.warning("[P423] 模块重建失败(%s): %s", type(module).__name__,
                            str(e)[:120])
