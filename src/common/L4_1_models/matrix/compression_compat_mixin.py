# -*- coding: utf-8 -*-
"""
压缩管线兼容层 Mixin（P381）

为了让迭代压缩管线（iterative_compression.py）能正确调用 CognitiveMatrixCore，
提供统一的兼容接口。

背景：
  压缩管线是按旧版 core 接口设计的（core.forward(visual_feat=...)），
  后来 core 被拆成了一堆 mixin，统一 forward 接口没了，导致接口漂移。
  这个 Mixin 把所有兼容接口集中在这里，以后接口变了只改这一个文件。

提供的兼容接口：
  1. forward(visual_feat=...) → dict （压缩管线期望的前向接口）
  2. concept_decoder （概念解码器，已在 MatrixConceptDecoderMixin 里）
  3. entity_dim （实体维度，core __init__ 里已经有了，不用在 Mixin 里加）

创建时间：2026-09-23
"""
import torch
import torch.nn as nn


class CompressionCompatMixin:
    """压缩管线兼容层 Mixin（P381）。

    集中管理所有为了适配外部压缩管线而加的兼容接口，
    避免零散修改 core 主类。
    """

    # ═══════════════════════════════════════════════════════════════
    # 压缩管线期望的 forward 接口
    # ═══════════════════════════════════════════════════════════════

    def forward(self, visual_feat: torch.Tensor = None, **kwargs) -> dict:
        """统一前向接口（P381 兼容层）。

        适配 E2ECompressionContainer 期望的 core.forward(visual_feat=...) 接口。
        实际内部走 _fuse_state → _get_compact_state 的流程。

        Args:
            visual_feat: 输入特征向量（1D tensor）
            **kwargs: 其他兼容参数

        Returns:
            dict: 包含 "compact" 和 "prediction" 键
        """
        if visual_feat is not None:
            # 确保是 1D 张量
            if visual_feat.dim() > 1:
                visual_feat = visual_feat.reshape(-1)
            # [P381] _fuse_state 期望输入是 entity_dim + relation_dim + state_dim 维
            # 我们只传了 visual_feat (entity_dim 维)，需要补零到完整输入维度
            input_feat_dim = self.entity_dim + self.relation_dim + self.state_dim
            if visual_feat.numel() < input_feat_dim:
                # 补零到完整输入维度
                padded = torch.zeros(input_feat_dim, device=visual_feat.device, dtype=visual_feat.dtype)
                padded[:visual_feat.numel()] = visual_feat
                visual_feat = padded
            # 融合输入特征到状态
            self._fuse_state(visual_feat)

        # 获取紧凑状态
        compact = self._get_compact_state()

        return {"compact": compact, "prediction": compact}
