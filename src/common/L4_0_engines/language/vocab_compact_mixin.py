# -*- coding: utf-8 -*-
"""VocabCompactMixin — [T5] 活跃子词表装配（P423 自训符号空间）

功能：
  1. 收敛词表：embedding/lm_head 从 151936 → 29124 活跃 + 1 UNK（29125）
  2. embedding 用提纯子矩阵初始化（老师参数扩散进来，训练接管）
  3. 原 BPE 空间 ↔ 子集索引双向映射（forward 入口映射、generate 出口反映射）
  4. 权重绑定保持（lm_head.weight = embedding.weight）

映射协议（幂等由"空间隔离"保证）：
  - forward 入口只接受原空间 id（0..151935），查表 → 子集（0..29124）
  - generate 采样得到子集索引 → 反映射回原空间再拼接，输出恒为原空间
  - labels 同理映射（-100 原样保留）

依赖主类持有：embedding / lm_head / vocab_size（装配前）
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

_logger = logging.getLogger("VocabCompact")


class VocabCompactMixin:
    """活跃子词表装配 Mixin（[T5]/P423）"""

    # ── 装配 ──────────────────────────────────────────────
    def _setup_vocab_compact(self, cfg: Optional[Dict[str, Any]]) -> None:
        """按配置装配活跃子词表（cfg=None 或 enabled=false → 不装配，零回归）"""
        self._compact_enabled = False
        if not cfg or not cfg.get("enabled", False):
            return
        try:
            d = str(cfg.get("dir", "data/datasets/text/vocab/vocab_compact_32k"))
            root = Path(self._compact_project_root()) / d if not os.path.isabs(d) else Path(d)
            map_file = root / cfg.get("id_map_file", "id_map.json")
            emb_file = root / cfg.get("embedding_file", "embedding.pt")
            if not map_file.exists() or not emb_file.exists():
                _logger.warning("[T5] vocab_compact 文件缺失: %s / %s → 不装配", map_file, emb_file)
                return

            with open(map_file, "r", encoding="utf-8") as f:
                m = json.load(f)
            K = int(m["K"])                 # 活跃数（29124）
            unk = int(m["UNK_id"])          # UNK 索引（=K）
            id_map = {int(k): int(v) for k, v in m["id_map"].items()}

            sd = torch.load(str(emb_file), map_location="cpu", weights_only=False)
            emb = sd["embedding"]           # (K, d_model)
            assert emb.shape[0] == K, f"embedding 行数 {emb.shape[0]} != K {K}"
            # [T5] 提纯表 d_model 必须与模型一致（不一致 → 拒绝装配，防静默错配）
            if emb.shape[1] != self.d_model:
                _logger.warning("[T5] vocab_compact d_model 不匹配: 表 %d != 模型 %d → 不装配",
                                emb.shape[1], self.d_model)
                return
            d_model = self.d_model

            # 模型词表 = K 活跃 + 1 UNK
            compact_vocab = K + 1
            self.vocab_size = compact_vocab

            # 重建 embedding：活跃行 + UNK 行（随机小初始化）
            new_emb = torch.empty(compact_vocab, d_model, dtype=emb.dtype)
            new_emb[:K] = emb
            nn_init_std = 0.02
            new_emb[K:] = torch.randn(1, d_model) * nn_init_std
            self.embedding = torch.nn.Embedding(compact_vocab, d_model)
            with torch.no_grad():
                self.embedding.weight.copy_(new_emb)
            # 绑定保持（lm_head 自动跟随新 embedding 尺寸）
            self.lm_head = torch.nn.Linear(d_model, compact_vocab, bias=False)
            self.lm_head.weight = self.embedding.weight

            # 映射表：原空间 0..teacher_vocab-1 → 子集 0..K（UNK=K）
            teacher_vocab = int(cfg.get("teacher_vocab_size", 151936))
            map_table = torch.full((teacher_vocab,), unk, dtype=torch.long)
            for oid, nid in id_map.items():
                if 0 <= oid < teacher_vocab:
                    map_table[oid] = nid
            self.register_buffer("_compact_fwd", map_table, persistent=False)
            # 逆映射：子集 0..K → 原空间（UNK → 0 兜底）
            inv = torch.zeros(K + 1, dtype=torch.long)
            for oid, nid in id_map.items():
                inv[nid] = oid
            self.register_buffer("_compact_inv", inv, persistent=False)

            self._compact_enabled = True
            _logger.info(
                "[T5] 活跃子词表装配完成: %d→%d (embedding %s, 省参 %.1f%%)",
                151936, compact_vocab, tuple(new_emb.shape),
                100.0 * (1 - compact_vocab / teacher_vocab))
        except Exception as e:  # noqa: BLE001 — L8 装配失败不阻塞模型（回退原词表）
            _logger.warning("[T5] vocab_compact 装配失败(回退原词表): %s", str(e)[:120])
            self._compact_enabled = False

    def _compact_project_root(self) -> str:
        try:
            from common.L5_0_core.path_canon import path_canon
            return path_canon.canonicalize("")
        except Exception as e:  # noqa: BLE001
            _logger.warning("_compact_project_root 执行失败: %s", e)
            return os.getcwd()

    # ── 映射 ──────────────────────────────────────────────
    def _compact_map_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """原空间 id → 子集索引（labels 的 -100 原样保留）"""
        if not self._compact_enabled:
            return input_ids
        flat = input_ids.reshape(-1)
        mask = flat != -100
        out = flat.clone()
        idx = flat[mask].clamp(min=0, max=self._compact_fwd.numel() - 1)
        out[mask] = self._compact_fwd[idx]
        return out.reshape(input_ids.shape)

    def _compact_restore(self, sub_ids: torch.Tensor) -> torch.Tensor:
        """子集索引 → 原空间 id（generate 采样后反映射）"""
        if not self._compact_enabled:
            return sub_ids
        idx = sub_ids.clamp(min=0, max=self._compact_inv.numel() - 1)
        return self._compact_inv[idx]
