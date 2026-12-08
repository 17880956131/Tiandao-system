# -*- coding: utf-8 -*-
"""VocabGrower — [P423] 符号-表征矩阵扩容器（行轴：词表增长器）

设计（P423 三章）：
  触发：学习树新概念叶子 / 语料 OOV 高频统计（本轮：OOV 统计 + 学习树触发预留接口）
  执行：embedding 行增加（老行保留 + 新行小方差初始化），lm_head 绑定由装配层同步
  收敛：活跃子词表从静态收敛 → 动态成长（新 token = 新"概念叶子"）

与 VocabCompactMixin 的关系（解耦）：
  VocabGrower 只更新 T5 产物（embedding.pt / id_map.json / active_ids.json）；
  下次装配时 VocabCompactMixin 自动读到增长后的词表，无需改装配代码。

配置化：configs/model/cognitive/vocab_grower.yaml（enabled/top_k/min_freq/init_std_scale…）
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

_logger = logging.getLogger("VocabGrower")

_DEFAULT_COMPACT_DIR = "data/datasets/text/vocab/vocab_compact_32k"


class VocabGrower:
    """词表行轴增长器（[P423] 行轴 / EmbeddingGrower 之一）"""

    def __init__(self, compact_dir: str = _DEFAULT_COMPACT_DIR,
                 teacher_vocab_size: int = 151936,
                 init_std_scale: float = 0.02,
                 seed: Optional[int] = None):
        self.compact_dir = str(compact_dir)
        self.teacher_vocab_size = int(teacher_vocab_size)
        self.init_std_scale = float(init_std_scale)
        if seed is not None:
            torch.manual_seed(seed)
        self._triggers: List[Callable[[], List[int]]] = []
        self._load()

    # ── 产物加载 ────────────────────────────────────────────
    def _load(self) -> None:
        root = Path(self.compact_dir)
        self.map_file = root / "id_map.json"
        self.emb_file = root / "embedding.pt"
        self.active_file = root / "active_ids.json"
        if not self.map_file.exists() or not self.emb_file.exists():
            raise FileNotFoundError(f"[P423] 词表产物缺失: {self.map_file} / {self.emb_file}")
        with open(self.map_file, "r", encoding="utf-8") as f:
            self.id_map_data = json.load(f)
        self.K = int(self.id_map_data["K"])
        self.unk = int(self.id_map_data["UNK_id"])
        self.id_map = {int(k): int(v) for k, v in self.id_map_data["id_map"].items()}
        self.sd = torch.load(str(self.emb_file), map_location="cpu", weights_only=False)
        self.embedding = self.sd["embedding"]            # (K, d_model)
        assert self.embedding.shape[0] == self.K
        self.d_model = int(self.embedding.shape[1])
        if self.active_file.exists():
            with open(self.active_file, "r", encoding="utf-8") as f:
                self.active_data = json.load(f)
        else:
            self.active_data = {"K": self.K, "special_tokens": [], "active_ids": []}
        _logger.info("[P423] VocabGrower 就绪: K=%d, d_model=%d", self.K, self.d_model)

    # ── 触发源 ──────────────────────────────────────────────
    def register_learning_tree_trigger(self, callback: Callable[[], List[int]]) -> None:
        """[P412] 学习树触发预留：回调返回需要新增的原空间 token id 列表"""
        self._triggers.append(callback)
        _logger.info("[P423] 已注册学习树触发源 ×%d", len(self._triggers))

    # ── 语料 OOV 高频统计（本轮主触发）────────────────────
    def collect_oov(self, corpus_path: str, top_k: int = 100,
                    min_freq: int = 3, max_sentences: Optional[int] = None,
                    tokenizer: Optional[Any] = None) -> List[int]:
        """对语料 tokenize，统计未入活跃子词表的原空间 id 频次，返回 top_k 候选

        Args:
            corpus_path: 语料文件（每行一句）
            top_k: 返回候选数（最终按 grow 时可用槽位裁剪）
            min_freq: 最低出现频次
            max_sentences: 抽样句数上限（None=全量）
            tokenizer: tokenizers 实例（缺省用 qwen_bpe.QwenBPE）
        """
        if tokenizer is None:
            from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
            tokenizer = QwenBPE.resolve(
                tokenizer_json="data/datasets/text/vocab/qwen_bpe/tokenizer.json")
        if tokenizer is None:
            raise FileNotFoundError("[P423] QwenBPE tokenizer 未就绪（缺 tokenizer.json）")
        if tokenizer is None or not hasattr(tokenizer, "encode") or \
           not callable(getattr(tokenizer, "encode", None)):
            raise ValueError("[P423] tokenizer 需提供 encode(text)->ids 接口")

        from collections import Counter
        freq: Counter = Counter()
        active = set(self.id_map.keys())          # 已在活跃表的原 id
        n_sent = 0
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ids = tokenizer.encode(line)
                except Exception:  # noqa: BLE001 — 单句失败跳过
                    continue
                for oid in ids:
                    if oid not in active and oid < self.teacher_vocab_size:
                        freq[oid] += 1
                n_sent += 1
                if max_sentences and n_sent >= max_sentences:
                    break
        cand = [oid for oid, c in freq.most_common(top_k) if c >= min_freq]
        _logger.info("[P423] 语料 OOV 统计: %d 句, 未活跃候选 %d (top_k=%d, min_freq=%d)",
                     n_sent, len(cand), top_k, min_freq)
        return cand

    # ── 增长执行（行轴）────────────────────────────────────
    def grow(self, new_orig_ids: List[int]) -> Dict[str, Any]:
        """行轴增长：老行保留 + 新行小方差初始化，同步更新三件产物

        协议（P423 2.2）：老行不动；新行 randn * (emb.std() * init_std_scale)
        """
        new_ids = [int(i) for i in new_orig_ids if 0 <= int(i) < self.teacher_vocab_size
                   and int(i) not in self.id_map]
        if not new_ids:
            _logger.info("[P423] 无新增词元（全部已活跃或越界），跳过增长")
            return {"grew": 0, "K": self.K}

        n = len(new_ids)
        K_new = self.K + n
        d = self.d_model
        emb = self.embedding
        new_rows = torch.randn(n, d) * (float(emb.std()) * self.init_std_scale)
        emb_new = torch.cat([emb, new_rows], dim=0)   # 老行保留，新行小方差

        # 新原 id → 新子集索引（K+1 .. K+n）
        for j, oid in enumerate(new_ids):
            self.id_map[oid] = self.K + 1 + j

        # 更新产物 1: embedding.pt
        self.sd["embedding"] = emb_new
        self.sd["vocab_size"] = K_new
        if isinstance(self.sd.get("active_ids"), list):
            self.sd["active_ids"].extend(new_ids)
        torch.save(self.sd, str(self.emb_file))

        # 更新产物 2: id_map.json（K / UNK_id / id_map 追加）
        self.id_map_data["K"] = K_new
        self.id_map_data["UNK_id"] = K_new          # UNK 永远 = 当前活跃数（装配层约定）
        for oid in new_ids:
            self.id_map_data["id_map"][str(oid)] = self.id_map[oid]
        with open(self.map_file, "w", encoding="utf-8") as f:
            json.dump(self.id_map_data, f, ensure_ascii=False)

        # 更新产物 3: active_ids.json
        self.active_data["K"] = K_new
        self.active_data.setdefault("active_ids", []).extend(new_ids)
        with open(self.active_file, "w", encoding="utf-8") as f:
            json.dump(self.active_data, f, ensure_ascii=False)

        self.K = K_new
        self.embedding = emb_new
        _logger.info("[P423] 词表行轴增长: %d → %d (+%d, 新行 std≈%.4f)",
                     K_new - n, K_new, n, float(new_rows.std()))
        return {"grew": n, "K": K_new, "new_ids": new_ids}

    # ── 便捷：统计 + 增长一体 ───────────────────────────────
    def grow_from_corpus(self, corpus_path: str, top_k: int = 100,
                         min_freq: int = 3, max_sentences: Optional[int] = None,
                         tokenizer: Optional[Any] = None) -> Dict[str, Any]:
        cand = self.collect_oov(corpus_path, top_k=top_k, min_freq=min_freq,
                                max_sentences=max_sentences, tokenizer=tokenizer)
        return self.grow(cand)

    def get_status(self) -> Dict[str, Any]:
        return {"K": self.K, "d_model": self.d_model,
                "teacher_vocab_size": self.teacher_vocab_size,
                "triggers": len(self._triggers)}
