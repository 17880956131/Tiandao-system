# -*- coding: utf-8 -*-
"""
动态词汇习得（VocabGrowth）— Phase 9-词汇 P1

参照人类词汇量增长机制（2026-08-02）：
  - 感知-命名配对：感知输入（HUD 标签/工具结果/对话文本）中的新字符 = 新词候选
  - 重复暴露巩固：新词候选出现 ≥ growth_threshold 次 → 习得（人类每天学 5-10 个新词）
  - 新词不破坏旧词：embedding/lm_head 动态扩展，新行均值初始化，旧参数保留
  - 词汇-概念网络：习得新词 → 注册进全局意识空间（ConsciousnessRegistry 统一概念表）
  - 遗忘曲线（可选）：长期未出现且低频的词降权登记（forget_enabled 可关）
  - 先验贝叶斯快速习得（P269，默认关）：映射神经贝叶斯模型（北大/北师大 2026，
    皮层先验 VOTC × 海马样例的双分离）——皮层先验（Qwen 知识向量）与"已习得概念
    中心"契合度高 → 习得阈值下调（少暴露即可习得）；不契合则回退纯频率通道。

机制：
  1. observe(text)：感知/交互文本 → 统计词表外字符（新词候选 + 频率）
  2. maybe_learn(decoder)：候选 ≥ 阈值 → 习得（词表登记 + 解码器扩容 + 概念注册 + 持久化）
  3. _effective_threshold(ch)：先验调制阈值（P269 默认关时恒 = growth_threshold，逐位一致）
  4. _extend_decoder：embedding/lm_head 动态扩容（旧参数冻结，新行均值初始化）
  5. save()：词表持久化（next_id 递增）
  6. L8 降级 + L13 激活报告

依赖: concept_decoder.py + hilbert/registry.py（均不修改原文件，扩容在补丁模块内完成）
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional
from common.L1_0_definitions.strict_init import handle_init_error

import torch
import torch.nn as nn
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("VocabGrowth")

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
# [P327] 词汇习得配置默认路径（已迁入 model/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(_ROOT, "configs", "model", "language_vocab.yaml")
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("language_vocab", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("vocab_growth 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("vocab", {}) or {}
    except Exception as e:  # noqa: BLE001
        handle_init_error("vocab_growth", e, logger=logger)
        logger.warning("词汇量配置加载失败: %s", e)
    return {}


class VocabGrowth(BaseSingleton):
    """动态词汇习得（单例）——词汇量随时间增长，与认知意识矩阵联动"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.vocab_file = cfg.get("vocab_file", "data/datasets/text/vocab/unified_vocab_freq.json")  # P451§15.9 兜底对齐真源
        if not os.path.isabs(self.vocab_file):
            self.vocab_file = os.path.join(_ROOT, self.vocab_file)
        self.initial_capacity = int(cfg.get("initial_capacity", 2048))
        self.max_capacity = int(cfg.get("max_capacity", 8192))
        self.growth_threshold = int(cfg.get("growth_threshold", 3))
        self.forget_enabled = bool(cfg.get("forget_enabled", True))
        self.mode = str(cfg.get("mode", "char")).lower()   # char | qwen_bpe（知识源选型）

        # [P269] 先验贝叶斯概念习得（默认关；配置驱动，禁硬编码）
        _pa = cfg.get("prior_acquire", {}) or {}
        self.prior_enabled = bool(_pa.get("enabled", False))
        self.prior_max_boost = max(0.0, min(0.95, float(_pa.get("prior_max_boost", 0.6))))
        self.prior_weight_gain = max(0.0, float(_pa.get("weight_gain", 1.0)))
        self.prior_min_exposures = max(1, int(_pa.get("min_exposures", 1)))

        self._tokens: Dict[str, str] = {}          # id -> char
        self._id_of: Dict[str, int] = {}           # char -> id
        self._next_id: int = 0
        self._freq: Dict[str, int] = {}
        self._new_candidates: Counter = Counter()  # 词表外新词候选计数
        self._learned: List[Dict[str, Any]] = []   # 习得记录
        self._forgotten: List[str] = []            # 遗忘登记
        self._decoder: Any = None                  # 挂接的概念流解码器（扩容目标）
        self._last_seen: Dict[str, float] = {}
        self._bpe: Any = None                      # QwenBPE 复用句柄（懒解析）
        self._knowledge: Any = None                # Qwen 知识向量源（L8 缺失置 None）
        # [P269] 先验中心（已习得概念的知识向量运行均值；None=无先验可用→回退纯频率）
        self._prior_centroid: Any = None
        self._prior_stats: Dict[str, int] = {"prior_fast": 0, "freq_slow": 0}

        if not self.enabled:
            self.failed_reason = "vocab.enabled=false（L8 降级，词汇习得关闭）"
            logger.warning("动态词汇习得已禁用")
            return
        try:
            self._load_vocab()
            self._load_knowledge()
            self.ok = True
            logger.info("动态词汇习得激活: 词表=%d（初始容量 %d，上限 %d，阈值 %d，知识源=%s）",
                        len(self._tokens), self.initial_capacity,
                        self.max_capacity, self.growth_threshold,
                        "可用" if self._knowledge is not None else "无(L8)")
        except Exception as e:  # noqa: BLE001
            handle_init_error("vocab_growth", e, logger=logger)
            self.ok = False
            self.failed_reason = f"{type(e).__name__}: {e}"
            logger.warning("动态词汇习得初始化失败（L8 降级）: %s", e)

    def _load_knowledge(self) -> None:
        """加载知识源（词表模式对齐 core.py：char→char_2048_knowledge.pt /
        qwen_bpe→knowledge_extracted_decoder.pt；补丁12/补丁40 提取产物）
        L8：文件缺失/加载失败 → 保持 None（扩容新行均值初始化，先验通道回退纯频率）
        """
        kname = ("knowledge_extracted_decoder.pt"
                 if self.mode == "qwen_bpe" else "char_2048_knowledge.pt")
        path = os.path.join(_ROOT, "data", "checkpoints", kname)
        if not os.path.exists(path):
            logger.warning("知识源缺失（扩容新行均值初始化）: %s", path)
            return
        try:
            data = torch.load(path, map_location="cpu")
            self._knowledge = data.get("embedding.weight")
            if self._knowledge is not None:
                logger.info("知识源加载: %s", tuple(self._knowledge.shape))
        except Exception as e:  # noqa: BLE001 — L8
            self._knowledge = None
            logger.warning("知识源加载失败（扩容新行均值初始化）: %s", e)

    def _knowledge_vec(self, ch: str) -> Any:
        """char → 知识向量（128 维）；不可用/编码失败 → None（调用方回退均值）

        取数口径与词表模式对齐（P96：训练-推理词表口径必须一致）：
        - char 模式：知识表为 char_2048_knowledge.pt，按 char 词表 id 取行；
        - qwen_bpe 模式：知识表为 knowledge_extracted_decoder.pt，按 BPE 子词行均值。
        L8：越界/未登录/异常 → None。
        """
        if self._knowledge is None:
            return None
        try:
            if self.mode != "qwen_bpe":
                tid = self._id_of.get(str(ch))
                if tid is None or not 0 <= tid < self._knowledge.shape[0]:
                    return None
                return self._knowledge[tid]
            import torch
            if self._bpe is None:
                from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
                self._bpe = QwenBPE.resolve(
                    tokenizer_json=os.path.join(_ROOT, "data", "vocab",
                                                "qwen_bpe", "tokenizer.json"))
            if self._bpe is None:
                return None
            ids = [i for i in self._bpe.encode(ch)
                   if 0 <= i < self._knowledge.shape[0]]
            if not ids:
                return None
            return self._knowledge[ids].mean(0)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("知识向量查询失败(降级): %s", e)
            return None

    def _load_vocab(self) -> None:
        """加载频率词表（优先 unified_vocab_freq.json，缺省回退旧词表兼容）"""
        path = self.vocab_file
        if not os.path.exists(path):
            fallback = os.path.join(_ROOT, "data", "vocab", "unified_vocab.json")
            if os.path.exists(fallback):
                path = fallback
                logger.warning("频率词表不存在，回退旧词表: %s", fallback)
            else:
                raise FileNotFoundError(f"词表文件不存在: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tokens = data.get("tokens", {})
        for k, ch in tokens.items():
            tid = int(k)
            self._tokens[str(tid)] = str(ch)
            self._id_of[str(ch)] = tid
        self._next_id = max(self._next_id, int(data.get("next_id", len(tokens))))
        freq = data.get("frequency", {})
        for k, v in freq.items():
            try:
                self._freq[str(self._tokens.get(str(k), ""))] = int(v)
            except Exception as e:  # noqa: BLE001
                handle_init_error("vocab_growth", e, logger=logger)
                logger.warning("_load_vocab 执行失败: %s", e)
                continue
        if not self._tokens:
            raise ValueError("词表为空")

    # ── 感知-命名配对：观察感知/交互文本 ──

    def observe(self, text: Any) -> int:
        """感知/交互文本 → 统计词表外字符（新词候选）

        Returns:
            本次观察到的词表外新字符数
        """
        if not isinstance(text, str) or not text or not self.ok:
            return 0
        new_count = 0
        for ch in text:
            if ch in "\r\n \t":
                continue
            if ch in self._id_of:
                continue
            self._new_candidates[ch] += 1
            self._last_seen[ch] = time.time()
            new_count += 1
        return new_count

    # ── 先验贝叶斯概念习得（P269；默认关，配置驱动）──

    def _prior_score(self, ch: str) -> float:
        """候选词相对「已习得概念中心」的先验契合度 → [0,1]

        神经贝叶斯（北大/北师大 2026，Nature Communications）：皮层先验（VOTC）
        给出概念结构；先验越契合 → 越少暴露即可习得（快速学习）。
        L8：无知识源 / 无先验中心 / 计算异常 → 0.0（回退纯频率通道）。
        """
        if not self.prior_enabled or self._prior_centroid is None:
            return 0.0
        kv = self._knowledge_vec(ch)
        if kv is None:
            return 0.0
        try:
            a = torch.as_tensor(kv, dtype=torch.float32).flatten()
            b = torch.as_tensor(self._prior_centroid, dtype=torch.float32).flatten()
            if a.numel() != b.numel():
                return 0.0
            na, nb = float(a.norm()), float(b.norm())
            if na == 0.0 or nb == 0.0:
                return 0.0
            cos = float((a @ b) / (na * nb))
            return max(0.0, min(1.0, (cos + 1.0) / 2.0))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("先验契合度计算失败(降级): %s", e)
            return 0.0

    def _effective_threshold(self, ch: str) -> int:
        """先验调制后的习得阈值：先验强 → 阈值低 → 快速习得

        默认关（prior_enabled=false）时恒返回 growth_threshold——与改造前逐位一致；
        下限 prior_min_exposures 防止先验把证据门槛压到 0。
        """
        if not self.prior_enabled:
            return self.growth_threshold
        boost = self.prior_max_boost * self._prior_score(ch)
        eff = int(round(self.growth_threshold * (1.0 - boost)))
        return max(self.prior_min_exposures, min(self.growth_threshold, eff))

    def _prior_weight_of(self, ch: str) -> float:
        """概念注册先验权重：1.0（无先验）→ 1.0+weight_gain（先验最强）"""
        if not self.prior_enabled:
            return 1.0
        return 1.0 + self.prior_weight_gain * self._prior_score(ch)

    def _update_prior_centroid(self, ch: str) -> None:
        """习得新词后更新先验中心（已习得概念知识向量的指数运行均值）"""
        if not self.prior_enabled:
            return
        kv = self._knowledge_vec(ch)
        if kv is None:
            return
        try:
            v = torch.as_tensor(kv, dtype=torch.float32).flatten()
            if self._prior_centroid is None:
                self._prior_centroid = v
                return
            b = torch.as_tensor(self._prior_centroid, dtype=torch.float32).flatten()
            if b.numel() == v.numel():
                self._prior_centroid = b * 0.9 + v * 0.1
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("先验中心更新失败(降级): %s", e)

    # ── 习得触发（重复暴露巩固）──

    def maybe_learn(self, decoder: Any = None) -> List[int]:
        """新词候选 ≥ 阈值 → 习得（扩容 + 概念注册 + 持久化）

        Args:
            decoder: 概念流解码器（扩容目标；None 则仅登记词表）

        Returns:
            本次习得的新词 id 列表
        """
        if not self.ok:
            return []
        if decoder is not None:
            self._decoder = decoder
        learned_ids = []
        for ch, cnt in list(self._new_candidates.items()):
            if ch in self._id_of:
                del self._new_candidates[ch]
                continue
            if cnt < self._effective_threshold(ch):
                continue
            if self._next_id >= self.max_capacity:
                logger.info("词表达上限 %d，暂停习得（保留候选）", self.max_capacity)
                break
            new_id = self._learn_word(ch)
            learned_ids.append(new_id)
        if learned_ids:
            self.save()
        return learned_ids

    def _learn_word(self, ch: str) -> int:
        """习得单个词：词表登记 + 解码器扩容 + 概念注册意识空间"""
        new_id = self._next_id
        self._tokens[str(new_id)] = ch
        self._id_of[ch] = new_id
        self._freq[ch] = int(self._new_candidates[ch])
        self._next_id += 1
        self._learned.append({
            "char": ch, "id": new_id, "ts": time.time(),
            "count": int(self._new_candidates[ch]),
        })
        del self._new_candidates[ch]
        # 解码器扩容（新词不破坏旧词）
        if self._decoder is not None:
            try:
                self._extend_decoder(self._decoder, new_id, ch)
            except Exception as e:
                logger.warning("解码器扩容失败（词表仍登记）: %s", e)
        # 词汇-概念网络：新词进全局意识空间（P269 先验强 → 注册权重高）
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            reg = ConsciousnessRegistry.get_instance()
            if reg is not None and reg.ok:
                reg.register_concept_global(ch, prior_weight=self._prior_weight_of(ch))
        except Exception as e:
            logger.debug("概念注册失败(降级): %s", e)
        # [P269] 先验中心随习得增长（先验通道）；统计快/慢通道来源
        self._update_prior_centroid(ch)
        if self.prior_enabled:
            key = "prior_fast" if self._freq[ch] < self.growth_threshold else "freq_slow"
            self._prior_stats[key] = self._prior_stats.get(key, 0) + 1
        logger.info("习得新词: %r → id=%d（出现 %d 次）", ch, new_id, self._freq[ch])
        return new_id

    @torch.no_grad()
    def _extend_decoder(self, decoder: Any, new_id: int, ch: str = "") -> None:
        """解码器 embedding/lm_head 动态扩展（新行优先 Qwen 知识初始化，L8 回退均值）

        仅在 new_id 超出当前容量时扩容（初始容量内习得的词已有位置）；
        vocab_size 只在真实扩容时更新，保持与 embedding/lm_head 行数一致。
        """
        changed = False
        # 知识向量（新行初始化用；不可用 → None → 均值兜底）
        kv = self._knowledge_vec(ch) if ch else None
        # embedding 扩容
        emb = decoder.embedding
        if isinstance(emb, nn.Embedding) and new_id >= emb.num_embeddings:
            new_emb = nn.Embedding(new_id + 1, emb.embedding_dim)
            new_emb.weight.data[:emb.num_embeddings] = emb.weight.data
            if kv is not None:
                new_emb.weight.data[emb.num_embeddings:] = kv  # Qwen 知识初始化新行
            else:
                new_emb.weight.data[emb.num_embeddings:] = emb.weight.data.mean(
                    0, keepdim=True)
            decoder.embedding = new_emb
            changed = True
        # lm_head 扩容
        head = decoder.lm_head
        if isinstance(head, nn.Linear) and new_id >= head.out_features:
            new_head = nn.Linear(head.in_features, new_id + 1, bias=False)
            new_head.weight.data[:head.out_features] = head.weight.data
            if kv is not None:
                new_head.weight.data[head.out_features:] = kv  # 知识初始化（tied 近似）
            else:
                new_head.weight.data[head.out_features:] = head.weight.data.mean(
                    0, keepdim=True)
            decoder.lm_head = new_head
            changed = True
        if changed:
            decoder.vocab_size = new_id + 1

    # ── 遗忘曲线（可选）──

    def forget(self, idle_days: float = 90.0) -> List[str]:
        """长期未出现且低暴露的新词 → 遗忘登记（仅登记降权，不立即删除）

        L8：forget_enabled=false 时返回空列表（机制关闭）。
        """
        if not self.forget_enabled or not self.ok:
            return []
        now = time.time()
        to_forget = []
        for ch, ts in list(self._last_seen.items()):
            if ch in self._id_of and now - ts > idle_days * 86400:
                if self._freq.get(ch, 0) < self.growth_threshold * 2:
                    to_forget.append(ch)
        if to_forget:
            self._forgotten.extend(to_forget)
            logger.info("遗忘登记 %d 词（长期未出现且低频）", len(to_forget))
        return to_forget

    # ── 持久化 ──

    def save(self, path: Optional[str] = None) -> str:
        """词表持久化（next_id 递增，写入频率词表文件）"""
        out = path or self.vocab_file
        data = {
            "config": {"max_vocab": self.max_capacity, "embed_dim": 128,
                       "sort": "frequency+growth"},
            "tokens": self._tokens,
            "frequency": {str(self._id_of.get(ch, -1)): v
                          for ch, v in self._freq.items() if ch in self._id_of},
            "next_id": self._next_id,
            "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "special_tokens": ['<PAD>', '<UNK>', '<CLS>', '<SEP>', '<MASK>', '<SOS>', '<EOS>'],
        }
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        return out

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "VocabGrowth (Phase 9-词汇)",
            "ok": self.ok,
            "enabled": self.enabled,
            "failed_reason": self.failed_reason,
            "vocab_size": len(self._tokens),
            "initial_capacity": self.initial_capacity,
            "max_capacity": self.max_capacity,
            "growth_threshold": self.growth_threshold,
            "prior_acquire": {
                "enabled": self.prior_enabled,
                "mode": self.mode,
                "max_boost": self.prior_max_boost,
                "weight_gain": self.prior_weight_gain,
                "min_exposures": self.prior_min_exposures,
                "knowledge_available": self._knowledge is not None,
                "centroid_ready": self._prior_centroid is not None,
                "fast_slow": dict(self._prior_stats),
            },
            "learned_count": len(self._learned),
            "learned_recent": self._learned[-5:],
            "forgotten_count": len(self._forgotten),
            "candidates": dict(self._new_candidates.most_common(5)),
        }


__all__ = ["VocabGrowth"]
