# -*- coding: utf-8 -*-
"""补丁33 — 词表自适应内建统一训练引擎

背景：VocabGrowth 机制（补丁9-词汇）已存在但只在临时训练脚本手写接线；
统一训练引擎（WholeBrainTrainingEngine）无词表自适应 → 训练用静态词表，
新语料（firefly 64 万句）的词表外字符全 UNK，词表永远不自动增长。

本钩子把"扫描→习得→加载"内建为统一训练引擎的固定环节（配置驱动，零手动接线）：
  - tokenize(text)：静态词表（unified_vocab_freq.json 缓存）+ VocabGrowth 动态词表
    自动查询（新习得字立即可用），超容量截断
  - observe(text)：每步观察词表外字符（新词候选计数）
  - maybe_learn(core)：每 learn_interval 步习得（解码器扩容+意识空间注册+词表落盘）
配置：unified_training.yaml vocab_growth 段（enabled/seq_len/learn_interval）
硬约束：L8 任一环节失败 → 回退静态词表 UNK 不 crash；复用 VocabGrowth 不重造。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

_logger = logging.getLogger("VocabGrowthHook")

# 静态词表相对路径兜底（项目根下）。
# [P451 §15.2 修复] 旧值 data/vocab/unified_vocab_freq.json 为错配：该目录只有 qwen_bpe/，
# 真实频率词表在 data/datasets/text/vocab/。真实路径统一从 language_vocab.yaml 的
# vocab.vocab_file 读取（与 VocabGrowth 同源，P96 训练/推理词表一致），见 _resolve_static_vocab_rel。
_DEFAULT_STATIC_VOCAB_REL = "data/datasets/text/vocab/unified_vocab_freq.json"
# 本文件 src/common/L4_0_engines/training/whole_brain/ → 项目根 5 级
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


class VocabGrowthHook:
    """统一词表自适应钩子（单例）"""

    _instance: Optional["VocabGrowthHook"] = None

    @classmethod
    def get_instance(cls) -> "VocabGrowthHook":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._growth = None
        self._bpe = None                 # [补丁40] QwenBPE 实例（qwen_bpe 模式）
        self._bpe_mode = False           # [补丁40] BPE 大词表模式标记
        self._char_to_id: Dict[str, int] = {}
        self._seq_len = 32
        self._vocab_cap = 2048
        self._learn_interval = 50
        self._enabled = True
        self._stats = {"observe": 0, "learn": 0, "learned_total": 0,
                       "tokenize": 0, "degraded": 0}
        self._init()

    def _init(self) -> None:
        try:
            from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
            self._vocab_cap = get_vocab_capacity()
        except Exception as e:
            _logger.warning("_init 执行失败: %s", e)
        # 配置驱动：unified_training.yaml vocab_growth 段（enabled/seq_len/learn_interval）
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _c = load_yaml_config("unified_training") or {}
            _vg = _c.get("vocab_growth") or {}
            if isinstance(_vg, dict):
                self.configure(seq_len=_vg.get("seq_len"),
                               learn_interval=_vg.get("learn_interval"),
                               enabled=_vg.get("enabled"))
        except Exception as e:  # noqa: BLE001 — 缺省合理默认
            _logger.warning("_init 执行失败: %s", e)
        try:
            from common.L4_1_models.matrix.vocab_growth import VocabGrowth
            self._growth = VocabGrowth.get_instance()
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("VocabGrowth 不可用（静态词表回退）: %s", e)
            self._growth = None
        try:
            static_vocab_rel = self._resolve_static_vocab_rel()
            with open(os.path.join(_ROOT, static_vocab_rel), "r", encoding="utf-8") as f:
                _vd = json.load(f)
            self._char_to_id = {ch: int(tid) for tid, ch in
                                _vd.get("tokens", {}).items()}
            _logger.info("静态词表缓存: %d 字符 (%s)", len(self._char_to_id), static_vocab_rel)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("静态词表加载失败（UNK 兜底）: %s", e)
        # [补丁40] BPE 大词表模式：language_vocab.yaml vocab.mode=qwen_bpe 时，
        # tokenize 委托 QwenBPE（字节级无 OOV），字符级习得停用（BPE 词表完整）。
        try:
            import yaml as _yaml
            # [P327] 词表配置默认路径（已迁入 model/ 子目录）；优先走路由
            _lvc_path = os.path.join(_ROOT, "configs", "model", "language_vocab.yaml")
            try:
                from common.L3_0_base.config.config_router import (
                    get_config_path as _get_cfg)
                _lvc_path = _get_cfg("language_vocab", required=False) or _lvc_path
            except Exception as e:  # noqa: BLE001 — L8 路由不可用保留默认
                _logger.debug("_init 执行失败: %s", e)
            if os.path.exists(_lvc_path):
                with open(_lvc_path, "r", encoding="utf-8") as _f:
                    _lvc = _yaml.safe_load(_f) or {}
                _vcfg = _lvc.get("vocab") or {}
                if str(_vcfg.get("mode", "char")).lower() == "qwen_bpe":
                    from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
                    _bpe = QwenBPE.resolve(
                        tokenizer_json=os.path.join(
                            _ROOT, str(_vcfg.get("qwen_tokenizer_json", ""))),
                        cache_dir=os.path.join(
                            _ROOT, str(_vcfg.get("qwen_cache_dir", ""))))
                    if _bpe is not None:
                        self._bpe = _bpe
                        self._bpe_mode = True
                        self._growth = None  # BPE 无 OOV，字符级习得停用
                        self._vocab_cap = _bpe.vocab_size
                        _logger.info("BPE 大词表模式激活: vocab=%d", _bpe.vocab_size)
        except Exception as e:  # noqa: BLE001 — L8 回退字符级
            _logger.warning("BPE 大词表模式初始化降级（字符级回退）: %s", e)

    @staticmethod
    def _resolve_static_vocab_rel() -> str:
        """解析静态频率词表相对路径（P451 §15.2 修复，P363/P382/P96）。

        优先走 config_router 读 language_vocab.yaml 的 vocab.vocab_file（与
        VocabGrowth._load_config 同源，保证训练/推理词表一致），再经
        path_canon.canonicalize() 规范化；配置缺失/路由失败 → 兜底真实位置
        data/datasets/text/vocab/unified_vocab_freq.json（不再指向错配的 data/vocab）。
        """
        rel = _DEFAULT_STATIC_VOCAB_REL
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lv = load_yaml_config("language_vocab") or {}
            _vf = (_lv.get("vocab") or {}).get("vocab_file")
            if _vf:
                rel = str(_vf)
        except Exception as e:  # noqa: BLE001 — 路由不可用走兜底
            _logger.debug("_resolve_static_vocab_rel 执行失败: %s", e)
        try:
            from common.L5_0_core.path_canon import path_canon
            rel = path_canon.canonicalize(rel)
        except Exception as e:  # noqa: BLE001 — path_canon 不可用保留原串
            _logger.warning("_resolve_static_vocab_rel 执行失败: %s", e)
        return rel

    # ── 配置（unified_training.yaml vocab_growth 段） ──

    def configure(self, seq_len: Optional[int] = None,
                  learn_interval: Optional[int] = None,
                  enabled: Optional[bool] = None) -> None:
        if seq_len is not None:
            self._seq_len = max(4, int(seq_len))
        if learn_interval is not None:
            self._learn_interval = max(1, int(learn_interval))
        if enabled is not None:
            self._enabled = bool(enabled)

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def ok(self) -> bool:
        return bool(self._char_to_id)

    # ── 核心：扫描 → 习得 → 加载 ──

    def tokenize(self, text: str) -> List[int]:
        """训练 tokenize（[补丁40] BPE 模式委托 QwenBPE；字符级为回退路径）

        qwen_bpe 模式：字节级 BPE 子词 → 无 OOV（覆盖率 1.0），序列
        [SOS=5] + bpe_ids + [EOS=6]，PAD=0 补齐到 seq_len。
        字符级（回退）：静态词表 + VocabGrowth 动态词表自动查询（超容量 UNK）。
        """
        self._stats["tokenize"] += 1
        if self._bpe_mode and self._bpe is not None:
            return self._tokenize_bpe(text)
        SOS, EOS, PAD, UNK = 5, 6, 0, 1
        sl = self._seq_len
        ids = [SOS]
        for ch in (text or "")[: sl - 2]:
            tid = self._char_to_id.get(ch, UNK)
            if tid == UNK and self._growth is not None:
                try:
                    tid = self._growth._id_of.get(ch, UNK)
                except Exception as e:
                    _logger.warning("tokenize 执行失败: %s", e)
            if tid >= self._vocab_cap:
                tid = UNK
            ids.append(tid)
        ids.append(EOS)
        ids = ids[:sl]
        ids += [PAD] * (sl - len(ids))
        return ids

    def _tokenize_bpe(self, text: str) -> List[int]:
        """[补丁40] BPE 子词 tokenize：SOS + encode + EOS + PAD（L8 异常 → 仅 SOS/EOS）"""
        SOS, EOS, PAD = 5, 6, 0
        sl = self._seq_len
        ids: List[int] = []
        try:
            ids = self._bpe.encode(text or "", max_len=sl - 2)
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            _logger.warning("BPE 编码降级（空序列）: %s", e)
        seq = [SOS] + ids + [EOS]
        seq = seq[:sl]
        seq += [PAD] * (sl - len(seq))
        return seq

    def observe(self, text: str) -> None:
        """每步观察词表外字符（新词候选计数）"""
        if not self._enabled or self._growth is None or not text:
            return
        try:
            self._growth.observe(text)
            self._stats["observe"] += 1
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            _logger.warning("词表观察降级: %s", e)

    def maybe_learn(self, core: Any) -> List[int]:
        """习得阈值达标新词：解码器扩容+意识空间注册+词表落盘（复用 VocabGrowth）

        core 可为统一引擎核心对象（含 .concept_decoder）或直接解码器（兼容两种调用）。
        """
        if not self._enabled or self._growth is None:
            return []
        try:
            dec = getattr(core, "concept_decoder", None)
            if dec is None and hasattr(core, "embedding"):
                dec = core  # 直接传解码器
            new = self._growth.maybe_learn(dec)
            if new:
                self._stats["learn"] += 1
                self._stats["learned_total"] += len(new)
                _logger.info("词表习得 %d 个新词 → 总词表 %d",
                             len(new), len(self._growth._tokens))
            return new or []
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            _logger.warning("词表习得降级: %s", e)
            return []

    def step(self, text: str, core: Any, global_step: int) -> List[int]:
        """统一入口：观察 + 定时习得（供训练引擎每步调用）

        Returns:
            本步习得的新词 id 列表；未到习得边界或无新词 → 空列表。
            [P893-9] 原实现返回 None，调用方无法得知「是否扩容了 decoder」，
            从而无法在扩容后重建优化器 → 新 embedding 行永远拿不到梯度。
        """
        self.observe(text)
        if self._learn_interval > 0 and global_step % self._learn_interval == 0:
            return self.maybe_learn(core) or []
        return []

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)


__all__ = ["VocabGrowthHook"]
