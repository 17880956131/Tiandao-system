# -*- coding: utf-8 -*-
"""
字形→词表指称配对采集（Phase 10-自主数据 P0-2 补丁模块）

用户问题（2026-08-05）："文字这个字形的问题——它识别这个字形和词表 Token
的对应，还是说怎么解决这个。"

现状：ocr_hud 已把"字形（画面文字）→文字（OCR 转译）"打通，但"文字→词表
token 的配对"从未沉淀为训练数据——指称链缺最后一环。

本模块：把 OCR 转译文本/联网检索文本 → 逐字符映射词表 id → 配对三元组
(text, char_ids, source) 落盘 jsonl（可审计）+ 作为 RealtimeTrainingData
第 4 源（glyph）——字形-语言指称的文本级代理配对数据。

  - 复用 unified_vocab_freq.json char→id（与训练脚本同源）
  - 词表外字符显式标注（oov_list）——"不认识的字"本身就是学习需求信号
  - L10：每配对带 _simulated（真实转译=True / mock=False）
  - L8：词表不可用/落盘失败→跳过不 crash
  - L13：激活报告（配对数/oov 统计/去重命中）
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("GlyphTokenPairCollector")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "glyph_token_pairs.yaml",
)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("glyph_token_pairs", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("glyph_token_pairs 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("glyph_token_pairs", {}) or {})
    except Exception as e:
        logger.warning("字形配对配置加载失败（用缺省）: %s", e)
    return {}


def _resolve_vocab_rel() -> str:
    """解析频率词表相对路径（P451 §15.9）：优先 language_vocab.yaml vocab.vocab_file
    + path_canon.canonicalize；失败兜底真实位置 data/datasets/text/vocab/（不再指 data/vocab）。"""
    rel = "data/datasets/text/vocab/unified_vocab_freq.json"
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _vf = ((load_yaml_config("language_vocab") or {}).get("vocab", {}) or {}).get("vocab_file")
        if _vf:
            rel = str(_vf)
    except Exception as e:
        logger.warning("_resolve_vocab_rel 执行失败: %s", e)
    try:
        from common.L5_0_core.path_canon import path_canon
        rel = path_canon.canonicalize(rel)
    except Exception as e:
        logger.warning("_resolve_vocab_rel 执行失败: %s", e)
    return rel


def _load_char_to_id() -> Optional[Dict[str, int]]:
    """加载统一频率词表 char→id（与训练脚本同源，L8 失败 None）"""
    try:
        path = os.path.join(_PROJECT_ROOT, _resolve_vocab_rel())
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            vocab_data = json.load(f)
        tokens = vocab_data.get("tokens", {}) or {}
        return {ch: int(tid) for tid, ch in tokens.items()}
    except Exception as e:
        logger.warning("词表加载失败（字形配对不可用）: %s", e)
        return None


class GlyphTokenPairCollector(BaseSingleton):
    """字形-词表指称配对采集（单例）— 转译文本 → (text, char_ids) 配对入库"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.max_text_len = int(cfg.get("max_text_len", 200))
        self.min_text_len = int(cfg.get("min_text_len", 2))
        self.pairs_path = os.path.join(
            _PROJECT_ROOT,
            str(cfg.get("pairs_path", "data/cache/glyph_pairs.jsonl")))
        self.unk_id = int(cfg.get("unk_id", 1))
        if not self.enabled:
            self.failed_reason = "glyph_token_pairs.enabled=false（L8 降级）"
            logger.warning("字形配对未启用（配置关闭）")
            return
        self._char_to_id = _load_char_to_id()
        if self._char_to_id is None:
            self.failed_reason = "词表不可用（L8 降级）"
            logger.warning("字形配对不可用（词表加载失败）")
            return
        self._seen: set = set()      # 去重（text 已配对集合）
        self._stats: Dict[str, int] = {
            "collected": 0, "dedup": 0, "oov_chars": 0, "skipped": 0,
        }
        os.makedirs(os.path.dirname(self.pairs_path), exist_ok=True)
        self.ok = True
        logger.info("字形配对采集激活: 落盘=%s", self.pairs_path)

    # ── 主入口 ──

    def collect(self, text: str, source: str,
                simulated: bool = False) -> Dict[str, Any]:
        """转译文本 → 配对入库（去重/限长/L8 落盘降级）

        返回：{"ok", "pair_id", "text_len", "oov", "dedup"}
        """
        if not self.ok or not text:
            return {"ok": False, "error": "未启用或空文本"}
        text = str(text).strip()[:self.max_text_len]
        if len(text) < self.min_text_len:
            self._stats["skipped"] += 1
            return {"ok": False, "skipped": True, "reason": "text_too_short"}
        key = text
        if key in self._seen:
            self._stats["dedup"] += 1
            return {"ok": True, "dedup": True, "pair_id": None}
        self._seen.add(key)
        char_ids: List[int] = []
        oov: List[str] = []
        for ch in text:
            tid = self._char_to_id.get(ch)
            if tid is None:
                tid = self.unk_id
                oov.append(ch)
            char_ids.append(tid)
        self._stats["oov_chars"] += len(set(oov))
        pair = {
            "text": text,
            "char_ids": char_ids,
            "oov": oov,
            "source": str(source),
            "_simulated": bool(simulated),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            with open(self.pairs_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            self._stats["collected"] += 1
            return {"ok": True, "pair_id": len(self._seen),
                    "text_len": len(text), "oov": list(dict.fromkeys(oov))}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("字形配对落盘失败（跳过）: %s", str(e)[:80])
            return {"ok": False, "error": str(e)[:80]}

    # ── 数据源接口（RealtimeTrainingData glyph 源消费方） ──

    def batch_texts(self, limit: int = 20) -> List[Dict[str, Any]]:
        """最近 limit 条配对（供训练数据源 glyph 源取数；L8 无文件→空）"""
        try:
            if not os.path.exists(self.pairs_path):
                return []
            items: List[Dict[str, Any]] = []
            with open(self.pairs_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        items.append(json.loads(line))
                    except Exception as e:  # noqa: BLE001 — 单行损坏跳过
                        logger.warning("batch_texts 执行失败: %s", e)
                        continue
            return items[-limit:]
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("字形配对读取失败（空）: %s", str(e)[:80])
            return []

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "GlyphTokenPairCollector (Phase 10-自主数据 P0-2)",
            "enabled": self.enabled,
            "ok": self.ok,
            "failed_reason": self.failed_reason,
            "pairs_path": self.pairs_path,
            "stats": dict(self._stats),
        }


__all__ = ["GlyphTokenPairCollector"]

