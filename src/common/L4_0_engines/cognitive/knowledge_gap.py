# -*- coding: utf-8 -*-
"""
知识缺口检测（Phase 10-自主数据 P0-1 补丁模块）

用户核心洞察（2026-08-05）："他现在还不懂，所以说他没有需求，没有需求他就
不会去主动的学习……他自己获取数据，这是最主要的问题。"

本模块：把"什么不懂"量化为缺口得分（gap）——需求来源。
  - oov_ratio：输入文本词表外字符比例（不认识的字=直接缺口信号）
  - kg_coverage：文本概念在知识图谱的命中率（知道是什么但没联网知识=缺口）
  - gap = w1*(1-kg_coverage) + w2*oov_ratio（权重配置驱动）
  - 需求判定：gap > gap_threshold → 产生"好奇需求" + 缺口主题 + 学习主题
  - L8：KG 不可用→kg_coverage 中性 0.5（不算缺口也不压缺口）；词表不可用→
    oov 降级用简单字符集启发；全部不可用→gap=0 不产生需求不 crash
  - L13：激活报告（gap 轨迹/来源统计/需求次数）

复用优先：unified_vocab_freq.json（char→id，与训练脚本同源）；KG 查询接口。
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("KnowledgeGapDetector")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "knowledge_gap.yaml",
)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("knowledge_gap", required=False) \
        or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("knowledge_gap 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

# 词表外字符的简单启发判定（词表不可用时的降级）
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KNOWN_HEURISTIC = set(
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可"
    "主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电"
    "力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因"
    "由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又"
    "么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提"
    "直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图"
    "山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据"
    "处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联"
    "什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达"
    "走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记"
    "需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千"
    "周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率"
    "族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属"
    "圆包火住调满县局照参红细引听该铁价严龙飞"
)  # 高频字启发集（词表不可用降级用）


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("knowledge_gap", {}) or {})
    except Exception as e:
        logger.warning("知识缺口检测配置加载失败（用缺省）: %s", e)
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
        logger.warning("词表加载失败（降级启发判定）: %s", e)
        return None


class KnowledgeGapDetector(BaseSingleton):
    """知识缺口检测（单例）— "什么不懂"可量化 → 好奇需求来源"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.gap_threshold = float(cfg.get("gap_threshold", 0.35))
        self.w_kg = float(cfg.get("w_kg", 0.5))
        self.w_oov = float(cfg.get("w_oov", 0.5))
        self.max_theme_chars = int(cfg.get("max_theme_chars", 12))
        if not self.enabled:
            self.failed_reason = "knowledge_gap.enabled=false（L8 降级）"
            logger.warning("知识缺口检测未启用（配置关闭）")
            return
        self._char_to_id = _load_char_to_id()
        self._kg = None          # 知识图谱懒加载
        self._kg_entities: Optional[Set[str]] = None
        self._gap_trace: List[float] = []      # gap 得分轨迹（L13）
        self._stats: Dict[str, int] = {
            "evaluate": 0, "needs": 0, "kg_hits": 0, "kg_unavailable": 0,
        }
        self.ok = True
        logger.info("知识缺口检测激活: threshold=%.2f w_kg=%.2f w_oov=%.2f "
                    "词表=%s", self.gap_threshold, self.w_kg, self.w_oov,
                    "可用" if self._char_to_id else "不可用(启发降级)")

    # ── 内部：词表/启发判定 ──

    def _is_known(self, ch: str) -> bool:
        """字符是否"认识"（词表内；词表不可用→高频字启发集）"""
        if self._char_to_id is not None:
            return ch in self._char_to_id
        return ch in _KNOWN_HEURISTIC

    def _oov_chars(self, text: str) -> List[str]:
        """词表外字符列表（去重，含全角/中文；英文按词整体算熟）"""
        oov: List[str] = []
        seen: Set[str] = set()
        for ch in text:
            if ch.isspace() or ch.isascii():
                continue  # 空白/ASCII 不参与 oov 判定（英文词在 kg 维度体现）
            if ch not in seen:
                seen.add(ch)
                if not self._is_known(ch):
                    oov.append(ch)
        return oov

    # ── 内部：KG 覆盖（L8 懒加载） ──

    def _get_kg(self) -> Any:
        """知识图谱懒加载（L8：不可用→None 不 crash）"""
        if self._kg is not None:
            return self._kg
        try:
            from common.L4_1_models.cognitive.engine.graph import GraphEngine
            kg = GraphEngine.get_instance()
            if kg is not None:
                self._kg = kg
        except Exception as e:
            self._stats["kg_unavailable"] += 1
            logger.warning("知识图谱不可用（kg_coverage 中性 0.5）: %s",
                           str(e)[:80])
        return self._kg

    def _kg_entity_hit(self, chars: List[str]) -> float:
        """文本概念在 KG 实体集的命中率（L8 不可用→0.5 中性）"""
        kg = self._get_kg()
        if kg is None:
            return 0.5
        try:
            if self._kg_entities is None:
                ents: Set[str] = set()
                edges = kg.get_edges() or []
                for e in edges:
                    # GraphEdge 对象（.source/.target）或 tuple 兼容
                    if hasattr(e, "source"):
                        ents.add(str(e.source))
                        ents.add(str(e.target))
                    elif isinstance(e, (tuple, list)) and len(e) >= 2:
                        ents.add(str(e[0]))
                        ents.add(str(e[1]))
                self._kg_entities = ents
            if not chars:
                return 0.5
            hit = sum(1 for c in chars if c in self._kg_entities)
            self._stats["kg_hits"] += hit
            return hit / len(chars)
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["kg_unavailable"] += 1
            logger.warning("KG 查询失败（中性 0.5）: %s", str(e)[:80])
            return 0.5

    # ── 主入口 ──

    def evaluate(self, text: str) -> Dict[str, Any]:
        """评估文本知识缺口 → 缺口得分 + 需求判定 + 学习主题

        返回：{"ok", "gap", "oov_ratio", "kg_coverage", "needs",
               "theme", "learn_topics"}
        """
        if not self.ok or not text:
            return {"ok": False, "gap": 0.0, "needs": False,
                    "theme": "", "learn_topics": [], "reason": "未启用或空文本"}
        text = str(text)[:2000]
        self._stats["evaluate"] += 1
        oov = self._oov_chars(text)
        oov_ratio = len(oov) / max(1, len(set(text.replace(" ", ""))))
        kg_cov = self._kg_entity_hit(oov) if oov else 0.5
        gap = self.w_kg * (1.0 - kg_cov) + self.w_oov * oov_ratio
        gap = float(min(1.0, max(0.0, gap)))
        self._gap_trace.append(gap)
        if len(self._gap_trace) > 200:
            self._gap_trace = self._gap_trace[-200:]
        needs = gap >= self.gap_threshold
        theme = "".join(oov[:self.max_theme_chars]) if oov else ""
        learn_topics = [c for c in oov if not c.isspace()][:5]
        if needs:
            self._stats["needs"] += 1
        return {"ok": True, "gap": round(gap, 4),
                "oov_ratio": round(oov_ratio, 4),
                "kg_coverage": round(kg_cov, 4),
                "needs": needs, "theme": theme,
                "learn_topics": learn_topics,
                "oov_chars": oov[:10]}

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        recent = self._gap_trace[-10:] if self._gap_trace else []
        return {
            "module": "KnowledgeGapDetector (Phase 10-自主数据 P0-1)",
            "enabled": self.enabled,
            "ok": self.ok,
            "failed_reason": self.failed_reason,
            "gap_threshold": self.gap_threshold,
            "stats": dict(self._stats),
            "recent_gap": [round(x, 4) for x in recent],
        }


__all__ = ["KnowledgeGapDetector"]
