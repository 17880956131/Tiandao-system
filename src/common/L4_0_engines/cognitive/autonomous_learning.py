# -*- coding: utf-8 -*-
"""
自主学习通道（Phase 10-自主数据 P0-3 补丁模块）

用户核心诉求（2026-08-05）："他自己获取数据，这是最主要的问题。"

死循环断点③：意识态自主决策白名单只有 probe/look，模型清醒稳定也不会自发
"查资料"→ 联网通道（network_hint）只有用户输入意图才触发 → 数据来源断在
自主性。

本模块：把"缺口检测 → 自发学习 → 数据沉淀"接成闭环，作为意识态白名单新
动作 learn 的执行体：
  - 缺口检测（复用 KnowledgeGapDetector P0-1）
  - 联网查概念（复用 NetworkHintChannel——自带 60s 节流 + gateway 全局限流/
    缓存/预算，缺口触发 + 流量门控 = L12 合规，非自由联网）
  - 看屏读文字（复用 VirtualScreenReaderHud.read_if_requested + OcrChannel.ocr）
  - 字形-词表配对采集（复用 GlyphTokenPairCollector P0-2 → 进训练数据源）
  - 学习后缺口再评估（gap_after ≤ gap_before = 学习有效性）
  - L8：任一复用源失败→跳过该源；全失败→返回失败不 crash
  - L13：激活报告（学习次数/通道统计/流量剖面）

补丁方法论：逻辑全在本模块；consciousness_decision 仅白名单+分派 ≤5 行接线。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("AutonomousLearner")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "autonomous_learning.yaml",
)

# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("autonomous_learning", required=False) \
        or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("autonomous_learning 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("autonomous_learning", {}) or {})
    except Exception as e:
        logger.warning("自主学习通道配置加载失败（用缺省）: %s", e)
    return {}


class AutonomousLearner(BaseSingleton):
    """自主学习通道（单例）— 缺口 → 自发查资料 → 配对沉淀 → 评估"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.min_interval_s = float(cfg.get("min_interval_s", 120))
        self.use_network = bool(cfg.get("use_network", True))
        self.use_screen = bool(cfg.get("use_screen", True))
        self.collect_pairs = bool(cfg.get("collect_pairs", True))
        if not self.enabled:
            self.failed_reason = "autonomous_learning.enabled=false（L8 降级）"
            logger.warning("自主学习通道未启用（配置关闭）")
            return
        self._gap = None       # KnowledgeGapDetector 懒加载
        self._pairs = None     # GlyphTokenPairCollector 懒加载
        self._network = None   # NetworkHintChannel 懒加载
        self._vs = None        # VirtualScreenReaderHud 懒加载
        self._ocr = None       # OcrChannel 懒加载
        self._last_learn_at = 0.0
        self._learn_log: List[Dict[str, Any]] = []
        self._stats: Dict[str, int] = {
            "learn": 0, "network": 0, "screen": 0, "pairs": 0,
            "no_gap": 0, "throttled": 0, "degraded": 0,
        }
        self.ok = True
        logger.info("自主学习通道激活: 联网=%s 看屏=%s 配对=%s 间隔=%.0fs",
                    self.use_network, self.use_screen, self.collect_pairs,
                    self.min_interval_s)

    # ── 复用源懒加载（L8：不可用→None） ──

    def _get_gap(self) -> Any:
        if self._gap is None:
            try:
                from common.L4_0_engines.cognitive.knowledge_gap import (
                    KnowledgeGapDetector,
                )
                self._gap = KnowledgeGapDetector.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("缺口检测不可用（跳过学习）: %s", str(e)[:80])
        return self._gap

    def _get_pairs(self) -> Any:
        if self._pairs is None:
            try:
                from common.L4_0_engines.cognitive.glyph_token_pairs import (
                    GlyphTokenPairCollector,
                )
                self._pairs = GlyphTokenPairCollector.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("字形配对不可用（跳过沉淀）: %s", str(e)[:80])
        return self._pairs

    def _get_network(self) -> Any:
        if self._network is None:
            try:
                from common.L4_0_engines.cognitive.network_hint import (
                    NetworkHintChannel,
                )
                self._network = NetworkHintChannel.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("联网通道不可用（跳过联网）: %s", str(e)[:80])
        return self._network

    def _get_vs(self) -> Any:
        if self._vs is None:
            try:
                from common.L4_0_engines.cognitive.virtual_screen_hud import (
                    VirtualScreenReaderHud,
                )
                self._vs = VirtualScreenReaderHud.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("虚拟屏不可用（跳过看屏）: %s", str(e)[:80])
        return self._vs

    def _get_ocr(self) -> Any:
        if self._ocr is None:
            try:
                from common.L4_0_engines.cognitive.ocr_hud import OcrChannel
                self._ocr = OcrChannel.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("OCR 不可用（跳过读字）: %s", str(e)[:80])
        return self._ocr

    # ── 学习通道 ──

    def _learn_network(self, topics: List[str]) -> Optional[str]:
        """联网查概念（L12：network_hint 自带节流+网关流量门控）"""
        if not self.use_network:
            return None
        net = self._get_network()
        if net is None or not topics:
            return None
        topic = topics[0]
        try:
            text = net.query(topic)
            if text:
                self._stats["network"] += 1
                return text
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.warning("联网学习失败(降级): %s", str(e)[:80])
        return None

    def _learn_screen(self, perception: Optional[Dict[str, Any]]) -> Optional[str]:
        """看屏读文字（虚拟屏抓帧 → OCR 转译）"""
        if not self.use_screen:
            return None
        vs = self._get_vs()
        ocr = self._get_ocr()
        if vs is None or ocr is None or not isinstance(perception, dict):
            return None
        try:
            perception["_read_request"] = {"source": "consciousness_spontaneous"}
            meta = vs.read_if_requested(perception)
            frame = perception.get("vision")
            if frame is None and isinstance(meta, dict):
                frame = meta.get("vision")
            if frame is None:
                return None
            text = ocr.ocr(frame)
            if text:
                self._stats["screen"] += 1
                return text
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.warning("看屏读字失败(降级): %s", str(e)[:80])
        return None

    def _collect(self, text: str, source: str) -> Dict[str, Any]:
        """字形-词表配对沉淀（进训练数据源 glyph 源）"""
        if not self.collect_pairs:
            return {"ok": False, "skipped": "collect_pairs=false"}
        pairs = self._get_pairs()
        if pairs is None:
            return {"ok": False, "skipped": "pairs_unavailable"}
        try:
            r = pairs.collect(text, source=source, simulated=False)
            if r.get("ok"):
                self._stats["pairs"] += 1
            return r
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("字形配对失败(降级): %s", str(e)[:80])
            return {"ok": False, "error": str(e)[:80]}

    # ── 主入口 ──

    def learn(self, perception: Optional[Dict[str, Any]] = None,
              text_context: Optional[str] = None) -> Dict[str, Any]:
        """自主学习闭环：缺口 → 查资料 → 配对沉淀 → 评估

        返回：{"mode", "gap_before", "gap_after", "learned_text", "sources",
               "pair", "flow_ok"}
        - mode: no_gap / throttled / degraded（全源不可用）/ learned
        """
        if not self.ok:
            return {"mode": "off", "flow_ok": False}
        now = time.time()
        if now - self._last_learn_at < self.min_interval_s:
            self._stats["throttled"] += 1
            return {"mode": "throttled", "flow_ok": False}
        gap = self._get_gap()
        if gap is None:
            self._stats["degraded"] += 1
            return {"mode": "degraded", "reason": "gap_unavailable",
                    "flow_ok": False}
        ctx = text_context or ""
        if isinstance(perception, dict):
            ctx = ctx or perception.get("_input_text", "")
        eval_before = gap.evaluate(ctx)
        if not eval_before.get("needs", False):
            self._stats["no_gap"] += 1
            return {"mode": "no_gap", "gap_before": eval_before.get("gap", 0.0),
                    "flow_ok": False}
        # 学习执行（多通道，任一成功即可）
        self._last_learn_at = now
        self._stats["learn"] += 1
        topics = eval_before.get("learn_topics", [])
        learned_text: Optional[str] = None
        sources: List[str] = []
        if topics:
            learned_text = self._learn_network(topics)
            if learned_text:
                sources.append("network")
        if learned_text is None:
            learned_text = self._learn_screen(perception)
            if learned_text:
                sources.append("screen")
        pair_result: Dict[str, Any] = {}
        if learned_text:
            pair_result = self._collect(
                learned_text, source="autonomous_learning")
            # 无感知文本时用缺口主题沉淀（让"不懂的字"也进训练源）
            if not pair_result.get("ok") and topics:
                pair_result = self._collect(
                    "".join(topics), source="autonomous_learning_theme")
        eval_after = gap.evaluate(learned_text or "".join(topics or []))
        entry = {"time": time.strftime("%H:%M:%S"),
                 "gap_before": eval_before.get("gap"),
                 "gap_after": eval_after.get("gap"),
                 "sources": sources,
                 "theme": eval_before.get("theme"),
                 "learned_head": (learned_text or "")[:60]}
        self._learn_log.append(entry)
        if len(self._learn_log) > 100:
            self._learn_log = self._learn_log[-100:]
        return {"mode": "learned",
                "gap_before": eval_before.get("gap"),
                "gap_after": eval_after.get("gap"),
                "learned_text": learned_text,
                "sources": sources,
                "pair": pair_result,
                "flow_ok": bool(learned_text)}

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "AutonomousLearner (Phase 10-自主数据 P0-3)",
            "enabled": self.enabled,
            "ok": self.ok,
            "failed_reason": self.failed_reason,
            "min_interval_s": self.min_interval_s,
            "stats": dict(self._stats),
            "recent": self._learn_log[-5:],
        }


__all__ = ["AutonomousLearner"]
