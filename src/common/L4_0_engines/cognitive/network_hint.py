# -*- coding: utf-8 -*-
"""
联网知识 HUD 转译通道 — 系统侧联网服务 → 语义提示注入（Phase 8-耦合-联网 补丁模块）

用户思想（2026-08-02）：
  联网模块归属——不嵌入全脑模型内部（认知主体保持纯净，模型吃语义化信息），
  放系统侧服务；联网结果经 HUD 转译注入感知（network_hint），
  随 hint_ratio 退火取消（婴儿期靠联网补充知识，成熟期模型从积累的数据
  自主产生知识——与 YOLO/STT 同一 HUD 哲学）。

设计（复用优先，禁止重造轮子）：
  1. 系统侧服务已存在：WebFetchGateway（全局限流/语义去重/缓存/每日流量
     预算/offline 剖面，configs/services/web_gateway.yaml 驱动）+ RealWebFetcher
     （DuckDuckGo/Wikipedia 多层回退）——本模块只做"查询→提示文本"转译
  2. 流量门控（L12 用户硬约束）：
     - enabled 开关 + hint_ratio > 0 才联网（HUD 退火到 0 = 脚手架取消）
     - 独立最小间隔节流（默认 60s 一次，避免每轮对话都触发）
     - gateway 全局限流/去重/预算兜底
  3. L8 优雅降级：gateway 不可用/离线剖面/异常 → None（感知路径不受影响）
  4. L13 激活报告：查询数/来源/缓存命中/流量剖面

接线（补丁方法论）：
  - perception_hud.py translate()：读 perception["_input_text"] → 本模块 → _hud["network_hint"]
  - e2e_language_bridge.py _hud_enhanced_semantic：hint_texts 加 "network_hint"
  - dynamic.py：_perception 里透传 _input_text
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from common.L1_0_definitions.brand import get_logger

logger = get_logger("network_hint")

# 网络 HUD 默认配置（与 perception_hud 常量风格一致，可被 yaml 剖面覆盖）
NETWORK_HINT_ENABLED = True       # 总开关
NETWORK_HINT_MIN_INTERVAL_S = 60  # 独立节流：两次联网查询最小间隔（秒）
NETWORK_HINT_MAX_TEXT = 240       # 注入提示文本最大长度（控制语义占用）


class NetworkHintChannel:
    """联网知识 HUD 转译通道 — 查询意图 → 联网检索 → 语义提示文本

    复用 WebFetchGateway（系统侧联网服务），不自行发起网络请求。
    """

    _instance: Optional["NetworkHintChannel"] = None

    def __init__(self) -> None:
        self._gateway: Any = None
        self._enabled = NETWORK_HINT_ENABLED
        self._last_query_at = 0.0
        self._query_count = 0
        self._cache_hits = 0
        self._activation: Dict[str, Any] = {"ok": False, "error": "未初始化"}
        self._init()

    @classmethod
    def get_instance(cls) -> "NetworkHintChannel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _init(self) -> None:
        """动态激活（L8）：WebFetchGateway 可用即激活，失败降级不 crash"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import (
                WebFetchGateway,
            )
            self._gateway = WebFetchGateway.get_instance()
            profile = self._gateway.get_active_profile()
            rate = self._gateway.get_statistics().get("rate_limit_per_min", 0)
            self._activation = {
                "ok": True, "error": None,
                "profile": profile, "rate_limit_per_min": rate,
                "enabled": self._enabled,
            }
            logger.info("联网知识 HUD 通道已激活（剖面=%s 限流=%d/min）",
                        profile, rate)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._gateway = None
            self._activation = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
                "enabled": self._enabled,
            }
            logger.warning("联网知识 HUD 通道激活失败(降级无网络提示): %s", e)

    # ── 查询意图 → 联网检索 → 提示文本 ──

    def query(self, query_text: Optional[str], hint_ratio: float = 1.0) -> Optional[str]:
        """按查询意图联网检索，返回语义提示文本（None = 不触发/无结果）

        Args:
            query_text: 查询意图（通常来自用户输入文本）
            hint_ratio: 当前 HUD 提示强度（退火到 0 → 不再联网）

        Returns:
            "联网检索：{summary|snippet}…" 或 None
        """
        if not self._enabled or self._gateway is None:
            return None
        q = str(query_text or "").strip()
        if not q:
            return None
        if hint_ratio <= 0:
            return None  # HUD 已退火取消 → 联网脚手架拆除
        now = time.time()
        if now - self._last_query_at < NETWORK_HINT_MIN_INTERVAL_S:
            return None  # 独立节流：避免每轮对话都触发联网
        try:
            result = self._gateway.fetch(q)
            self._last_query_at = now
            self._query_count += 1
            if result.get("from_cache") or result.get("from_dedup"):
                self._cache_hits += 1
            # 后端降级/空结果（offline/none/rate_limited/budget_exceeded）：
            # 返回的是提示语而非知识，不注入（避免误导模型）
            src = str(result.get("source", "") or "")
            if src in ("none", "offline", "rate_limited",
                       "budget_exceeded", "no_backend", "unknown"):
                return None
            summary = str(result.get("summary", "") or "").strip()
            # 防御性过滤：降级提示语关键词不算知识
            for marker in ("未检索到相关信息", "暂不可用",
                           "建议手动提供", "查询频率限制"):
                if marker in summary:
                    return None
            snippets = result.get("snippets") or []
            if summary:
                text = summary
            elif snippets:
                text = "；".join(str(s) for s in snippets[:2])
            else:
                return None
            return ("联网检索：" + text[:NETWORK_HINT_MAX_TEXT])
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("联网知识检索失败(降级): %s", str(e)[:80])
            return None

    # ── 运行时可配（不硬编码） ──

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self._activation["enabled"] = self._enabled

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        stats = {}
        if self._gateway is not None:
            try:
                stats = self._gateway.get_statistics()
            except Exception as e:
                logger.warning("get_activation_report 执行失败: %s", e)
        return {
            "module": "NetworkHintChannel (Phase 8-耦合-联网-HUD 转译注入)",
            "activation": self._activation,
            "query_count": self._query_count,
            "cache_hits": self._cache_hits,
            "min_interval_s": NETWORK_HINT_MIN_INTERVAL_S,
            "gateway": {
                "total_requests": stats.get("total_requests", 0),
                "cache_hit_rate": stats.get("cache_hit_rate", 0.0),
                "daily_budget_usage_pct": stats.get("daily_budget_usage_pct", 0.0),
                "rate_limited_count": stats.get("rate_limited_count", 0),
                "budget_exceeded_count": stats.get("budget_exceeded_count", 0),
            },
        }


__all__ = ["NetworkHintChannel", "NETWORK_HINT_ENABLED"]
