# -*- coding: utf-8 -*-
"""模型扫描器 — 扫描 ollama 库模型名单 + 按偏好自动分配

定位（2026-08-21 专项修复《模型扫描分配与硬编码指向消除》）：
  模型指向（reasoner.yaml / model_endpoints.yaml 写死的 model 字符串）是"配置时事实"，
  ollama 库（pull/rm 动态变化）是"运行时事实"——两者脱节 → 硬编码断联类问题
  （granite4.1:8b 已删 → /api/chat 404 → Agent 工具调用恒 0 的根因）。

  本模块把模型指向改为「扫描器名单驱动 + 偏好分配」：
    - scan()：GET {root}/api/tags 实时扫描 ollama 库 → 模型名单（运行时事实）
    - resolve_auto()：按 prefer 偏好列表从名单自动分配实际模型（配置只声明偏好，不写死模型）
    - L8：扫描失败 → None + warning，消费方走原降级链，不 crash
    - L12：仅访问本地 ollama（零流量）

设计：
  - OllamaModelScanner 单例（BaseSingleton）
  - 分配规则（确定性）：
      1) prefer 列表按序匹配（模型名以 prefer 项为前缀或包含，不区分大小写），命中最先者
      2) 无 prefer / 未命中 → 名称排序后取第一个（排除 exclude）
      3) 扫描失败（ollama 离线等）→ None

配置：无独立 yaml（base_url 由消费方传入；prefer 由消费方配置声明）
"""
from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("OllamaModelScanner")


def _fetch_tags(base_url: str, timeout: float = 5.0) -> List[Dict[str, Any]]:
    """GET {root}/api/tags → 模型列表。失败抛异常（由调用方 L8 降级）。"""
    root = (base_url or "").rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    req = urllib.request.Request(root.rstrip("/") + "/api/tags")
    # 禁用代理：TRAE/waitress 环境下 urllib 访问 localhost 会误走代理超时
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return list(data.get("models", []) or [])


def _match_prefer(name: str, prefer: List[str]) -> bool:
    """偏好匹配：模型名以 prefer 项为前缀或包含（不区分大小写）"""
    low = name.lower()
    for p in prefer or []:
        p = str(p or "").strip().lower()
        if not p:
            continue
        if low.startswith(p) or p in low:
            return True
    return False


class OllamaModelScanner(BaseSingleton):
    """Ollama 模型扫描器（单例）— 名单驱动 + 偏好自动分配"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.last_scan: Dict[str, List[Dict[str, Any]]] = {}
        self.last_scan_ok: Dict[str, bool] = {}
        self.last_scan_error: Dict[str, str] = {}

    # ── 扫描 ──

    def scan(self, base_url: str, force: bool = False) -> List[Dict[str, Any]]:
        """实时扫描 ollama 库 → 模型列表 [{name,size,details}]。L8：失败 → [] + warning。"""
        key = (base_url or "").rstrip("/")
        if not force and key in self.last_scan:
            return list(self.last_scan[key])
        try:
            models = _fetch_tags(key)
            self.last_scan[key] = list(models)
            self.last_scan_ok[key] = True
            self.last_scan_error.pop(key, None)
            logger.info("Ollama 模型扫描 [%s] 共 %d 个: %s",
                        key, len(models), [m.get("name") for m in models])
            return list(models)
        except Exception as e:
            self.last_scan_ok[key] = False
            self.last_scan_error[key] = str(e)[:120]
            # [P524-降噪] 失败也缓存空名单：否则每次调用都重试连接 +
            # 重复打 WARNING（启动期同一 base_url 被多个调用方扫描多次，
            # 实际 6 条失败日志全是一个 Ollama 未运行）。失败即确定性状态，
            # 只有 force=True 才重试。
            self.last_scan[key] = []
            logger.warning("Ollama 模型扫描失败 [%s]: %s", key, str(e)[:120])
            return list(self.last_scan.get(key, []))

    def names(self, base_url: str) -> List[str]:
        """模型名称名单（只读，供审计/面板/分配）"""
        return [str(m.get("name", "")) for m in self.scan(base_url) if m.get("name")]

    # ── 自动分配 ──

    def resolve_auto(self, base_url: str, prefer: Optional[List[str]] = None,
                     exclude: Optional[List[str]] = None) -> Optional[str]:
        """从扫描名单自动分配实际模型（确定性规则）。

        Args:
            base_url: ollama 根地址或 OpenAI 兼容 /v1 地址（自动还原）
            prefer: 偏好列表（按序匹配前缀/包含）；空则取排序后第一个
            exclude: 排除项（名称前缀，如 "embedding"）

        Returns:
            分配到的模型名；扫描失败/名单为空 → None（L8，调用方降级）
        """
        names = self.names(base_url)
        excl = [str(x or "").strip().lower() for x in (exclude or []) if x]
        if excl:
            names = [n for n in names if not any(n.lower().startswith(e) for e in excl)]
        if not names:
            logger.warning("模型自动分配无可用模型（base_url=%s 名单为空）", base_url)
            return None
        if prefer:
            for n in sorted(names):
                if _match_prefer(n, prefer):
                    logger.info("模型自动分配（偏好命中）: %s", n)
                    return n
        # 无偏好/未命中 → 名称排序取第一个
        chosen = sorted(names)[0]
        logger.info("模型自动分配（默认取第一个）: %s", chosen)
        return chosen

    # ── L13 激活报告 ──

    def get_activation_report(self, base_url: str = "") -> Dict[str, Any]:
        keys = list(self.last_scan.keys())
        key = (base_url or "").rstrip("/") or (keys[0] if keys else "")
        ok = bool(key) and self.last_scan_ok.get(key, False)
        return {
            "module": "OllamaModelScanner (模型扫描器)",
            "ok": ok,
            "base_url": key,
            "models": [str(m.get("name", "")) for m in self.last_scan.get(key, [])],
            "error": self.last_scan_error.get(key, ""),
        }


__all__ = ["OllamaModelScanner"]
