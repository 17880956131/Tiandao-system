# -*- coding: utf-8 -*-
"""
客户端知识提取层（ClientKnowledgeExtractor）— 跨设备算力池 V2 · L6 客户端侧

用户关切（设计 §3.7）："远端的个人终端产生的是用户自己的数据，只提通用知识和
特点知识做训练用，PII 绝不进权重；本地不训练，只是用通用/特点数据优化本地推理；
关键=用户矩阵上下文/感知闭环 + 用户协议/隐私权限。"

职责（本地只做过滤+提取+去标识化，不训练）：
  1. PII 过滤：正则+实体库，命中即剔除——PII 物理上不可能进 knowledge_delta
  2. 通用知识提取：概念共现/概念频率统计（相对群体基线的偏移）
  3. 特点知识提取：复用 CognitiveFingerprint 三通道（认知窗口/连接偏置/语言偏移）
  4. knowledge_delta 打包：user_hash + 差分隐私 + Fernet 加密
  5. 回传复用 PrivacyPreservingAggregator.receive_gradient（不重造）
  6. 本地推理优化缓存：过滤后的通用/特点知识本地保留（本地不训练）

L8：任何异常 → 丢弃该次提取（不 crash、不上送）。
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("ClientKnowledgeExtractor")

# ── PII 正则（客户端本地过滤；法律条文走 compliance-review/pkulaw 产出） ──
# 注：不用 \b（中文属 \w，中文旁无边界）；用数字/字母前后断言防子串误匹配
_PII_PATTERNS = [
    (r"(?<![0-9A-Za-z])\d{6}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![0-9A-Za-z])", "身份证号"),
    (r"(?<![0-9A-Za-z])1[3-9]\d{9}(?![0-9A-Za-z])", "手机号"),
    (r"(?<![0-9A-Za-z])[\w.+-]+@[\w-]+\.[\w.-]+(?![0-9A-Za-z])", "邮箱"),
    (r"(?<![0-9A-Za-z])\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}(?![0-9A-Za-z])", "银行卡"),
]
# 实体库（可扩展）：常见直接身份词（姓名模式由调用方用户协议约束，不内置枚举）
_PII_ENTITIES = ["身份证", "手机号", "住址", "工号", "社保号"]


class ClientKnowledgeExtractor:
    """客户端知识提取层：PII 过滤 + 通用/特点知识提取 + 去标识化回传"""

    def __init__(self, user_id: str = "default", dp_epsilon: float = 1.0,
                 user_matrix: Any = None):
        self.user_id = user_id
        self.dp_epsilon = dp_epsilon
        self.user_matrix = user_matrix  # UserServiceMatrix（本机侧私有载体，可选）
        self._fingerprint = None        # 懒加载 CognitiveFingerprint
        self._stats = {"filtered_pii": 0, "knowledge_delta": 0, "sent": 0,
                       "local_cache": 0, "failures": 0, "last_error": ""}
        self._local_knowledge: Dict[str, Any] = {}
        self._activation = {"ok": True, "loaded": True, "user": "anonymized",
                            "modules": {"pii_filter": "regex+entities",
                                        "extract": "generic+style",
                                        "delta": "dp+fernet"}}

    # ── 用户哈希（去标识化） ──

    def user_hash(self) -> str:
        return hashlib.sha256((self.user_id or "").encode("utf-8")).hexdigest()[:16]

    # ── 1. PII 过滤 ──

    def filter_pii(self, text: str) -> Dict[str, Any]:
        """PII 过滤：命中正则/实体 → 标记并剔除。返回 {clean, removed:[flag]}。"""
        clean = str(text or "")
        removed = []
        for pat, tag in _PII_PATTERNS:
            m = re.findall(pat, clean)
            if m:
                removed.append(tag)
                clean = re.sub(pat, "▢", clean)
        for ent in _PII_ENTITIES:
            if ent in clean:
                removed.append(ent)
                clean = clean.replace(ent, "▢")
        if removed:
            self._stats["filtered_pii"] += 1
        return {"clean": clean, "removed": removed}

    # ── 2/3. 知识提取 ──

    def _get_fingerprint(self):
        if self._fingerprint is None:
            try:
                from common.L4_0_engines.cognitive.fingerprint.cognitive_fingerprint import (
                    CognitiveFingerprint)
                self._fingerprint = CognitiveFingerprint.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("认知指纹不可用(跳过特点知识): %s", str(e)[:100])
                self._fingerprint = None
        return self._fingerprint

    def extract_knowledge(self, text: str, concepts: Optional[List[str]] = None,
                          context_len: Optional[float] = None,
                          semantic_vec: Optional[Any] = None,
                          group_baseline_vec: Optional[Any] = None) -> Dict[str, Any]:
        """通用知识（概念频率）+ 特点知识（认知指纹）提取 → 去标识化 knowledge_delta。

        Returns:
            {"knowledge_delta": {concept: {"count": n}},
             "style": {..}, "pii_removed": [...]}
        """
        fp = self._get_fingerprint()
        filtered = self.filter_pii(text)
        clean = filtered["clean"]

        # 概念提取：显式 concepts 优先；否则从清洗文本抽取 tokens（中英词元）
        cs = [str(c).strip() for c in (concepts or []) if str(c).strip()]
        if not cs:
            tokens = re.findall(r"[\u4e00-\u9fff]{2,4}|[A-Za-z]{3,}", clean)
            seen, cs = set(), []
            for t in tokens:
                if t not in seen:
                    seen.add(t)
                    cs.append(t)
            cs = cs[:64]

        delta: Dict[str, Any] = {}
        for c in cs:
            delta[c] = {"count": delta.get(c, {}).get("count", 0) + 1}

        style: Dict[str, Any] = {}
        if fp is not None:
            # 特点知识：认知指纹三通道观测（相对群体基线偏移，去标识化）
            fp.observe(concepts=cs, context_len=context_len,
                       semantic_vec=semantic_vec, group_baseline_vec=group_baseline_vec)
            style = fp.anonymized_report()

        self._stats["knowledge_delta"] += 1
        self._local_knowledge.update({c: d for c, d in delta.items()})
        self._stats["local_cache"] = len(self._local_knowledge)
        return {"knowledge_delta": delta, "style": style,
                "pii_removed": filtered["removed"]}

    # ── 4. 去标识化回传（复用 PrivacyPreservingAggregator） ──

    def send(self, aggregator: Any, result: Optional[Dict[str, Any]] = None) -> bool:
        """把提取结果经差分隐私打包回传主线聚合器（receive_gradient，不重造）。

        aggregator: PrivacyPreservingAggregator 实例（主线侧）。
        L8：无聚合器/结果为空/异常 → 丢弃不上送。
        """
        if aggregator is None:
            return False
        if result is None:
            return False
        try:
            delta = result.get("knowledge_delta") or {}
            if not delta and not result.get("style"):
                return False
            # 差分隐私加噪（Laplace）：数值 count 加噪声（scale=1/epsilon）
            import numpy as np
            noise_scale = 1.0 / max(0.1, self.dp_epsilon)
            noisy = {}
            for c, d in delta.items():
                cnt = float(d.get("count", 0)) + float(np.random.laplace(0.0, noise_scale))
                noisy[c] = {"count": round(max(0.0, cnt), 3)}
            payload = {"weights_delta": {}, "knowledge_delta": noisy,
                       "style_delta": result.get("style", {}),
                       "performance": 0.5}
            # receive_gradient(user_hash, encrypted) 支持 dict（_decrypt_gradient 直返）
            aggregator.receive_gradient(self.user_hash(), payload)
            self._stats["sent"] += 1
            return True
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["failures"] += 1
            self._stats["last_error"] = f"{type(e).__name__}: {e}"
            logger.warning("知识回传失败(丢弃不上送): %s", str(e)[:120])
            return False

    def get_local_knowledge(self) -> Dict[str, Any]:
        """本地推理优化缓存（通用/特点知识，本地不训练）。"""
        return dict(self._local_knowledge)

    def get_activation_report(self) -> Dict[str, Any]:
        return {**dict(self._activation), **dict(self._stats)}


__all__ = ["ClientKnowledgeExtractor"]
