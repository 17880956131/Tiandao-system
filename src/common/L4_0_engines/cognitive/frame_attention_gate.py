# -*- coding: utf-8 -*-
"""帧注意力门控 + 背景记忆（2026-08-21）

解决无人机拍摄画面大量无效信息（重复画面/静止背景/低变化帧）——用户哲学：
"**忽略，但不是屏蔽，有用，但不是忘却**"=注意力选择，非信息删除。

设计：
  ① 注意力门控 judge(frame, key)：与最近有效帧做差异检测（感知哈希汉明距离 +
     帧差归一化）→ 高差异 novel=True（值得注意，进转译/决策预算）；
     低差异 novel=False（忽略——不消费转译，语义沿用上轮）。
  ② 背景记忆 store/recall：忽略帧也入库（低分辨率摘要+哈希+时间戳，滑动窗口）
     → recall 可回溯（不删除）；wakeup 突变唤醒（检索相似历史="似曾相识"）；
     环境背景数据可作感知条件化配对候选（L10 可标注）。

对齐认知：无效信息不被"当前注意"，但保留在背景中可被唤醒。
L8：差异检测异常/帧不可用 → novel=True 放行（零回归）；L13：激活报告。
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("FrameAttentionGate")

_DEFAULT_CONFIG_PATH = "configs/model/cognitive/frame_attention_gate.yaml"


def _load_config() -> Dict[str, Any]:
    try:
        import os
        import yaml
        root = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                            *([".."] * 4)))
        path = os.path.join(root, _DEFAULT_CONFIG_PATH)
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("frame_attention_gate", required=False)
            if routed:
                path = routed
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_load_config 执行失败: %s", e)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("frame_attention_gate", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8 配置加载失败用缺省
        logger.warning("帧注意力门控配置加载失败(用缺省): %s", e)
    return {}


def _to_gray_summary(frame: Any, size: int = 32) -> Optional[np.ndarray]:
    """帧 → size×size 灰度摘要（背景记忆/差异检测用，降内存）"""
    try:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.ndim != 3:
            return None
        gray = arr.mean(axis=2)
        h, w = gray.shape
        # 最近邻缩放
        ys = (np.linspace(0, h - 1, size)).astype(int)
        xs = (np.linspace(0, w - 1, size)).astype(int)
        return gray[np.ix_(ys, xs)]
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("帧摘要计算失败(降级): %s", str(e)[:80])
        return None


def _average_hash(summary: np.ndarray) -> int:
    """平均哈希：size×size 灰度 → 二进制位哈希（与均值比较）"""
    mean = float(summary.mean())
    bits = (summary > mean).flatten().astype(int)
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def _hamming(a: int, b: int, bits: int = 64) -> int:
    return bin(a ^ b).count("1")


class FrameAttentionGate(BaseSingleton):
    """帧注意力门控 + 背景记忆（单例）— 忽略但不屏蔽，有用但不忘却"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = True
        self.enabled = bool(cfg.get("enabled", True))
        self.novelty_threshold = float(cfg.get("novelty_threshold", 0.35))
        self.hash_size = int(cfg.get("hash_size", 8))
        self.summary_size = int(cfg.get("summary_size", 32))
        self.background_keep = int(cfg.get("background_keep", 60))
        self.min_interval_s = float(cfg.get("min_interval_s", 0.5))
        self._bits = self.hash_size * self.hash_size
        self._lock = threading.Lock()
        # key -> {"ref_hash": int, "ref_summary": ndarray, "ref_ts": float, "last_novel_ts": float}
        self._refs: Dict[str, Dict[str, Any]] = {}
        # key -> [{"hash": int, "summary": ndarray, "ts": float, "score": float}]
        self._background: Dict[str, List[Dict[str, Any]]] = {}
        self._stats = {"judged": 0, "novel": 0, "ignored": 0,
                       "stored": 0, "recalled": 0, "wakeup": 0, "degraded": 0}
        logger.info("帧注意力门控激活: threshold=%s keep=%s min_interval=%ss",
                    self.novelty_threshold, self.background_keep,
                    self.min_interval_s)

    # ── ① 注意力门控 ──

    def judge(self, frame: Any, key: str = "scene") -> Dict[str, Any]:
        """帧与最近有效帧差异 → 新颖度（novel=True=值得注意，False=忽略）

        差异 = max(哈希汉明距离归一化, 帧差归一化)。
        L8：差异检测异常/帧不可用 → novel=True 放行（零回归）。
        """
        self._stats["judged"] += 1
        try:
            summary = _to_gray_summary(frame, self.summary_size)
            if summary is None:
                self._stats["degraded"] += 1
                return {"novel": True, "score": 1.0, "diff": 1.0,
                        "hash_dist": 1.0, "reason": "frame_unavailable"}
            h = _average_hash(_to_gray_summary(frame, self.hash_size))
            with self._lock:
                ref = self._refs.get(key)
                now = time.time()
                # 高频推流抑制：同 key 距上次判新间隔 < min_interval_s → 忽略
                if ref and now - ref.get("last_novel_ts", 0) < self.min_interval_s:
                    self._stats["ignored"] += 1
                    return {"novel": False, "score": 0.0, "diff": 0.0,
                            "hash_dist": 0.0, "reason": "interval_throttle"}
                if ref is None:
                    self._refs[key] = {"ref_hash": h, "ref_summary": summary,
                                       "ref_ts": now, "last_novel_ts": now}
                    self._stats["novel"] += 1
                    return {"novel": True, "score": 1.0, "diff": 1.0,
                            "hash_dist": 1.0, "reason": "first_frame"}
                hd = _hamming(h, ref["ref_hash"], self._bits)
                hd_norm = hd / float(self._bits)
                fd = float(np.abs(summary - ref["ref_summary"]).mean()) / 255.0
                score = max(hd_norm, fd)
                if score >= self.novelty_threshold:
                    # 场景变化 → 更新参考（最新有效帧）
                    self._refs[key] = {"ref_hash": h, "ref_summary": summary,
                                       "ref_ts": now, "last_novel_ts": now}
                    self._stats["novel"] += 1
                    return {"novel": True, "score": round(float(score), 4),
                            "diff": round(float(fd), 4),
                            "hash_dist": round(float(hd_norm), 4),
                            "reason": "novel"}
                self._stats["ignored"] += 1
                return {"novel": False, "score": round(float(score), 4),
                        "diff": round(float(fd), 4),
                        "hash_dist": round(float(hd_norm), 4),
                        "reason": "redundant"}
        except Exception as e:  # noqa: BLE001 — L8 门控异常 → 放行
            self._stats["degraded"] += 1
            logger.debug("帧注意力门控降级(放行): %s", str(e)[:80])
            return {"novel": True, "score": 1.0, "diff": 1.0,
                    "hash_dist": 1.0, "reason": "degraded"}

    # ── ② 背景记忆（保留不删除） ──

    def store(self, frame: Any, key: str = "scene",
              score: float = 0.0) -> bool:
        """忽略帧入库（低分辨率摘要+哈希+时间戳，滑动窗口保留不删）"""
        try:
            summary = _to_gray_summary(frame, self.summary_size)
            if summary is None:
                return False
            h = _average_hash(_to_gray_summary(frame, self.hash_size))
            with self._lock:
                buf = self._background.setdefault(key, [])
                buf.append({"hash": h, "summary": summary,
                            "ts": time.time(), "score": float(score)})
                if len(buf) > self.background_keep:
                    buf = buf[-self.background_keep:]
                    self._background[key] = buf
            self._stats["stored"] += 1
            return True
        except Exception as e:  # noqa: BLE001 — L8 背景记忆失败不影响主流程
            logger.debug("背景记忆存储失败(跳过): %s", str(e)[:80])
            return False

    def recall(self, key: str = "scene",
               limit: int = 10) -> List[Dict[str, Any]]:
        """回溯背景记忆（可审计/可检索，不删除语义）。无 → 空列表。"""
        with self._lock:
            buf = self._background.get(key, [])
            rec = [{"ts": m.get("ts"), "score": m.get("score"),
                    "hash": m.get("hash")} for m in buf[-limit:]]
        if rec:
            self._stats["recalled"] += 1
        return rec

    def wakeup(self, frame: Any, key: str = "scene") -> Dict[str, Any]:
        """突变唤醒：novel 且差异高 → 从背景记忆检索最近相似（似曾相识）。

        Returns: {"changed": bool, "score": float, "similar_past": {...}|None}
        L8：异常 → {"changed": True} 放行（不阻塞突变处理）。
        """
        try:
            j = self.judge(frame, key)
            if not j.get("novel"):
                return {"changed": False, "score": j.get("score"),
                        "similar_past": None}
            summary = _to_gray_summary(frame, self.hash_size)
            if summary is None:
                return {"changed": True, "score": j.get("score"),
                        "similar_past": None}
            h = _average_hash(summary)
            with self._lock:
                buf = self._background.get(key, [])
            best, best_d = None, 10 ** 9
            for m in buf:
                d = _hamming(h, m.get("hash", 0), self._bits)
                if d < best_d:
                    best_d, best = d, m
            similar = None
            if best is not None and best_d / float(self._bits) < 0.5:
                similar = {"ts": best.get("ts"), "score": best.get("score"),
                           "hash_dist": round(best_d / float(self._bits), 4)}
            if similar is not None:
                self._stats["wakeup"] += 1
            return {"changed": True, "score": j.get("score"),
                    "similar_past": similar}
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            return {"changed": True, "score": 1.0, "similar_past": None}

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        with self._lock:
            refs = {k: {"ref_ts": v.get("ref_ts"),
                        "last_novel_ts": v.get("last_novel_ts"),
                        "hash": v.get("ref_hash")}
                    for k, v in self._refs.items()}
            background = {k: len(v) for k, v in self._background.items()}
        return {
            "module": "FrameAttentionGate (帧注意力门控+背景记忆)",
            "ok": bool(self.ok),
            "enabled": self.enabled,
            "novelty_threshold": self.novelty_threshold,
            "refs": refs,
            "background_counts": background,
            "stats": dict(self._stats),
        }


__all__ = ["FrameAttentionGate", "_average_hash", "_hamming", "_to_gray_summary"]
