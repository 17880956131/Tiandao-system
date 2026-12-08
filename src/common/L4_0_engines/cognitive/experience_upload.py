# -*- coding: utf-8 -*-
"""客户端经验数据上传接收口（ExperienceUpload）— 移动端推理数据回流服务端接收

用户诉求（2026-08-18，"客户端推理产生的数据沉淀/上传/提炼筛选成训练数据"）：
  手机/桌面端推理产生的数据（经验三元组/会话/感知/矩阵/精炼包）→ 服务端接收口
  → 幂等去重 → 提炼筛洗（规则门）→ 落盘/沉淀 → 训练管线候选（P55 路径）。

复用不重造：
  - ExperienceRecorder.capture（P86 经验三元组：结果门控 + SelfGeneratedCorpus 沉淀）
  - P111 质量闸思想（长度/多样性）——上传侧做轻量规则门，不引生成侧依赖

数据形态（沉淀下来的三类，T14 定义）：
  - kind="triple"    经验三元组（input/output/monitor/hallucination/result）→ ExperienceRecorder
  - kind="session"   会话记录（user_input/reply）
  - kind="perception" 感知采集（summary）
  - kind="matrix"    矩阵编辑（updates）
  - kind="refined"   精炼包（text/tags）

硬约束：L8 单条失败跳过不阻塞 / 配置驱动 experience_upload.yaml /
        幂等（id md5/uuid 去重） / 脱敏（只收摘要级，不落原始大数组） /
        L10 诚实（source="upload" 标注） / 只沉淀不自动训练。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Set

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ExperienceUpload")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("experience_upload 执行失败: %s", e)
    yaml = None

_DEFAULT_ROOT = path_canon.canonicalize("data/cache/uploaded")
# 与 ExperienceRecorder 对齐的截断上限
_INPUT_LIMIT = 200
_OUTPUT_LIMIT = 500


def _load_config() -> Dict[str, Any]:
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为默认路径（L8 自护，不崩）。
        path = ""
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            path = _get_cfg("experience_upload", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时不阻断
            logger.debug("_load_config 执行失败: %s", e)
            path = ""
        if not path:
            path = os.path.join(root, "configs", "memory", "experience_upload.yaml")
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("experience_upload", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("上传接收口配置加载失败(用缺省): %s", e)
    return {}


def _item_id(item: Dict[str, Any]) -> str:
    """条目幂等 id：客户端提供优先，否则按内容摘要生成。"""
    iid = str(item.get("id") or "").strip()
    if iid:
        return iid[:64]
    keys = ("input", "output", "user_input", "reply", "text", "summary", "time")
    parts = [str(item.get(k) or "") for k in keys]
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _diversity(text: str) -> float:
    """多样性 = 去重字符占比（防乱码/复读低质样本）。"""
    if not text:
        return 0.0
    return len(set(text)) / len(text)


class ExperienceUpload(BaseSingleton):
    """客户端经验数据上传接收口（幂等去重 + 规则门 + 分发落盘）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", True))
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        rel = cfg.get("path", _DEFAULT_ROOT)
        self.root = rel if os.path.isabs(rel) else os.path.join(root, rel)
        self._stats: Dict[str, int] = {
            "received": 0, "accepted": 0, "rejected": 0,
            "duplicated": 0, "gate_failed": 0, "disk_failed": 0,
        }
        self._seen: Dict[str, Set[str]] = {}
        logger.info("经验上传接收口 %s（root=%s）", "OK" if self.ok else "disabled", self.root)

    # ── 幂等索引 ──

    def _seen_path(self, kind: str) -> str:
        return os.path.join(self.root, f".seen_{kind}.ids")

    def _seen_for(self, kind: str) -> Set[str]:
        if kind not in self._seen:
            seen: Set[str] = set()
            p = self._seen_path(kind)
            try:
                if os.path.exists(p):
                    with open(p, "r", encoding="utf-8") as f:
                        seen = {ln.strip() for ln in f if ln.strip()}
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("seen 索引读取失败(视为空): %s", str(e)[:80])
            self._seen[kind] = seen
        return self._seen[kind]

    def _mark_seen(self, kind: str, ids: List[str]) -> None:
        seen = self._seen_for(kind)
        seen.update(ids)
        try:
            os.makedirs(self.root, exist_ok=True)
            with open(self._seen_path(kind), "a", encoding="utf-8") as f:
                for iid in ids:
                    f.write(iid + "\n")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("seen 索引落盘失败(继续): %s", str(e)[:80])

    # ── 规则门（服务端提炼筛洗复核） ──

    def _gate(self, kind: str, item: Dict[str, Any]) -> tuple:
        """返回 (ok, reason)。轻量规则门，对齐 P111 质量闸思想。"""
        # 必填字段：triple/session/refined 需有正文输出
        out = item.get("output") or item.get("reply") or item.get("text")
        if kind in ("triple", "session", "refined") and not out:
            return False, "缺输出正文"
        if kind == "triple" and not item.get("input"):
            return False, "缺输入上下文"
        if kind == "matrix" and not item.get("updates"):
            return False, "矩阵更新为空"
        # 长度截断（对齐 ExperienceRecorder 上限，写回原字段 output/reply/text 任一）
        if isinstance(out, str):
            if len(out) > _OUTPUT_LIMIT:
                out = out[:_OUTPUT_LIMIT]
                for k in ("output", "reply", "text"):
                    if k in item:
                        item[k] = out
                        break
            if len(out) < 4:
                return False, "输出过短"
            if _diversity(out) < 0.15:
                return False, "输出多样性过低"
        return True, None

    # ── 分发 ──

    def _dispatch(self, kind: str, item: Dict[str, Any]) -> bool:
        """按类型分发：triple → ExperienceRecorder 沉淀；其余 → 落盘待训练管线。"""
        if kind == "triple":
            try:
                from common.L4_0_engines.cognitive.experience_recorder import (
                    ExperienceRecorder)
                rec = ExperienceRecorder.get_instance()
                if rec is None or not rec.ok:
                    return False
                return rec.capture(
                    input_text=item.get("input", ""),
                    output_text=item.get("output", ""),
                    perception=item.get("perception"),
                    monitor=item.get("monitor"),
                    hallucination=item.get("hallucination"),
                    result=item.get("result"))
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("经验三元组沉淀失败(跳过): %s", str(e)[:80])
                return False
        # 其余类型：落盘 uploaded/<kind>.jsonl，供未来训练管线消费（P55 路径候选）
        payload = {
            "time": item.get("time") or time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "upload",  # L10 诚实标注
            "kind": kind,
            "id": _item_id(item),
            "data": item,
        }
        return self._append_disk(kind, payload)

    def _append_disk(self, kind: str, payload: Dict[str, Any]) -> bool:
        try:
            os.makedirs(self.root, exist_ok=True)
            path = os.path.join(self.root, f"{kind}.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            return True
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["disk_failed"] += 1
            logger.warning("上传数据落盘失败(跳过): %s", str(e)[:80])
            return False

    # ── 主入口 ──

    def ingest(self, kind: str, items: List[Dict[str, Any]],
               device_id: Optional[str] = None) -> Dict[str, Any]:
        """接收一批客户端数据：幂等去重 → 规则门 → 分发。

        Args:
            kind: "triple" / "session" / "perception" / "matrix" / "refined"
            items: 条目列表
            device_id: 设备标识（仅记录不鉴权）
        Returns:
            {ok, kind, received, accepted, rejected, duplicated,
             gate_failed, reasons: {reason: count}}
        """
        if not self.ok:
            return {"ok": False, "kind": kind, "error": "experience_upload disabled"}
        if not isinstance(items, list) or not items:
            return {"ok": True, "kind": kind, "received": 0, "accepted": 0,
                    "rejected": 0, "duplicated": 0, "gate_failed": 0, "reasons": {}}
        self._stats["received"] += len(items)
        reasons: Dict[str, int] = {}
        accepted, rejected, duplicated = 0, 0, 0
        seen = self._seen_for(kind)
        new_ids: List[str] = []
        for raw in items:
            if not isinstance(raw, dict):
                rejected += 1
                reasons["非法条目"] = reasons.get("非法条目", 0) + 1
                continue
            item = dict(raw)
            iid = _item_id(item)
            if iid in seen:  # 幂等去重（重传/uuid 幂等）
                duplicated += 1
                self._stats["duplicated"] += 1
                continue
            ok, reason = self._gate(kind, item)
            if not ok:
                rejected += 1
                self._stats["gate_failed"] += 1
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            if not self._dispatch(kind, item):
                rejected += 1
                reasons["沉淀/落盘失败"] = reasons.get("沉淀/落盘失败", 0) + 1
                continue
            new_ids.append(iid)
            accepted += 1
        if new_ids:
            self._mark_seen(kind, new_ids)
        self._stats["accepted"] += accepted
        self._stats["rejected"] += rejected
        logger.info("经验上传 kind=%s received=%d accepted=%d duplicated=%d rejected=%d",
                    kind, len(items), accepted, duplicated, rejected)
        return {
            "ok": True, "kind": kind, "device_id": device_id,
            "received": len(items), "accepted": accepted,
            "rejected": rejected, "duplicated": duplicated,
            "gate_failed": rejected, "reasons": reasons,
        }

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ExperienceUpload (客户端经验回流接收口)",
            "ok": self.ok, "root": self.root,
            "stats": dict(self._stats),
            "seen_indexes": {k: len(v) for k, v in self._seen.items()},
        }


__all__ = ["ExperienceUpload"]

