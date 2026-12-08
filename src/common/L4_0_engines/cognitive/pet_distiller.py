# -*- coding: utf-8 -*-
"""
桌宠隔线蒸馏（P2，2026-08-25）

定位：外部 teacher 模型(云端/第三方) → 桌宠(交互采集) → 本地 student 模型(全脑)训练。
「隔线」：teacher 在云端、student 在本地，数据落在桌宠这一端再回流训练。

模块职责（单一，闭环三动作）：
  1. teacher_gen(context): 调统一接入层 ModelEndpointRegistry.chat() → 外部
     openai_compatible 端点（如 deepseek）生成高质量回应文本（teacher 信号）。
     L8：端点未配置/不可用 → None，调用方走原降级链，零回归。
  2. record_rollout(context, text, kind): 追加写 data/pet_interactions/rollout.jsonl，
     带 max_records 滚动修剪（保留最近 max_records 条）。L10 标注 _source="pet"。
  3. sample_pair(prefer=None): 学生训练配对采样 → (context, text) 条件化训练对。
     L8：沉淀池 < min_records → None（防退化饿死语料）；空池/坏行 → 跳过。

L8：任一依赖不可用 → 跳过该源，不 crash。与 RealtimeTrainingData 一样走单例。
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from typing import Any, Dict, List, Optional

import re as _re
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("PetDistiller")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "pet_distillation.yaml")

# P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
# 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("pet_distillation", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("pet_distiller 执行失败: %s", e)

_JSON_SAFE_KINDS = ("teacher", "interaction")


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("pet_distillation", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("桌宠蒸馏配置加载失败（用缺省）: %s", e)
    return {}


class PetDistiller(BaseSingleton):
    """桌宠隔线蒸馏（单例，学生训练配对源 + teacher 信号生成 + 沉淀池记录）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        # ── teacher（统一接入层端点名）──
        tcfg = cfg.get("teacher", {}) or {}
        self.teacher_endpoint = str(tcfg.get("endpoint", "deepseek"))
        self.teacher_max_tokens = int(tcfg.get("max_tokens", 1024))
        self.teacher_temperature = float(tcfg.get("temperature", 0.7))
        self.teacher_system_prompt = str(tcfg.get("system_prompt", ""))
        # ── rollout 沉淀池 ──
        rcfg = cfg.get("rollout", {}) or {}
        self.rollout_dir_rel = str(rcfg.get("dir", "data/pet_interactions"))
        self.rollout_file = str(rcfg.get("file", "rollout.jsonl"))
        self.max_records = int(rcfg.get("max_records", 10000))
        self.min_records = int(rcfg.get("min_records", 5))
        # ── 学生配对采样 ──
        scfg = cfg.get("sample", {}) or {}
        self.prefer = str(scfg.get("prefer", "teacher"))
        self.max_text_len = int(scfg.get("max_text_len", 200))
        # ── 各源开关 ──
        src = cfg.get("sources", {}) or {}
        self.source_teacher = bool(src.get("teacher", True))
        self.source_interaction = bool(src.get("interaction", True))
        # ── 运行时状态 ──
        self._lock = threading.Lock()
        self._records_cache: Optional[List[Dict[str, Any]]] = None
        self._records_cache_count = -1
        self._record_count = 0
        self._call_stats: Dict[str, int] = {
            "teacher_ok": 0, "teacher_fail": 0,
            "records": 0, "record_fail": 0, "sample": 0, "sample_fail": 0,
        }
        if not self.enabled:
            self.failed_reason = "pet_distillation.enabled=false（L8 降级）"
            logger.warning("桌宠蒸馏未启用（配置关闭）")
            return
        # 初始化即统计现有沉淀池行数（供滚动修剪与缓存失效判定）
        self._record_count = self._count_lines()
        # enabled 即 ok（各依赖可 L8 降级，不因单依赖停用整体）
        self.ok = True
        logger.info("桌宠蒸馏激活: teacher=%s 池=%s 现存=%d 条 min=%d",
                    self.teacher_endpoint, self.rollout_path(),
                    self._record_count, self.min_records)

    # ── 路径 ──

    def rollout_path(self) -> str:
        d = self.rollout_dir_rel if os.path.isabs(self.rollout_dir_rel) \
            else os.path.join(_PROJECT_ROOT, self.rollout_dir_rel)
        return os.path.join(d, self.rollout_file)

    def _ensure_dir(self) -> None:
        d = os.path.dirname(self.rollout_path())
        if d:
            os.makedirs(d, exist_ok=True)

    def _count_lines(self) -> int:
        try:
            if os.path.exists(self.rollout_path()):
                with open(self.rollout_path(), "r", encoding="utf-8") as f:
                    return sum(1 for ln in f if ln.strip())
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("沉淀池行数统计降级: %s", str(e)[:60])
        return 0

    # ── 清洗（格式层，不伪造语义；对齐 RealtimeTrainingData._clean_text）──

    def _clean_text(self, text: Any) -> str:
        if text is None:
            return ""
        t = str(text).strip()
        t = "".join(ch for ch in t if ch >= " " or ch in "\n\t")
        t = " ".join(t.split())
        if len(t) > self.max_text_len:
            t = t[:self.max_text_len]
        return t

    # ── 训练数据质量过滤（2026-08-15）：剔除机械标签/无语言目标的调试转储 ──

    _MECHANICAL = ("戳一戳小豆", "待机小动作", "自动触发", "小豆冒心反应", "戳一戳", "冒心反应")
    # 认知/感知转储标记：这类文本是系统报告（【感知】【意识】…ECT=…），非"自然语言目标"，不训练。
    _COGNITION_DUMP = ("【感知】", "【意识】", "【注意】", "【自我】", "【记忆】", "【情绪】",
                       "【教师校正】", "识别概念", "激活脑区", "ECI=", "等级=", "唤醒=",
                       "相干性", "综合评分=", "GWT点火", "最小意识", "无意识", "Φ=", "脑区")

    def _is_low_value(self, rec: Optional[Dict[str, Any]]) -> bool:
        """低价值=不能作为语言训练目标：机械交互标签（戳/待机）、认知/感知转储、或无实质中文语言。"""
        if not rec:
            return True
        t = str(rec.get("text", ""))
        if not t.strip():
            return True
        for m in self._MECHANICAL:
            if m in t:
                return True
        # 认知/感知系统报告（含技术指标标记）→ 非干净对话目标，剔除
        if any(m in t for m in self._COGNITION_DUMP):
            return True
        # 去掉【…】等标记块后若无实质中文语言目标（纯指标/符号）→ 低价值
        body = _re.sub(r"【[^】]*】", " ", t)
        body = _re.sub(r"[\u3000-\u303fA-Za-z0-9=.,，。%+\-_\[\]\(\)（）！!？?：:；;]", " ", body)
        body = _re.sub(r"\s+", "", body)
        if len(body) < 5:
            return True
        return False

    def _clean_language(self, text: Any) -> str:
        """清洗：只删【意识/感知/自我】等认知调试标记块（保留其后自然语言），
        并把连续空白归一。绝不因清洗变成空串（质量由 _is_low_value 把关）。"""
        t = self._clean_text(text or "")
        t = _re.sub(r"【[^】]*】", " ", t)   # 删除"【...】"标记块（含内容）
        t = _re.sub(r"\s{2,}", " ", t).strip()
        return t if t else self._clean_text(text or "")

    # ── 动作1 teacher 生成（外部 API 信号；L8 降级 None）──

    def teacher_gen(self, context: str, max_tokens: Optional[int] = None,
                    temperature: Optional[float] = None) -> Optional[str]:
        """调外部 teacher 端点生成回应文本；任一步失败 → None（L8）。

        - teacher 端点未启用/未配置/不可用 → ModelEndpointRegistry.chat() 返回 None。
        - context 清洗后为空 → 不空烧云端流量（L12），直接返回 None。
        - 走统一接入层，key 由 api_key_env 环境变量提供，不落盘明文。
        """
        if not self.enabled or not self.source_teacher:
            return None
        prompt = self._clean_text(context or "")
        if not prompt:
            return None
        try:
            from common.L4_0_engines.cognitive.model_access import (
                ModelEndpointRegistry,
            )
            reg = ModelEndpointRegistry.get_instance()
            if reg is None:
                self._call_stats["teacher_fail"] += 1
                return None
            text = reg.chat(
                self.teacher_endpoint,
                prompt,
                system_prompt=self.teacher_system_prompt,
                max_tokens=int(max_tokens or self.teacher_max_tokens),
                temperature=float(temperature if temperature is not None
                                  else self.teacher_temperature),
            )
            if text:
                out = self._clean_text(text)
                if out:
                    self._call_stats["teacher_ok"] += 1
                    return out
            self._call_stats["teacher_fail"] += 1
            return None
        except Exception as e:  # noqa: BLE001 — L8
            self._call_stats["teacher_fail"] += 1
            logger.warning("教师生成降级: %s", str(e)[:80])
            return None

    # ── 动作2 沉淀池记录（追加 JSONL + 滚动修剪）──

    def record_rollout(self, context: str, text: str,
                       kind: str = "interaction") -> bool:
        """写一条交互/教师样本进沉淀池。任一步失败 → False（L8，不 crash）。

        Args:
            context: 用户输入/条件上下文（可空，存 None）。
            text:    回应文本（teacher 生成 或 本地交互回应），必填。
            kind:    "teacher"（教师生成样本）/"interaction"（桌宠交互样本）。
        """
        if not self.enabled:
            return False
        if kind not in _JSON_SAFE_KINDS:
            kind = "interaction"
        c = self._clean_text(context or "")
        t = self._clean_text(text or "")
        if not t:
            return False
        record = {
            "context": c or None,
            "text": t,
            "_source": "pet",  # L10：统一标注该池归桌宠蒸馏
            "kind": kind,
            "_timestamp": time.time(),
        }
        try:
            self._ensure_dir()
            with self._lock:
                with open(self.rollout_path(), "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._record_count += 1
                self._call_stats["records"] += 1
                # 超出上限 → 滚动修剪（保留最近 max_records 条）
                if self.max_records > 0 and self._record_count > self.max_records:
                    self._trim_records()
            self._records_cache = None  # 失效缓存，下一次 sample_pair 重读
            return True
        except Exception as e:  # noqa: BLE001 — L8
            self._call_stats["record_fail"] += 1
            logger.warning("沉淀池写入降级: %s", str(e)[:80])
            return False

    def _trim_records(self) -> None:
        """滚动修剪：保留最近 max_records 条，重写文件（带锁）。"""
        try:
            recs = self._read_records_unlocked()
            if len(recs) <= self.max_records:
                self._record_count = len(recs)
                return
            keep = recs[-self.max_records:]
            with open(self.rollout_path(), "w", encoding="utf-8") as f:
                for r in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self._record_count = len(keep)
            logger.info("沉淀池滚动修剪: %d → %d 条", len(recs), len(keep))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("沉淀池修剪降级: %s", str(e)[:80])

    def _read_records_unlocked(self) -> List[Dict[str, Any]]:
        """读全部有效记录（调用方需持锁），坏行跳过。"""
        recs: List[Dict[str, Any]] = []
        if not os.path.exists(self.rollout_path()):
            return recs
        with open(self.rollout_path(), "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                    if isinstance(d, dict) and (d.get("text") or "").strip():
                        recs.append(d)
                except Exception as e:  # noqa: BLE001 — 坏行跳过
                    logger.debug("沉淀池坏行跳过: %s", str(e)[:60])
        return recs

    def _get_records(self) -> List[Dict[str, Any]]:
        if self._records_cache is not None and self._records_cache_count == self._record_count:
            return self._records_cache
        try:
            with self._lock:
                recs = self._read_records_unlocked()
            self._records_cache = recs
            self._records_cache_count = self._record_count
            return recs
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("沉淀池读取降级: %s", str(e)[:80])
            return []

    # ── 动作3 学生训练配对采样 → (context, text) ──

    def sample_pair(self, prefer: Optional[str] = None) -> Optional[Any]:
        """学生训练配对采样，返回 (context, text)；池不够/不可用 → None（L8）。

        - prefer: teacher（高质量教师样本，默认）/ interaction（交互样本），
          未命中该 kind → 回退任意可用样本。
        - 沉淀池 < min_records → None（防退化饿死语料，对齐 glyph 护栏）。
        - L10：调用方收到配对后打 _source="pet" 注解（本池统一 provenance）。
        """
        if not self.enabled:
            return None
        try:
            recs = self._get_records()
            # [质量过滤] 剔除机械交互标签/无语言目标的调试转储（戳/待机等噪声不作训练目标）
            recs = [r for r in recs if not self._is_low_value(r)]
            if len(recs) < self.min_records:
                logger.debug("沉淀池(有效)不足(%d<%d)，学生配对采样跳过",
                             len(recs), self.min_records)
                return None
            mode = prefer or self.prefer
            if mode in ("teacher", "interaction"):
                filtered = [r for r in recs if r.get("kind") == mode]
                if filtered:
                    r = random.choice(filtered)
                    self._call_stats["sample"] += 1
                    return (r.get("context") or None,
                            self._clean_language(r.get("text", "")))
            r = random.choice(recs)
            self._call_stats["sample"] += 1
            return (r.get("context") or None,
                    self._clean_language(r.get("text", "")))
        except Exception as e:  # noqa: BLE001 — L8
            self._call_stats["sample_fail"] += 1
            logger.warning("学生配对采样降级: %s", str(e)[:80])
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"module": "PetDistiller (桌宠隔线蒸馏)",
                    "ok": False, "enabled": False,
                    "reason": "pet_distillation.enabled=false（调用方原行为零回归）"}
        recs = self._get_records()
        return {
            "module": "PetDistiller (桌宠隔线蒸馏)",
            "ok": self.ok,
            "enabled": True,
            "teacher": {
                "endpoint": self.teacher_endpoint,
                "source_on": self.source_teacher,
            },
            "rollout": {
                "path": self.rollout_path(),
                "on": bool(self.source_interaction),
                "records": len(recs),
                "min_records": self.min_records,
                "max_records": self.max_records,
            },
            "prefer": self.prefer,
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["PetDistiller"]
