# -*- coding: utf-8 -*-
"""P85 — 自生成语料沉淀：推理输出 → 选择门控 → 沉淀池 → 低比例混入训练

用户诉求（2026-08-11，推理→学习回注闭环第②步）：
  "推理过程中产生的新的数据能否反向用来训练/学习？还差什么"

回答：推理产物回流的前提是**选择门控**（什么值得学）。本模块实现——
模型推理生成文本 → 规则门控（长度/占位符/去重）+ 幻觉门（复用
LanguageHallucinationEvaluator 现成信号）→ 沉淀为自生成语料池（jsonl）→
RealtimeTrainingData 低比例混入语料批次（self_generated_ratio，默认 0.05）。

为什么不能全量回注：P80-R3 实锤——无真值文本替代主任务 → CE 假收敛 +
生成坍缩。自生成语料是模型自己的输出（无外部真值），必须：
  ① 门控选择（幻觉门 + 规则门）过滤低质输出；
  ② 低比例混入（5%），主任务恒走真实语料（P80-R3 纪律保持）；
  ③ L10 诚实标注（_source="self_generated"）。

硬约束：L8 门控失败/池不可用 → 跳过沉淀/混入，推理与训练不受影响 /
配置驱动 / 复用幻觉评估器不重造 / 落盘 append 不阻塞推理。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("SelfGeneratedCorpus")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("self_generated_corpus 执行失败: %s", e)
    yaml = None

_DEFAULT_PATH = path_canon.canonicalize("data/cache/self_generated_corpus.jsonl")
_BAD_MARKERS = ("感知样本", "<unk>", "<pad>", "<s>", "</s>", "None", "none",
                "nan", "null", "undefined")


def _load_config() -> Dict[str, Any]:
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        path = os.path.join(root, "configs", "self_generated_corpus.yaml")
        # P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
        # 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg,
            )
            _routed = _get_cfg("self_generated_corpus", required=False)
            if _routed:
                path = _routed
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            logger.debug("_load_config 执行失败: %s", e)
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("self_generated_corpus", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("自生成语料配置加载失败(用缺省): %s", e)
    return {}


class SelfGeneratedCorpus(BaseSingleton):
    """推理输出 → 选择门控 → 自生成语料池（低比例混入训练）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.min_len = int(cfg.get("min_len", 4))
        self.max_len = int(cfg.get("max_len", 128))
        self.max_pool = int(cfg.get("max_pool", 2000))
        # 幻觉门：true 时必须评估器判定 reliable 才沉淀；false 时评估器可用则校验，
        # 不可用则规则门控兜底放行（保守用户可开 true）
        self.hallucination_required = bool(cfg.get("hallucination_required", False))
        # [修复 2026-08-17 全脑断点 P1-2] not_evaluable（生成文本过短/无实体断言，
        # 评估器不可评估）≠ 幻觉失败——恒拒会导致生产自生成池冻结（08-12 后 0 增长）、
        # P87 条件化配对枯竭。默认放行（由规则门控继续把关长度/占位/去重）。
        self.allow_not_evaluable = bool(cfg.get("allow_not_evaluable", True))
        # [修复 2026-09-09 src/data 污染] 缺省/相对路径不得先用 abspath 转成
        # "基于进程 CWD" 的绝对路径——CWD 在 src/ 下时会误落 src/data/。
        # 一律：相对路径拼项目根（__file__ 上溯 4 层 = src/common/L4_0_engines/cognitive → 项目根），
        # 与 CWD 解耦；仅配置显式给绝对路径时直接采用。
        raw = cfg.get("path", _DEFAULT_PATH)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        self.path = raw if os.path.isabs(raw) else os.path.join(root, raw)
        self._pool: List[Dict[str, Any]] = []
        self._seen: set = set()
        self._stats: Dict[str, int] = {
            "attempts": 0, "accepted": 0, "rejected_len": 0,
            "rejected_marker": 0, "rejected_dup": 0, "rejected_hal": 0,
            "rejected_result": 0, "samples": 0, "load": 0,
        }
        self._load_pool()

    def _load_pool(self) -> None:
        try:
            if os.path.exists(self.path):
                with open(self.path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            t = str(obj.get("text", "")).strip()
                            if t and t not in self._seen:
                                self._seen.add(t)
                                self._pool.append(obj)
                        except json.JSONDecodeError as e:
                            logger.warning("_load_pool 执行失败: %s", e)
                            continue
                self._stats["load"] = len(self._pool)
                # 池上限：超限丢最旧
                if len(self._pool) > self.max_pool:
                    self._pool = self._pool[-self.max_pool:]
                logger.info("自生成语料池加载: %d 条 (%s)", len(self._pool), self.path)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("自生成语料池加载失败(空池启动): %s", str(e)[:80])

    # ── 门控 ──

    @staticmethod
    def _clean(text: Any) -> str:
        t = str(text or "").strip()
        return " ".join(t.split())

    def _gate(self, text: str) -> str:
        """规则门控（不通过返回空串）：长度 / 占位符 / 去重"""
        if not text:
            return ""
        if not (self.min_len <= len(text) <= self.max_len):
            self._stats["rejected_len"] += 1
            return ""
        low = text.lower()
        if any(m in low for m in _BAD_MARKERS):
            self._stats["rejected_marker"] += 1
            return ""
        if text in self._seen:
            self._stats["rejected_dup"] += 1
            return ""
        return text

    def _hallucination_gate(self, text: str, hallucination: Any) -> bool:
        """幻觉门：verdict=='reliable'（rate<0.1）才过。

        [修复 2026-08-17 全脑断点 P1-2] verdict=='not_evaluable'（生成文本过短/
        无实体断言，评估器不可评估）≠ 幻觉失败——allow_not_evaluable=true（默认）
        时放行（由规则门控继续把关长度/占位/去重），恢复生产数据回流。

        hallucination 缺省/评估器不可用：hallucination_required=true 拒，
        false 规则门控兜底放行（早期评估器不可用时不让沉淀机制空转）。
        """
        if not isinstance(hallucination, dict) or "verdict" not in hallucination:
            return not self.hallucination_required
        verdict = hallucination.get("verdict")
        if verdict == "reliable":
            return True
        if verdict == "not_evaluable" and getattr(
                self, "allow_not_evaluable", True):
            return True
        self._stats["rejected_hal"] += 1
        return False

    # ── 主接口 ──

    def add(self, text: Any, hallucination: Any = None,
            source_ctx: str = "", result_signals: Any = None,
            context: Any = None) -> bool:
        """推理输出 → 门控 → 沉淀（内存 + append 落盘）

        [P86] result_signals：结果信号（如自听一致性 {"consistent": bool}）；
        提供且 consistent=False → 拒（不一致的经验不回流训练，失败侧走反思 P84）。
        [P87] context：条件化上下文（输入文本/目标等）——沉淀为 (context→text)
        配对样本，供条件化训练头（上下文作条件、输出作目标）。None=纯文本样本。

        L8：任何异常只计数不入池，不影响调用方（推理链路）。
        Returns: 是否沉淀成功
        """
        if not self.ok:
            return False
        self._stats["attempts"] += 1
        try:
            t = self._clean(text)
            t = self._gate(t)
            if not t:
                return False
            if not self._hallucination_gate(t, hallucination):
                return False
            if isinstance(result_signals, dict) and \
                    result_signals.get("consistent") is False:
                self._stats["rejected_result"] += 1
                return False
            obj = {
                "text": t,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source": source_ctx or "self_generated",
                "id": hashlib.md5(t.encode("utf-8")).hexdigest()[:12],
            }
            if context:
                c = self._clean(context)
                if c:
                    obj["context"] = c
            self._pool.append(obj)
            self._seen.add(t)
            if len(self._pool) > self.max_pool:
                self._pool = self._pool[-self.max_pool:]
            self._stats["accepted"] += 1
            self._append_disk(obj)
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("自生成语料沉淀失败(跳过): %s", str(e)[:80])
            return False

    def _append_disk(self, obj: Dict[str, Any]) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 — L8 落盘失败不阻塞
            logger.debug("自生成语料落盘失败(内存池仍可用): %s", str(e)[:80])

    def sample(self, n: int = 1) -> Optional[str]:
        """随机取 n 条（训练混入用）；池空 → None（L8，走原语料）"""
        if not self.ok or not self._pool:
            return None
        self._stats["samples"] += 1
        picked = random.choice(self._pool)
        return str(picked.get("text", "")).strip() or None

    def sample_pair(self) -> Optional[Any]:
        """[P87] 随机取一条 (context, text) 配对（条件化训练用）

        context 缺省 → 返回 (None, text)（调用方回退自身作条件）。
        池空 → None（L8，走原语料）。
        """
        if not self.ok or not self._pool:
            return None
        self._stats["samples"] += 1
        picked = random.choice(self._pool)
        t = str(picked.get("text", "")).strip()
        if not t:
            return None
        c = str(picked.get("context", "")).strip() or None
        return (c, t)

    @property
    def size(self) -> int:
        return len(self._pool)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "SelfGeneratedCorpus (P85 自生成语料沉淀)",
            "activation": {"ok": self.ok, "error": None},
            "config": {
                "enabled": self.ok, "min_len": self.min_len, "max_len": self.max_len,
                "max_pool": self.max_pool,
                "hallucination_required": self.hallucination_required,
            },
            "pool_size": len(self._pool),
            "path": self.path,
            "stats": dict(self._stats),
        }


__all__ = ["SelfGeneratedCorpus"]

