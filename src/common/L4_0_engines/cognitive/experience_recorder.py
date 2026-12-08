# -*- coding: utf-8 -*-
"""P86 — 推理经验三元组：上下文 + 输出 + 结果信号 → 落盘可审计 + 结果门控沉淀

用户诉求（2026-08-11，推理→学习回注闭环第③步）：
  "推理过程中产生的新的数据不能反向用来训练吗？…还差什么"

本模块完成经验三元组闭环：
  上下文（输入文本/感知摘要） + 输出（生成文本） + 结果信号（自听一致性/幻觉/任务结果）
- **落盘可审计**：推理经验 append 到 experience_triples.jsonl（轻量，不存原始感知大数组）；
- **结果门控**：自听一致性（布洛卡-韦尼克弓状束，_monitor_self_speech.consistent）为
  内在结果信号——一致的输出进 SelfGeneratedCorpus 沉淀池（低比例回流训练）；
  不一致/失败 → 不沉淀（失败侧走 ReflectionLoop 反思 P84）。

硬约束：L8 捕获/沉淀失败 → 不影响推理 / 配置驱动 / 复用 P85 沉淀池与 P84 反思 /
经验落盘轻量（感知仅存键/形状摘要）/ L10 诚实（source="experience" 标注）。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ExperienceRecorder")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("experience_recorder 执行失败: %s", e)
    yaml = None

_DEFAULT_PATH = path_canon.canonicalize("data/cache/experience_triples.jsonl")


def _load_config() -> Dict[str, Any]:
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为默认路径（L8 自护，不崩）。
        path = ""
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            path = _get_cfg("experience_recorder", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时不阻断
            logger.debug("_load_config 执行失败: %s", e)
            path = ""
        if not path:
            path = os.path.join(root, "configs", "memory", "experience_recorder.yaml")
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("experience_recorder", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("经验捕获配置加载失败(用缺省): %s", e)
    return {}


def _perception_summary(perception: Any) -> Optional[Dict[str, Any]]:
    """感知上下文轻量摘要（不落原始大数组）：
    {keys: [...], vision_shape: [...], hud: {...}} 或 None"""
    if not isinstance(perception, dict) or not perception:
        return None
    summary: Dict[str, Any] = {"keys": [k for k in perception
                                        if not k.startswith("_")]}
    vision = perception.get("vision")
    if vision is not None and hasattr(vision, "shape"):
        summary["vision_shape"] = list(vision.shape)
    hud = perception.get("_hud")
    if isinstance(hud, dict):
        hints = {k: v for k, v in hud.items()
                 if isinstance(v, str) and v and k.endswith("_hint")}
        if hints:
            summary["hud"] = hints
    return summary or None


class ExperienceRecorder(BaseSingleton):
    """推理经验三元组：上下文+输出+结果信号 → 落盘 + 结果门控沉淀"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", True))
        rel = cfg.get("path", _DEFAULT_PATH)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        self.path = rel if os.path.isabs(rel) else os.path.join(root, rel)
        self._stats: Dict[str, int] = {
            "captured": 0, "consistent": 0, "inconsistent": 0,
            "sink_failed": 0, "record_failed": 0,
        }

    # ── 主接口 ──

    def capture(self, input_text: str, output_text: str,
                perception: Any = None, monitor: Any = None,
                hallucination: Any = None,
                result: Any = None) -> bool:
        """推理经验三元组捕获：落盘可审计 + 结果门控沉淀

        L8：任何异常不阻塞推理（generate 调用方 L8 包裹）。
        Returns: 是否完整记录
        """
        if not self.ok or not output_text:
            return False
        consistent = None
        if isinstance(monitor, dict):
            consistent = bool(monitor.get("consistent"))
        self._stats["captured"] += 1
        if consistent is True:
            self._stats["consistent"] += 1
        elif consistent is False:
            self._stats["inconsistent"] += 1
        # [自然选择目标函数涌现专项] 效用信号聚合：自听一致 + 幻觉 verdict
        # （组件训练目标 = 环境效用，非人工常数；L8：聚合失败不影响推理）
        try:
            from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
            _us = UtilitySignal.get_instance()
            if consistent is not None:
                _us.record(1.0 if consistent else 0.0, source="consistency")
            if isinstance(hallucination, dict):
                _verdict = str(hallucination.get("verdict") or "")
                if _verdict == "reliable":
                    _us.record(1.0, source="hallucination")
                elif _verdict in ("hallucinated", "unreliable"):
                    _us.record(0.0, source="hallucination")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("capture 执行失败: %s", e)
        triple = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "input": str(input_text or "")[:200],
            "output": str(output_text)[:500],
            "perception": _perception_summary(perception),
            "monitor": dict(monitor) if isinstance(monitor, dict) else None,
            "hallucination": dict(hallucination) if isinstance(hallucination, dict) else None,
            "result": result,
            "id": hashlib.md5(
                (str(input_text) + "|" + str(output_text)).encode("utf-8")
            ).hexdigest()[:12],
        }
        if not self._append_disk(triple):
            self._stats["record_failed"] += 1
        # 结果门控 → 自生成沉淀池（一致才沉淀；不一致/失败走反思 P84）
        # [P87] context=input_text：沉淀为 (输入→输出) 配对样本，供条件化训练头
        try:
            from common.L4_0_engines.cognitive.self_generated_corpus import (
                SelfGeneratedCorpus)
            sg = SelfGeneratedCorpus.get_instance()
            if sg is not None and sg.ok:
                signals = {"consistent": consistent} if consistent is not None else None
                sg.add(output_text, hallucination,
                       source_ctx="experience", result_signals=signals,
                       context=input_text)
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["sink_failed"] += 1
            logger.debug("经验沉淀失败(跳过): %s", str(e)[:80])
        return True

    def _append_disk(self, triple: Dict[str, Any]) -> bool:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(triple, ensure_ascii=False) + "\n")
            return True
        except Exception as e:  # noqa: BLE001 — L8 落盘失败不阻塞
            logger.debug("经验三元组落盘失败(继续): %s", str(e)[:80])
            return False

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ExperienceRecorder (P86 推理经验三元组)",
            "activation": {"ok": self.ok, "error": None},
            "config": {"enabled": self.ok, "path": self.path},
            "stats": dict(self._stats),
        }


__all__ = ["ExperienceRecorder"]

