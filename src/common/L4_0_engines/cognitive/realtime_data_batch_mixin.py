# -*- coding: utf-8 -*-
"""
RealtimeTrainingData 批次 Mixin — P168 代码长度治理提取

从 realtime_training_data.py 提取：
  - _get_glyph / glyph_batch / _get_pet / pet_batch
  - reflection_batch / _get_reflection_text / _get_percept_ctx_text
  - _get_sg / _maybe_self_generated_pair
"""
from __future__ import annotations

import logging
import random  # 行219 _maybe_self_generated_pair 使用 random.random()；P168 拆分时漏带此导入，致 P249 语料源反复降级内置
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("RealtimeTrainingData")

# [§48] 来源可信度标签（与 WholeBrainDataBuffer 取值一致）
PROV_REAL = "real_external"        # 外部真实采集/物理/本地语料，可信
PROV_SELF = "self_generated"       # 模型生成/回放/自蒸馏/隔线回流，带幻觉风险
PROV_UNTRUSTED = "untrusted"       # 缺标签/纯模拟/未知，不可信
_PROV_REAL_SRC = {"physical", "local", "external", "video", "feedback"}
_PROV_SELF_SRC = {"self_generated", "pet", "glyph", "reflection", "mixed"}


class RealtimeDataBatchMixin:
    """实时训练数据批次 Mixin：glyph/pet/reflection 批次采集"""

    def _get_glyph(self) -> Any:
        if self._glyph is None:
            try:
                from common.L4_0_engines.cognitive.glyph_token_pairs import (
                    GlyphTokenPairCollector,
                )
                self._glyph = GlyphTokenPairCollector.get_instance()
            except Exception as e:
                logger.warning("实时训练数据源: 字形配对源不可用(降级): %s", e)
                self._glyph = False
        return self._glyph if self._glyph is not False else None

    def glyph_batch(self) -> Optional[Dict[str, Any]]:
        """字形-词表配对批次（自主学习沉淀的转译文本，真实优先）

        [P48-R6] 数据质量护栏（实机实证 2026-08-08）：glyph_pairs.jsonl 曾仅 1 条
        恒定"联网检索"模板，glyph 优先级高于语料 → next_batch 恒返回该文本 → 训练
        40 步记忆坍缩（R3 坍缩根因）。护栏：条目不足 / 唯一文本不足 glyph_min_pairs
        → L8 跳过该源（交给 65 万行健康本地语料），不饿死训练；条目充足时随机采样
        替代恒取末条（多样性）。
        """
        glyph = self._get_glyph()
        if glyph is None or not getattr(glyph, "ok", False):
            return None
        try:
            pairs = glyph.batch_texts(limit=20)
            if not pairs:
                return None
            texts = [p.get("text", "") if isinstance(p, dict) else ""
                     for p in pairs]
            texts = [self._clean_text(t) for t in texts if t]
            if len(texts) < self.glyph_min_pairs:
                logger.warning(
                    "实时训练数据源: glyph 源条目不足(%d<%d)，跳过(交给语料)",
                    len(texts), self.glyph_min_pairs)
                return None
            if len(set(texts)) < self.glyph_min_pairs:
                logger.warning(
                    "实时训练数据源: glyph 源无多样性(%d 唯一<%d)，跳过(交给语料)",
                    len(set(texts)), self.glyph_min_pairs)
                return None
            import random as _rng
            text = _rng.choice(texts)
            if not text:
                return None
            self._call_stats["glyph"] += 1
            sim = False
            glyph_batch: Dict[str, Any] = {
                "text": text,
                "vision": None, "audio": None, "touch": None,
                "_source": "glyph", "_simulated": sim, "_kind": "glyph",
            }
            return self._stamp_provenance(glyph_batch)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("实时训练数据源: 字形配对读取失败(降级): %s", e)
            return None

    # ── 源5 桌宠隔线蒸馏（复用 PetDistiller 学生配对采样，2026-08-25） ──

    def _get_pet(self) -> Any:
        if self._pet is None:
            try:
                from common.L4_0_engines.cognitive.pet_distiller import (
                    PetDistiller,
                )
                self._pet = PetDistiller.get_instance()
            except Exception as e:
                logger.warning("实时训练数据源: 桌宠蒸馏源不可用(降级): %s", e)
                self._pet = False
        return self._pet if self._pet is not False else None

    def pet_batch(self) -> Optional[Dict[str, Any]]:
        """桌宠隔线蒸馏配对批次（外部 teacher→桌宠采集→本地 student 回流，真实优先）

        复用 PetDistiller.sample_pair() 获取无条件/条件化配对 (context, text)：
        context 为条件训练头上下文（可 None），text 为教师/交互沉淀文本。
        L8：沉淀池 < min_records → None（跳过该源交给语料，防退化饿死）；空池/坏样本
        同样降级。与 glyph 对齐：不因单源问题停用整体，只作「真实优先」链上的一环。
        """
        pet = self._get_pet()
        if pet is None or not getattr(pet, "ok", False):
            return None
        try:
            pair = pet.sample_pair()
            if not pair:
                return None
            ctx, text = pair
            if not text:
                return None
            self._call_stats["pet"] += 1
            pet_batch: Dict[str, Any] = {
                "text": text[:self.max_text_len],
                "context": (ctx[:self.max_text_len] if ctx else None),
                "vision": None, "audio": None, "touch": None,
                "_source": "pet", "_simulated": False, "_kind": "pet",
            }
            return self._stamp_provenance(pet_batch)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("实时训练数据源: 桌宠蒸馏采样失败(降级): %s", str(e)[:60])
            return None

    def reflection_batch(self) -> Optional[Dict[str, Any]]:
        refl = self._get_reflection()
        if refl is None or not getattr(refl, "ok", False):
            return None
        notes = list(getattr(refl, "_notes", None) or [])
        if not notes:
            return None
        self._call_stats["reflection"] += 1
        # 结构化规律文本（最近 3 条）：目标/动作/失败类别
        recent = notes[-3:]
        parts = [
            self._clean_text(
                f"目标:{n.get('goal', '?')} 动作:{n.get('action', '?')} "
                f"失败类别:{n.get('category', '?')}"
            )
            for n in recent if isinstance(n, dict)
        ]
        text = "；".join(p for p in parts if p)
        if not text:
            return None
        refl_batch: Dict[str, Any] = {
            "text": text[:self.max_text_len],
            "vision": None, "audio": None, "touch": None,
            "_source": "reflection", "_simulated": False, "_kind": "reflection",
        }
        return self._stamp_provenance(refl_batch)

    def _get_reflection_text(self) -> Optional[str]:
        """反思经验文本（最近 3 条失败教训 → 结构化文本）

        [P84] 修复反思源架空：auto 恒走语料批次后 reflection 分支被跳过，
        本方法把反思教训作为**附加监督**注入语料批次（不替代主任务文本源）。
        反思源不可用/无 notes → None（L8，训练侧跳过附加）。
        """
        refl = self._get_reflection()
        if refl is None or not getattr(refl, "ok", False):
            return None
        notes = list(getattr(refl, "_notes", None) or [])
        if not notes:
            return None
        recent = notes[-3:]
        parts = [
            self._clean_text(
                f"目标:{n.get('goal', '?')} 动作:{n.get('action', '?')} "
                f"失败类别:{n.get('category', '?')}"
            )
            for n in recent if isinstance(n, dict)
        ]
        text = "；".join(p for p in parts if p)
        return (text[:self.max_text_len] if text else None)

    def _get_percept_ctx_text(self) -> Optional[str]:
        """[TFT-01] 感知条件化配对：感知摘要文本作 context（P87 感知条件化方向）

        读 PerceptionHud 最近一次转译的感知摘要文本快照（get_last_hud_text，
        零额外 translate 调用/零递归）。HUD 未初始化/无缓存/无 hint → None
        （L8：样本保持纯语料，零回归）。感知摘要只作**条件**，text 恒为主任务语料。
        """
        if not self.attach_percept_ctx:
            return None
        try:
            from common.L4_0_engines.cognitive.perception_hud import PerceptionHud
            hud = PerceptionHud.get_instance()
            if hud is None:
                return None
            txt = hud.get_last_hud_text()
            return (txt[:self.max_text_len] if txt else None)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("实时训练数据源: 感知摘要上下文获取失败(降级): %s", e)
            return None

    # ── 源5 自生成语料（P85 推理产物回流，门控沉淀池） ──

    def _get_sg(self) -> Any:
        if self._sg is None:
            try:
                from common.L4_0_engines.cognitive.self_generated_corpus import (
                    SelfGeneratedCorpus)
                self._sg = SelfGeneratedCorpus.get_instance()
            except Exception as e:
                logger.warning("实时训练数据源: 自生成语料源不可用(降级): %s", e)
                self._sg = False
        return self._sg if self._sg is not False else None

    def _maybe_self_generated_pair(self) -> Optional[Any]:
        """[P85] 低比例混入自生成语料配对（门控沉淀池随机取 (context, text)）

        [P87] 由原文本采样升级为配对采样：沉淀池条目可能携带 context（条件化
        上下文，如输入文本/任务目标），返回 (context, text) 供条件化训练头；
        纯文本样本 context=None → 调用方回退自身作条件。
        主任务恒走真实语料（P80-R3 纪律）；仅当 random 命中 self_generated_ratio
        且沉淀池非空时替换语料行，调用方 L10 标注 _source。池不可用 → None（L8）。
        """
        if not self.self_generated_ratio:
            return None
        sg = self._get_sg()
        if sg is None:
            return None
        if random.random() >= self.self_generated_ratio:
            return None
        try:
            return sg.sample_pair()
        except Exception as e:  # noqa: BLE001 — L8 采样失败走原语料
            logger.debug("自生成语料采样失败(降级走语料): %s", str(e)[:60])
            return None

    # ── [§48] 来源可信度标注（批次域，归入本 Mixin） ──────────────────

    @staticmethod
    def provenance_from_source(src: Any, simulated: Any = False) -> str:
        """按既有 _source/_simulated 派生 provenance（诚实归属，不静默归真实）。

        - physical/local/external/video/feedback → real_external
        - self_generated/pet/glyph/reflection/mixed → self_generated
          （mixed=语料批混入自生成行，保守整批记 self_generated）
        - none/纯 mock/未知 → untrusted
        """
        s = str(src or "")
        if bool(simulated) and s in ("", "mock", "none"):
            return PROV_UNTRUSTED
        if s in _PROV_REAL_SRC:
            return PROV_REAL
        if s in _PROV_SELF_SRC:
            return PROV_SELF
        return PROV_UNTRUSTED

    def _stamp_provenance(self, batch: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """给批次 dict 写入 provenance 标签；非 dict 原样返回（L8 零回归）。

        镜像写入共享缓冲由 `buffer_sink.enabled` 控制（默认关闭）：开启后在标注收口点
        一并镜像，自生成/不可信批次保留标签，下游按来源过滤。
        """
        if isinstance(batch, dict):
            batch["provenance"] = self.provenance_from_source(
                batch.get("_source"), batch.get("_simulated", False))
            self._maybe_mirror_to_buffer(batch)
        return batch

    def _maybe_mirror_to_buffer(self, batch: Optional[Dict[str, Any]]) -> None:
        """[§48] 可选：把 RTD 批次按 provenance 镜像进共享环形缓冲。

        默认关闭；开启后仅做派生标注后的镜像写入，不改变 RTD 独立读路径。
        自生成/不可信批次仍带标签进池，下游按来源过滤，不默认混入真实训练批。
        """
        if not getattr(self, "_sink_enabled", False) or not isinstance(batch, dict):
            return
        try:
            sink = getattr(self, "_sink", None)
            if sink is None:
                from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                    get_shared_data_buffer,
                )
                sink = get_shared_data_buffer()
                self._sink = sink
            if sink is not None:
                sink.add(batch)
        except Exception as e:  # noqa: BLE001 — 镜像失败不阻断训练取批
            logger.warning("RTD 镜像共享缓冲失败(降级): %s", str(e)[:100])
