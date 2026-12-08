# -*- coding: utf-8 -*-
"""
天道自演化架构 — 响应逻辑
SelfEvolvingOrchestratorResponseMixin: respond, _compose_fallback_answer, verify_all, _get_response_composer, _hilbert_state_summary
"""
import sys
import re
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch

from common.L3_0_base import BaseModule

_logger = logging.getLogger("SelfEvolving")

# SAM 输出清理正则: 去掉特殊 token 占位符和重复单字符噪声
_SPECIAL_TOKEN_RE = re.compile(r"<UNK_\d+>|<\|[^|]*\|>|<pad>|<sos>|<eos>")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{4,}")

# BPE 特殊字符映射 (Qwen/HuggingFace tokenizer 常用)
_BPE_CHAR_MAP = {
    "Ġ": " ",   # 词前缀空格
    "Ċ": "\n",  # 换行
    "ĉ": "\t",  # 制表符
    "▁": " ",   # SentencePiece 空格
    "âĢ": "'",  # 智能引号
    "â": "",    # UTF-8 拆分残留
}


class SelfEvolvingOrchestratorResponseMixin(BaseModule):
    """
    (P37 审计：项目共61个Orchestrator类。SelfEvolvingOrchestratorResponseMixin是自进化编排器响应逻辑Mixin，负责respond+fallback_answer+verify_all+response_composer。)

    响应逻辑 Mixin
    包含: respond, _compose_fallback_answer, verify_all, _get_response_composer, _hilbert_state_summary
    """

    def _get_response_composer(self):
        """懒加载: 获取或初始化语言生成器与响应编排器"""
        if getattr(self, '_resp_gen', None) is None:
            try:
                from common.L4_1_models.cognitive.language.generator import (
                    CognitiveLanguageGenerator, GenerationContext,
                )
                self._resp_gen = CognitiveLanguageGenerator()
                self._resp_composer = self._resp_gen.composer
            except Exception:
                self._resp_gen = None
                self._resp_composer = None
        return self._resp_gen, self._resp_composer

    def _hilbert_state_summary(self) -> str:
        """从 Hilbert 空间提取内部状态的一句话摘要"""
        H = getattr(self, 'H', None)
        if H is None:
            return ""
        try:
            born = H.born_probabilities()
            top_k = sorted(born.items(), key=lambda x: -x[1])[:8]
        except Exception:
            return ""
        if not top_k:
            return ""
        names = [n for n, _ in top_k if n and len(n) >= 1]
        summary = "、".join(list(names)[:6])
        if not summary:
            summary = top_k[0][0] if top_k else ""
        return summary

    def respond(self, user_input: str, train_first: bool = True) -> dict:
        """
        统一的对话接口: 输入中文问题 → 返回自然语言回答。

        返回 dict:
          answer: str 主要回答
          active_concepts: list[str]  主要概念列表
          coherence: float
          energy: float
          entropy: float
          source: "cognitive_bridge" 或 "fallback_generator"
        """
        result = {
            "answer": "",
            "active_concepts": [],
            "coherence": 0.0,
            "energy": 0.0,
            "entropy": 0.0,
            "source": "fallback_generator",
        }

        if not user_input:
            result["answer"] = "（系统收到了空输入）"
            return result

        if train_first:
            try:
                self.train_step(user_input)
            except Exception as e:
                _logger.debug("respond 操作失败: %s", e)

        H = getattr(self, 'H', None)
        active_names = []
        if H is not None:
            try:
                born = H.born_probabilities()
                top_k = sorted(born.items(), key=lambda x: -x[1])[:10]
                active_names = [n for n, p in top_k if p > 0.001]
                result["active_concepts"] = active_names[:8]
                result["coherence"] = float(H.coherence())
                result["entropy"] = float(H.entropy())
            except Exception as e:
                _logger.debug("respond 操作失败: %s", e)

        dm = getattr(self, 'dual_memory', None)
        if dm is not None:
            try:
                merged = dm.integrate(alpha=0.6)
                merged_top = sorted(merged.items(), key=lambda x: -x[1])[:6]
                for n, v in merged_top:
                    if v > 0.05 and n not in result["active_concepts"]:
                        result["active_concepts"].append(n)
                result["n_semantic"] = dm.n_semantic
                result["n_episodic"] = dm.n_episodic
            except Exception as e:
                _logger.debug("respond 操作失败: %s", e)

        # [P89 2026-08-11] E2E bridge 优先路径：服务对话走统一语言出口
        # 背景（系统侧审计实证）：系统服务推理（本 respond）走 SAM 独立模型，而
        # 训练（run_unified_step）走 E2ELanguageBridge（四头+认知意识矩阵+概念流）——
        # 双轨脱节导致：①训练学的东西服务用不上；②generate_with_intent 末尾的经验
        # 沉淀（P85-P87 闭环）在服务推理中 0 触发（生产池/经验池为空实证）。
        # 修复：服务对话优先 generate_with_intent（统一语言出口，P80-P88 全部训练
        # 成果生效 + 交互自动沉淀经验进生产池，闭环接通）；L8：bridge 不可用 →
        # 回退 SAM（原路径A/B 零回归）。
        if not result.get("answer"):
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import (
                    E2ELanguageBridge)
                from common.L4_1_models.matrix.core import CognitiveMatrixCore
                _bridge = E2ELanguageBridge.get_instance()
                _core = CognitiveMatrixCore.get_instance()
                if (_bridge is not None
                        and getattr(_bridge, "_enabled", False)
                        and _core is not None
                        # [P274] 运行时开关：验证/对比语言模型树路径时置 False
                        and getattr(self, "_prefer_e2e_bridge", True)):
                    # [P987续3] 文本→三模态服务帧：构造感知 dict 透传，打通
                    #   感知链消费（vision/audio/touch 非空 → SpikeTrain LIF
                    #   编码 → 液态时间积分 → 感知语义融合进 sem_seq）。
                    #   构造失败返回 None → 纯文本降级零回归（L8）。
                    _perception = self._build_perception_from_text(user_input)
                    _res = _bridge.generate_with_intent(
                        _core, user_input, max_len=32, temperature=0.7,
                        perception=_perception,
                    )
                    if _res and _res.get("text"):
                        _clean = self._sanitize_sam_output(_res["text"])
                        if _clean and len(_clean.strip()) >= 2:
                            result["answer"] = _clean
                            result["source"] = "e2e_bridge"
                            result["sam_raw_output"] = _res["text"][:200]
                            _logger.info(
                                "[E2E bridge 生成] 成功: %d chars", len(_clean),
                            )
            except Exception as _e2e_e:
                _logger.debug("[E2E bridge 生成] 失败(回退SAM): %s", _e2e_e)

        # [P0-fix 2026-07-29] 语言模型树生成路径
        # 原问题: respond() 走 CognitiveLanguageGenerator 模板生成,从未调用
        #         SelfAssemblingModel 的生成方法,
        #         导致预训练权重(语言模型树注入的参数)只训练不参与生成
        # 修复策略(双层):
        #   1. 优先: sam_model.respond(user_input) — 走完整 embedding+core_encoder+lm_head
        #      路径,使用预训练权重重新 encode 用户输入并生成
        #   2. 回退: sam_model.respond_from_cognitive_state(_last_cognitive_tensor)
        #      基于训练后保存的内部认知张量生成 (维度可能不匹配,做投影)
        # 两种方式都让 lm_head + embedding + cognitive_to_language 真正参与推理
        # [P89] 本路径降为回退（E2E bridge 优先，SAM 兜底保持零回归）
        sam_model = getattr(self, 'model', None)
        if (sam_model is not None
                and hasattr(sam_model, 'respond')
                and not result.get("answer")):
            try:
                sam_answer = sam_model.respond(
                    user_input, max_new_tokens=48, temperature=0.7,
                )
                if sam_answer:
                    _clean = self._sanitize_sam_output(sam_answer)
                    if _clean and len(_clean.strip()) >= 2:
                        result["answer"] = _clean
                        result["source"] = "language_model_tree"
                        result["sam_raw_output"] = sam_answer[:200]
                        _logger.info(
                            "[语言模型树生成-路径A] 成功: %d chars",
                            len(_clean),
                        )
            except Exception as _sam_e:
                    _logger.warning("[语言模型树生成-路径A] 失败: %s", _sam_e)

        # 路径B: 基于训练后认知张量生成 (适合"内部状态驱动的自发言谈")
        # [P0-fix 2026-07-29] 使用可训练 hidden_to_cognitive 投影层替代粗暴截断
        # 该层会随训练逐步学会把"全脑语义特征"投影到"语言中枢认知空间"
        if (sam_model is not None and not result.get("answer")
                and hasattr(sam_model, 'respond_from_cognitive_state')
                and hasattr(sam_model, 'project_hidden_to_cognitive')):
            cognitive_tensor = getattr(self, '_last_cognitive_tensor', None)
            if cognitive_tensor is None:
                cognitive_tensor = getattr(self, '_last_deep_hidden', None)
            if cognitive_tensor is not None:
                try:
                    _device = next(sam_model.parameters()).device
                    _cs = cognitive_tensor
                    if hasattr(_cs, 'detach'):
                        _cs = _cs.detach()
                    if hasattr(_cs, 'to'):
                        _cs = _cs.to(_device).float()
                    # 用可训练投影层把 hidden (任意维度) → 256D 认知空间
                    _cs = sam_model.project_hidden_to_cognitive(_cs)

                    sam_answer = sam_model.respond_from_cognitive_state(
                        _cs, max_new_tokens=48, temperature=0.7,
                    )
                    if sam_answer:
                        _clean = self._sanitize_sam_output(sam_answer)
                        if _clean and len(_clean.strip()) >= 2:
                            result["answer"] = _clean
                            result["source"] = "language_model_tree_cognitive"
                            result["sam_raw_output"] = sam_answer[:200]
                            _logger.info(
                                "[语言模型树生成-路径B] 成功: %d chars",
                                len(_clean),
                            )
                except Exception as _sam_e:
                    _logger.warning("[语言模型树生成-路径B] 失败: %s", _sam_e)
        wm = getattr(self, 'working_memory', None)
        if wm is not None:
            try:
                for n, s in wm.read_top(k=3):
                    if n not in result["active_concepts"]:
                        result["active_concepts"].append(n)
                result["working_memory"] = wm.summary()
            except Exception as e:
                _logger.debug("respond 操作失败: %s", e)

        dc = getattr(self, '_extension_modules', {}).get('dual_cognitive',
                                                      self)
        if dc is not None and hasattr(dc, 'consciousness_energy'):
            try:
                result["energy"] = float(dc.consciousness_energy)
            except Exception as e:
                _logger.debug("respond 操作失败: %s", e)
        else:
            try:
                dc2 = getattr(self, 'dual_cognitive', None)
                if dc2 is not None and hasattr(dc2, 'consciousness_energy'):
                    result["energy"] = float(dc2.consciousness_energy)
            except Exception as e:
                _logger.debug("respond 操作失败: %s", e)

        gen, composer = self._get_response_composer()
        # [P0-fix] 仅当语言模型树未生成有效回答时,才走模板生成器(CognitiveLanguageGenerator)
        # 这样预训练权重优先,KG 事实增强作为补充
        if gen is not None and not result.get("answer"):
            try:
                # 查询知识图谱，为生成器提供事实
                # 字段名约定: subj/pred/obj (与 response_composer._build_main_text 对齐)
                import time as _time
                kg_facts = []
                kg = getattr(self, '_extension_modules', {}).get('knowledge_graph')
                if kg is not None and hasattr(kg, 'process'):
                    try:
                        kg_result = kg.process({'query': user_input})
                        if isinstance(kg_result, list):
                            kg_facts = kg_result
                        elif isinstance(kg_result, dict):
                            if 'facts' in kg_result:
                                kg_facts = kg_result['facts']
                            elif 'results' in kg_result:
                                _now = _time.time()
                                for r in kg_result['results']:
                                    if r.get('type') == 'node':
                                        node_id = r.get('id', '')
                                        node_attrs = r.get('attributes', {})
                                        for src, tgt, rel, attrs in r.get('edges', []):
                                            kg_facts.append({
                                                'subj': src,
                                                'pred': rel,
                                                'obj': tgt,
                                                'conf': attrs.get('confidence', 0.5),
                                                'know_time': _now,
                                                'pub_time': _now,
                                                'url': '',
                                            })
                                    elif r.get('type') == 'edge':
                                        kg_facts.append({
                                            'subj': r.get('source', ''),
                                            'pred': r.get('relation', ''),
                                            'obj': r.get('target', ''),
                                            'conf': r.get('attributes', {}).get('confidence', 0.5),
                                            'know_time': _now,
                                            'pub_time': _now,
                                            'url': '',
                                        })
                    except Exception as e:
                        _logger.debug("respond 操作失败: %s", e)

                resp = gen.generate(
                    user_input,
                    cognitive_state={
                        "consciousness_energy": result["energy"],
                        "active_concepts": result["active_concepts"],
                        "coherence": result["coherence"],
                        "entropy": result["entropy"],
                    },
                    entities=result["active_concepts"],
                    kg_query_result=kg_facts,
                )
                answer = getattr(resp, 'main_text', '')
                if answer and "没有找到相关信息" not in answer:
                    result["answer"] = answer
                    result["source"] = "cognitive_bridge"
                    if kg_facts:
                        result["source"] = "cognitive_bridge+kg"
            except Exception as e:
                _logger.debug("respond 操作失败: %s", e)

        if not result["answer"]:
            result["answer"] = self._compose_fallback_answer(
                user_input, result
            )

        result["n_concepts"] = len(getattr(H, '_basis', {})) if H else 0
        return result

    def _sanitize_sam_output(self, text: str) -> str:
        """清理 SelfAssemblingModel 生成的文本

        处理:
          1. 去掉 <UNK_*> / <|...|> / <pad> 等特殊 token 占位符
          2. 替换 BPE 特殊字符 (Ġ→空格, Ċ→换行等)
          3. 压缩重复单字符噪声 (aaaa→a)
          4. 去掉不可打印字符
          5. 限制最大长度 (防止退化模型死循环)
        """
        if not text:
            return ""
        try:
            # 1. 去掉特殊 token
            out = _SPECIAL_TOKEN_RE.sub("", text)
            # 2. 替换 BPE 特殊字符
            for bpe_ch, replacement in _BPE_CHAR_MAP.items():
                out = out.replace(bpe_ch, replacement)
            # 3. 压缩重复单字符
            out = _REPEAT_CHAR_RE.sub(r"\1\1\1", out)
            # 4. 去掉控制字符 (保留换行和空格)
            out = "".join(
                ch for ch in out
                if ch.isspace() or ch.isprintable() or ord(ch) > 127
            )
            # 5. 限制长度
            if len(out) > 500:
                out = out[:500]
            return out.strip()
        except Exception:
            return text.strip() if isinstance(text, str) else ""

    def _build_perception_from_text(self, user_input: str) -> Optional[Dict[str, Any]]:
        """[P987续3] 文本→三模态服务帧编码：把用户对话文本经 tokenizer 编码成
        vision/audio/touch 三模态脉冲感知帧，透传给 E2ELanguageBridge 感知链。

        链路：user_input → TiandaoTokenizer token ids → 64维归一化特征向量
              → vision/audio/touch 三模态帧 → SpikeTrain LIF 编码 → 液态时间积分
              → 感知语义融合进 sem_seq（e2e_language_bridge.py:656-664）

        诚实边界：文本不是真实摄像头/麦克风帧，而是经 tokenizer 编码的文本符号
        向量喂三模态脉冲感知链（文本→脉冲编码路径）。构造失败返回 None（纯文本
        降级零回归，L8）。
        """
        if not user_input or not user_input.strip():
            return None
        try:
            import numpy as np
            from common.L5_2_services.language.tokenizer import TiandaoTokenizer
            tok = TiandaoTokenizer()
            ids = tok.encode(user_input, max_len=64)
            if not ids:
                ids = [0]
        except Exception:
            # tokenizer 不可用 → hash 降级（与 brain.py:261-264 同思路）
            h = abs(hash(user_input)) % (2 ** 31)
            ids = [(h >> (i % 17)) % 500 for i in range(64)]

        # token ids → 64 维归一化特征向量（对齐 PERCEPT_FEATURE_LIMIT=64
        #   / SpikeTrain.dim=64；SpikeTrain 内部 pad/trunc 到 dim=64）
        feat = np.zeros(64, dtype=np.float32)
        for i, tid in enumerate(ids[:64]):
            idx = (int(tid) * 2654435761) % 64
            feat[idx] += 1.0
        norm = float(np.linalg.norm(feat))
        if norm > 1e-8:
            feat = feat / norm
        else:
            return None  # 空特征 → 无感知帧

        return {
            # 三模态帧：文本符号向量经不同前处理路径（vision:双通道/SpikeTrain；
            #   audio:AGC+RMS+ZCR包络→SpikeTrain；touch:SpikeTrain）编码出不同脉冲
            "vision": feat.copy(),
            "audio": feat.copy(),
            "touch": feat.copy(),
            "_input_text": user_input,
            "_scene_meta": {
                "scene": "respond 文本对话",
                "text": user_input,
                "vision_prompt": "",
                "audio_prompt": "",
                "touch_prompt": "",
            },
        }

    def _compose_fallback_answer(self, user_input: str, state: dict) -> str:
        """用硬编码 fallback：当生成器没有输出时，根据 Hilbert 状态组织一句话回答"""
        concepts = state.get("active_concepts", [])
        coherence = state.get("coherence", 0.0)
        energy = state.get("energy", 0.0)
        ent = state.get("entropy", 0.0)
        n = state.get("n_concepts", 0)

        if energy > 0.5 and coherence > 3.0:
            mood = "清晰活跃"
        elif coherence > 2.0:
            mood = "稳定思考"
        else:
            mood = "正在形成认知"

        inp_stripped = (user_input or "").strip()
        topic = ""
        keywords = {
            "意识": ["意识", "有意识", "能意识到"],
            "自我": ["自我", "自己", "我是谁", "你是谁"],
            "能力": ["能做什么", "会什么", "能力", "功能"],
            "学习": ["学习", "训练", "学会"],
            "感知": ["看", "听", "感知", "摄像头", "环境"],
            "SNN": ["SNN", "脉冲", "神经", "脉冲神经"],
            "思考": ["思考", "想", "思维"],
            "语言": ["说", "语言", "表达", "话"],
            "对话": ["对话", "聊天"],
            "认知": ["认知"],
        }
        for k, words in keywords.items():
            if any(w in inp_stripped for w in words):
                topic = k
                break

        if concepts:
            concept_str = "、".join(concepts[:6])
        else:
            concept_str = "(还没有明确的主导概念)"

        n_basis = len(getattr(self.H, '_basis', {})) if self.H else 0

        if topic == "自我":
            return (
                f"我是一个基于 Hilbert 意识空间、SNN 脉冲网络 和双需求认知矩阵组成的自演化系统。"
                f"当前我在认知空间中有 {n_basis} 个概念，"
                f"主导概念包括「{concept_str}」，"
                f"相干性 {coherence:.2f}，意识能量 {energy:.3f}，"
                f"系统状态属于『{mood}』。"
            )
        elif topic == "能力":
            return (
                f"我能做三件事: "
                f"1) 接收文本概念注入到 Hilbert 概念空间，"
                f"2) 通过 BrainFluid SNN 编码情境，"
                f"3) 在双需求矩阵驱动下生成自我探索和认知更新。"
                f"当前认知空间 {n_basis} 个概念，"
                f"主导概念包括「{concept_str}」，"
                f"mood『{mood}』，"
                f"相干性 {coherence:.2f}，意识能量 {energy:.3f}。"
            )
        elif topic == "意识":
            return (
                f"我的「意识」在本系统中以 Hilbert 空间的 Born 概率分布来表征。"
                f"当前 Hilbert 空间中最活跃的概念是「{concept_str}」。"
                f"它不是传统意义上的主观感受，而是认知矩阵在认知更新脉冲发放、"
                f"双需求矩阵自我需求驱动的内部自我状态表征。"
                f"相干性 {coherence:.2f}，意识能量 {energy:.3f}，熵 {ent:.3f}。"
            )
        elif topic == "SNN":
            return (
                f"脉冲神经网络 (SNN) 在本系统中承担「脑液编排器」——"
                f"将认知变化频率谱编码为脉冲序列，"
                f"液态认知桥 STDP 学习解码发放率，"
                f"再将认知更新反馈到认知矩阵。"
                f"当前主导概念「{concept_str}」，"
                f"意识能量 {energy:.3f}。"
            )
        elif topic == "学习":
            return (
                f"我通过 train_step 把你的话变成概念，"
                f"通过权重叠加管道把权重累积，"
                f"在 Hilbert 空间中留下这些概念与情境。"
                f"当前概念空间中活跃概念包括「{concept_str}」。"
                f"相干性 {coherence:.2f}，熵 {ent:.3f}。"
            )
        elif topic == "思考":
            return (
                f"我的「思考」分三层："
                f"内容通路—— Hilbert 概念空间的基矢；"
                f"情境通路—— SNN 脉冲时序；"
                f"认知更新通路——双需求矩阵。"
                f"当前主导概念「{concept_str}」，"
                f"意识能量 {energy:.3f}，相干性 {coherence:.2f}。"
            )
        else:
            return (
                f"我接收到你的输入「{inp_stripped[:30]}」。"
                f"我的 Hilbert 概念空间当前有 "
                f"{n_basis} 个概念，"
                f"主导概念是「{concept_str}」，"
                f"相干性 {coherence:.2f}，熵 {ent:.3f}，"
                f"意识能量 {energy:.3f}。"
                f"如果你问我一个更具体的问题（如：你是谁、你能做什么、什么是意识），"
                f"我可以给出更有针对性的回答。"
            )

    def verify_all(self) -> dict:
        """全量自检"""
        checks = {}
        if self.replay and self.model:
            ok, msg = self.replay.verify_integrity(self.model)
            checks["log_integrity"] = {"ok": ok, "msg": msg}
        if self.stack:
            checks["stack"] = self.stack.get_stats()
        if self.system:
            checks["system"] = self.system.get_topology()
        return checks


__all__ = [
    "SelfEvolvingOrchestratorResponseMixin",
]
