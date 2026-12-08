# -*- coding: utf-8 -*-
"""
CognitiveMatrixCore 概念解码器 Mixin — P168 代码长度治理提取

从 matrix/core.py 提取：
  - _find_pretrained_weights / _build_concept_decoder
  - _init_concept_decoder_knowledge / _register_concept_decoder_to_inference_backend
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger("CognitiveMatrixCore")


def _vocab_capacity() -> int:
    """[P168 提取补全] 概念流解码器词表容量（与 core.py 同源，统一委托 vocab_config）"""
    from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
    return get_vocab_capacity()


class MatrixConceptDecoderMixin:
    """认知矩阵概念解码器 Mixin：预训练权重查找 + 解码器构建 + 知识初始化 + 推理后端注册"""

    def _find_pretrained_weights(self, project_root: str) -> Optional[str]:
        """[P118-修复] 多候选路径查找预训练权重，按优先级回退。

        优先级：
        1. data/weights/migrated/unified_model.safetensors（统一迁移权重）
        2. data/checkpoints/concept_decoder_e2e_trained.pt（概念解码器专用）
        3. data/checkpoints/freq_prob_decoder_*.pt（频率概率解码器，取最新）
        4. data/checkpoints/tiandao_step*.pt（全模型checkpoint，取最新）

        返回第一个存在的路径，全部缺失返回 None。
        """
        import glob
        candidates = [
            os.path.join(project_root, 'data', 'weights', 'migrated', 'unified_model.safetensors'),
            os.path.join(project_root, 'data', 'checkpoints', 'concept_decoder_e2e_trained.pt'),
        ]
        # 频率概率解码器（取最新修改的）
        freq_glob = os.path.join(project_root, 'data', 'checkpoints', 'freq_prob_decoder_*.pt')
        freq_files = sorted(glob.glob(freq_glob), key=os.path.getmtime, reverse=True)
        if freq_files:
            candidates.append(freq_files[0])
        # 全模型checkpoint（取最新修改的）
        tiandao_glob = os.path.join(project_root, 'data', 'checkpoints', 'tiandao_step*.pt')
        tiandao_files = sorted(glob.glob(tiandao_glob), key=os.path.getmtime, reverse=True)
        if tiandao_files:
            candidates.append(tiandao_files[0])

        for p in candidates:
            if os.path.exists(p):
                logger.info("找到预训练权重: %s", p)
                return p
        logger.warning("所有候选预训练权重路径均缺失: %s", candidates)
        return None

    def _build_concept_decoder(self, pretrained_path: Optional[str],
                               state_dim: int) -> Any:
        """[补丁41] 配置驱动解码器骨架：unified_training.yaml concept_decoder.type
        lstm（现有）/ transformer（decoder-only GPT 式，transformer_layers 可叠层）
        / freq_prob（频率-概率增强四头，2026-08-29 新增）；
        L8：配置缺失/异常 → LSTM 回退不 crash。知识底座归一化注入统一走
        _init_concept_decoder_knowledge（LSTM/Transformer/freq_prob 共用 embedding/lm_head 约定）。
        """
        from .concept_decoder import ConceptStreamDecoder
        kw = dict(vocab_size=_vocab_capacity(), embed_dim=128, hidden_dim=256,
                  state_dim=state_dim * 2, num_layers=1,
                  pretrained_path=pretrained_path)
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _c = load_yaml_config(
                "services_training_unified_unified_training", required=False) or {}
            if _c:
                _cc = _c.get("concept_decoder") or {}
                # [P48-R30] 解码器扩容配置驱动：embed_dim/hidden_dim 由 yaml 提供，
                # 缺省 128/256（零回归）；L8：解析失败保持默认不 crash。
                kw["embed_dim"] = max(64, int(_cc.get("embed_dim", 128) or 128))
                kw["hidden_dim"] = max(128, int(_cc.get("hidden_dim", 256) or 256))
                _dec_type = str(_cc.get("type", "lstm")).lower()
                if _dec_type == "transformer":
                    from .concept_decoder_tf import ConceptStreamDecoderTransformer
                    kw["num_layers"] = max(1, int(_cc.get("transformer_layers", 1)))
                    logger.info("[补丁41] 概念流解码器 → Transformer（%d 层，decoder-only，"
                                "embed=%d, hidden=%d）",
                                kw["num_layers"], kw["embed_dim"], kw["hidden_dim"])
                    return ConceptStreamDecoderTransformer(**kw)
                elif _dec_type == "freq_prob":
                    # [2026-08-29] 频率-概率增强四头概念流解码器
                    # 保留概念状态管理(state_projection+state_gate)，用四头替代LSTM
                    from common.L4_1_models.integrations.freq_prob_concept_decoder import (
                        FreqProbConceptStreamDecoder
                    )
                    _d_model = int(_cc.get("d_model", 512) or 512)
                    _num_heads = int(_cc.get("num_heads", 8) or 8)
                    decoder = FreqProbConceptStreamDecoder(
                        vocab_size=kw["vocab_size"],
                        embed_dim=kw["embed_dim"],
                        d_model=_d_model,
                        d_k=max(16, _d_model // _num_heads),
                        num_heads=_num_heads,
                        state_dim=state_dim * 2,
                        dropout=float(_cc.get("dropout", 0.1) or 0.1),
                        pretrained_path=pretrained_path,
                    )
                    logger.info(
                        "[freq_prob] 概念流解码器 → 频率-概率增强四头"
                        "（d_model=%d, heads=%d, vocab=%d, 状态管理=保留, "
                        "频率编码=启用, 概率编码=启用, ASR-TTS闭环=启用）",
                        _d_model, _num_heads, kw["vocab_size"])
                    return decoder
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[补丁41] 解码器装配降级（LSTM 回退）: %s", e)
        return ConceptStreamDecoder(**kw)

    def _init_concept_decoder_knowledge(self) -> None:
        """[补丁40][P94] 知识底座注入（配置驱动选词表）

        qwen_bpe 模式 → knowledge_extracted_decoder.pt (151665,128)；
        char 模式（P94 词表收敛回归）→ char_2048_knowledge.pt (2048,128，
        2026-08-05 BPE→char 子词行平均聚合产物，已 L2 归一化 ×0.1；
        本函数统一再归一化 ×embed_dim^0.5，只留语义方向）。

        L8：文件缺失/形状不匹配/异常 → 保持随机初始化（不 crash），log 说明。
        """
        try:
            if getattr(self, "concept_decoder", None) is None:
                return
            emb = getattr(self.concept_decoder, "embedding", None)
            if emb is None or not hasattr(emb, "weight"):
                return
            proj_root = os.path.abspath(
                os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
            # [P94] 词表模式 → 知识底座文件（char 模式用 2048 聚合底座）
            mode = "char"
            try:
                import yaml as _yaml
                # [P327] 词表配置默认路径（已迁入 model/ 子目录）；优先走路由
                _lvc_path = os.path.join(proj_root, "configs", "model",
                                         "language_vocab.yaml")
                try:
                    from common.L3_0_base.config.config_router import (
                        get_config_path as _get_cfg)
                    _lvc_path = _get_cfg("language_vocab", required=False) or _lvc_path
                except Exception as e:  # noqa: BLE001 — L8 路由不可用保留默认
                    logger.debug("_init_concept_decoder_knowledge 执行失败: %s", e)
                if os.path.exists(_lvc_path):
                    with open(_lvc_path, "r", encoding="utf-8") as _f:
                        _lvc = _yaml.safe_load(_f) or {}
                    mode = str((_lvc.get("vocab") or {}).get("mode", "char")
                               ).lower()
            except Exception as _e:  # noqa: BLE001 — L8
                logger.warning("[P94] 词表模式读取降级（char 缺省）: %s", _e)
            kname = ("knowledge_extracted_decoder.pt"
                     if mode == "qwen_bpe" else "char_2048_knowledge.pt")
            kpath = os.path.join(proj_root, 'data', 'checkpoints', kname)
            if not os.path.exists(kpath):
                # [自身权重对齐 2026-09-10] 知识底座缺失 → 回退 refined 自身词嵌入
                # （embedding.wnpz，经 pipeline 裁到当前 vocab 后注入），仍无则随机。
                logger.warning("[P94] 知识底座缺失，回退 refined 自身词嵌入: %s", kpath)
                try:
                    from common.L2_0_tools.modeling.weights.pipeline.apply_wnpz import (
                        inject_embedding_into,
                    )
                    _r = inject_embedding_into(self.concept_decoder, proj_root)
                    if _r.get("injected"):
                        logger.info("[P94→refined] 自身词嵌入已注入: %s (%s)",
                                    _r.get("key"), _r.get("reason"))
                    else:
                        logger.warning("[P94→refined] 自身词嵌入不可用（保持随机）: %s",
                                       _r.get("reason"))
                except Exception as _ie:  # noqa: BLE001 — L8
                    logger.warning("[P94→refined] 自身词嵌入注入降级（保持随机）: %s", _ie)
                return
            data = torch.load(kpath, map_location='cpu')
            w = data.get('embedding.weight')
            if w is None or tuple(w.shape) != tuple(emb.weight.shape):
                logger.warning("[补丁40] 知识底座形状不匹配（跳过，随机初始化）: %s vs %s",
                               tuple(w.shape) if w is not None else None,
                               tuple(emb.weight.shape))
                return
            with torch.no_grad():
                # [补丁40 修复] 知识向量单位归一化：Qwen embedding 行模长编码了源语料
                # 词频（高频英文子词模长大），tied 初始化 lm_head 会保留该模长偏差 →
                # 生成采样被高模长 token 主导（200 步实证输出纯 ASCII 垃圾 "\n//&);"）。
                # 归一化消除模长偏差只留语义方向（余弦相似度），词频校准交由训练学习。
                w = F.normalize(w, dim=-1) * (emb.embedding_dim ** 0.5)
                emb.weight.data.copy_(w)
                head = getattr(self.concept_decoder, 'lm_head', None)
                if head is not None and hasattr(head, 'weight') \
                        and tuple(head.weight.shape) == tuple(w.shape):
                    head.weight.data.copy_(w)  # tied 初始化近似（归一化后无模长偏差）
            logger.info("[补丁40] 知识底座已注入解码器（归一化）: embedding/lm_head %s",
                        tuple(w.shape))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[补丁40] 知识底座初始化降级（保持随机）: %s", e)

    def _register_concept_decoder_to_inference_backend(self) -> None:
        """P1-1: 将 concept_decoder 注册到 OpenVINO 推理调度器

        创建 ConceptDecoderStepWrapper（单输入封装），注册到 InferenceDispatcher。
        注册后 concept_decoder.generate() 会优先走 NPU/GPU 推理路径。
        失败时静默降级到 PyTorch CPU（不影响系统启动）。

        [2026-08-29] freq_prob版解码器跳过OpenVINO注册（无ConceptDecoderStepWrapper），
        直接使用PyTorch路径，四头Transformer可利用Intel Arc GPU。
        """
        # freq_prob版解码器不支持OpenVINO单步封装，跳过
        if hasattr(self.concept_decoder, 'forward_compat'):
            logger.info(
                "P1-1: freq_prob概念流解码器跳过OpenVINO注册"
                "（使用PyTorch+Intel Arc GPU路径）")
            return

        try:
            from common.L4_0_engines.inference import get_inference_dispatcher
            from .concept_decoder import ConceptDecoderStepWrapper

            dispatcher = get_inference_dispatcher()
            wrapper = ConceptDecoderStepWrapper(self.concept_decoder)

            # 注册到推理调度器
            # input_shape = (1, packed_in_dim)
            packed_in_dim = wrapper.packed_in_dim
            ok = dispatcher.register(
                'concept_decoder_step',
                wrapper,
                input_shape=(1, packed_in_dim),
            )

            if ok:
                # 注入到 concept_decoder，供 generate() 使用
                # 用 object.__setattr__ 绕过 nn.Module.__setattr__，避免 wrapper 被注册为子模块导致 eval() 递归
                object.__setattr__(self.concept_decoder, '_ov_dispatcher', dispatcher)
                object.__setattr__(self.concept_decoder, '_ov_wrapper', wrapper)
                backend_device = dispatcher._backends.get('concept_decoder_step', None)
                device_name = getattr(backend_device, 'device', 'unknown')
                logger.info(
                    "P1-1: concept_decoder 已注册到推理调度器 (设备=%s, packed_in=%d)",
                    device_name, packed_in_dim
                )
            else:
                logger.warning("P1-1: concept_decoder 注册推理调度器失败，将使用 PyTorch CPU")
        except Exception as e:
            logger.debug("P1-1: concept_decoder 注册推理后端失败（降级到 PyTorch CPU）: %s", e)
