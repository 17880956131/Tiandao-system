# -*- coding: utf-8 -*-
"""
天道自演化架构 — 训练逻辑
SelfEvolvingOrchestratorTrainerMixin: train_step, save_checkpoint, _replay_weights_from_log
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.training.self.evolving.orchestrator.trainer_step import SelfEvolvingOrchestratorStepMixin
import sys
import time
import threading
import random
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from collections import OrderedDict as OrdDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline import TrainingLogReplay
except ImportError:
    TrainingLogReplay = None  # type: ignore

_logger = logging.getLogger("SelfEvolving")



from common.L2_0_tools.training.self.evolving.orchestrator.trainer_web_mixin import TrainerWebMixin
from common.L2_0_tools.training.self.evolving.orchestrator.trainer_checkpoint_mixin import TrainerCheckpointMixin

class SelfEvolvingOrchestratorTrainerMixin(TrainerCheckpointMixin, TrainerWebMixin, SelfEvolvingOrchestratorStepMixin, ToolBase):
    """
    (P37 审计：项目共61个Orchestrator类。SelfEvolvingOrchestratorTrainerMixin是自进化编排器训练逻辑Mixin(L2)，负责train_step+save_checkpoint+权重日志重放。注意：此Mixin位于L2工具层而非L5服务层。)

    训练逻辑 Mixin
    包含: train_step, save_checkpoint, _replay_weights_from_log
    """

    def _get_perf_monitor(self):
        """惰性初始化 PerformanceMonitor"""
        if not hasattr(self, '_perf_monitor'):
            try:
                from common.L2_0_tools.training.train_system.performance_monitor import PerformanceMonitor
                self._perf_monitor = PerformanceMonitor(window_size=50)
            except Exception:
                self._perf_monitor = None
        return self._perf_monitor

    def _get_tensor_pool(self):
        """惰性初始化 TensorPool"""
        if not hasattr(self, '_tensor_pool'):
            try:
                from common.L2_0_tools.training.train_system.tensor_pool import TensorPool
                # [P899 修复] tensor_pool 独立容量（performance.tensor_pool.max_memory_gb，
                # 默认 1.0）——不再继承 performance.max_memory_gb（训练总基准 12GB，
                # 训练 tick 内模型+12GB 池叠加实测击穿 97% 濒临 OOM）。池仅作小缓存，
                # 训练段结束由 _release_train_caches 释放。
                _perf_cfg = getattr(self, '_yaml_config', {}).get('performance', {}) or {}
                _max_mem_gb = (_perf_cfg.get('tensor_pool', {}) or {}).get(
                    'max_memory_gb', 1.0)
                self._tensor_pool = TensorPool(max_memory_gb=_max_mem_gb)
            except Exception:
                self._tensor_pool = None
        return self._tensor_pool

    def _get_memory_monitor(self):
        """惰性初始化 MemoryMonitor"""
        if not hasattr(self, '_memory_monitor'):
            try:
                from common.L2_0_tools.training.train_system.memory_monitor import MemoryMonitor
                self._memory_monitor = MemoryMonitor(sample_interval=2.0)
                self._memory_monitor.start()
            except Exception:
                self._memory_monitor = None
        return self._memory_monitor

    def _init_gradient_checkpointing(self):
        """初始化梯度检查点配置"""
        try:
            from common.L2_0_tools.training.train_system.gradient_checkpoint import (
                GradientCheckpointManager,
                apply_checkpointing
            )

            cfg = getattr(self, '_yaml_config', {}).get('performance', {}).get('gradient_checkpointing', {})
            enabled = cfg.get('enabled', False)
            checkpoint_layers = cfg.get('checkpoint_layers', [])

            if enabled and hasattr(self, 'model') and self.model is not None:
                manager = GradientCheckpointManager()
                manager.enable()

                apply_checkpointing(self.model, manager, checkpoint_layers)

                _logger.info("[梯度检查点] 已启用，覆盖 %s 层",
                            "全部" if not checkpoint_layers else len(checkpoint_layers))
        except Exception as e:
            _logger.warning("[梯度检查点] 初始化失败: %s", e)

    def _get_amp_context(self):
        """惰性初始化 AMPContext

        [P748 第2档] 权威门控 = configs/services/training/amp_governance.yaml 的
        enabled（默认关）。该文件缺失时回退 performance.amp.enabled（向后兼容）。
        前向 autocast（trainer_step.py）与 backward/step（本类 L281+）共用本对象，
        保证 forward/backward 门控一致。
        """
        if not hasattr(self, '_amp_context'):
            try:
                from common.L2_0_tools.training.train_system.amp_context import AMPContext
                perf_cfg = getattr(self, '_yaml_config', {}).get('performance', {})
                amp_enabled = perf_cfg.get('amp', {}).get('enabled', False)
                # [P748 第2档] 专属治理文件为权威门控（默认关）；缺省回退 performance.amp
                try:
                    from common.L2_0_tools.config.config_router import load_yaml_config
                    _gov = load_yaml_config("amp_governance", required=False) or {}
                    amp_enabled = bool(_gov.get('enabled', amp_enabled))
                except Exception as e:
                    _logger.warning("_get_amp_context 操作失败: %s", e)
                self._amp_context = AMPContext(enabled=amp_enabled)
                if amp_enabled:
                    _logger.info("[AMP] 已启用: %s", self._amp_context.get_stats())
            except Exception:
                self._amp_context = None
        return self._amp_context

    def _get_text_cache(self):
        """惰性初始化文本数据缓存"""
        if not hasattr(self, '_text_cache'):
            try:
                from common.L2_0_tools.training.train_system.data_prefetcher import DataCache
                self._text_cache = DataCache(max_size=500, max_memory_mb=50.0)
            except Exception:
                self._text_cache = None
        return self._text_cache

    def _get_kg_learning(self):
        """惰性初始化知识图谱学习集成器"""
        if not hasattr(self, '_kg_learning'):
            try:
                from common.L2_0_tools.training.train_system.kg_learning import (
                    create_training_kg_integration,
                )

                perf_cfg = getattr(self, '_yaml_config', {}).get('performance', {})
                self._kg_learning = create_training_kg_integration(perf_cfg)
                if self._kg_learning.enabled:
                    _logger.info("[KG学习] 已启用")
            except Exception:
                self._kg_learning = None
        return self._kg_learning

    def _get_brain_soul(self):
        """惰性获取 BrainSoul 单例（全脑认知意识模型 — 魂）"""
        if not hasattr(self, '_brain_soul_trainer'):
            try:
                from whole_brain.interfaces.brain_soul import BrainSoul
                soul = BrainSoul()
                if soul.is_awake and soul.assembler is not None:
                    self._brain_soul_trainer = soul
                    _logger.info("[全脑训练] BrainSoul 已接入，魂处于觉醒态")
                else:
                    self._brain_soul_trainer = None
                    _logger.debug("[全脑训练] BrainSoul 未觉醒，回退到语言组件模式")
            except Exception as e:
                self._brain_soul_trainer = None
                _logger.debug("[全脑训练] BrainSoul 接入失败: %s", e)
        return self._brain_soul_trainer

    def _is_whole_brain_training_enabled(self) -> bool:
        """检查全脑训练模式是否启用（配置开关 + BrainSoul 可用）"""
        _wb_cfg = getattr(self, '_yaml_config', {}).get('whole_brain_training', {})
        _enabled = bool(_wb_cfg.get('enabled', False))
        if not _enabled:
            return False
        return self._get_brain_soul() is not None

    def _whole_brain_forward(self, tokens, target, sensory_ctx=None,
                             audio_ctx=None, touch_ctx=None, extra_feats=None,
                             collect_extra_feats: bool = False):
        """全脑前向 — 通过 BrainSoul 走全脑认知信息流 + 语言组件前向

        梯度流策略（语言模型冻结时也有效）：
          1. 语言组件前向 → hidden/loss（冻结时无梯度）
          2. hidden.detach() 输入全脑信息流 → 认知/意识模块计算 → 深度特征（有梯度）
          3. 深度特征融合回 hidden → hidden_fused（有梯度）
          4. lm_head(hidden_fused) → logits（有梯度）→ loss（有梯度）
          5. backward 时梯度从 loss → logits → hidden_fused → 全脑可训练模块

        [2026-08-19 全脑梯度统一计算图] extra_feats: Optional[List[(name, tensor)]]
          BrainTrainChain 可训练组件输出（外部特征），追加进深度特征融合集合——
          语言 CE loss 的梯度经 hidden_fused 反向贯穿这些外部组件（语言梯度
          流向所有方向，GWT 哲学）。None/空 → 零回归。

        Returns:
            (logits, hidden, loss, wb_state) 元组
            失败时返回 (None, None, None, None)，调用方应回退到语言组件模式
        """
        soul = self._get_brain_soul()
        if soul is None or soul.assembler is None:
            return None, None, None, None

        try:
            assembler = soul.assembler
            reg = assembler._reg

            # Step 1: 获取语言组件实例，执行 lm_forward
            lang_model = None
            try:
                regions = assembler._regions
                lang_region = regions.get('language_system')
                if lang_region is not None:
                    lang_model = lang_region.components.get('self_assembling_model')
                if lang_model is None:
                    lang_model = getattr(reg, '_instances', {}).get('self_assembling_model')
            except Exception:
                lang_model = None

            if lang_model is None:
                _logger.debug("[全脑训练] 未找到语言组件实例，回退")
                return None, None, None, None

            if not hasattr(lang_model, 'lm_forward'):
                _logger.debug("[全脑训练] 语言组件无 lm_forward 方法，回退")
                return None, None, None, None

            # [2026-08-20 运行效率 XPU] 输入设备跟随模型：orchestrator 的
            # lang_model 未随主链迁移（主链 bridge 经 _place_bridge 已迁 XPU），
            # 调用方若把 tokens 迁移到 self._device（xpu）会与 CPU 模型
            # 不匹配（实测 index_select: index on xpu vs other on cpu →
            # 全脑前向异常 → wb_loss=None → 全脑协同在 XPU 退化）。
            # 统一跟随 lang_model 实际设备：CPU 下 .to 为 no-op 零回归。
            # 注：函数内 locals() 赋值为快照无效（首版踩坑），必须显式赋值。
            try:
                _lm_dev = next(lang_model.parameters()).device
                if tokens is not None and getattr(tokens, "device", None) != _lm_dev:
                    tokens = tokens.to(_lm_dev)
                if target is not None and getattr(target, "device", None) != _lm_dev:
                    target = target.to(_lm_dev)
                if (sensory_ctx is not None
                        and getattr(sensory_ctx, "device", None) != _lm_dev):
                    sensory_ctx = sensory_ctx.to(_lm_dev)
                if (audio_ctx is not None
                        and getattr(audio_ctx, "device", None) != _lm_dev):
                    audio_ctx = audio_ctx.to(_lm_dev)
                if (touch_ctx is not None
                        and getattr(touch_ctx, "device", None) != _lm_dev):
                    touch_ctx = touch_ctx.to(_lm_dev)
            except Exception as _de:  # noqa: BLE001 — L8 对齐失败保持原输入
                _logger.debug("[全脑训练] 输入设备对齐失败(保持原状): %s", _de)

            # 语言前向（脑区13 language_system）
            # [音频桥 2026-11-10] return_aux=True 取回 audio_mel_adapter 的实时嵌入
            # （live 图）供音—义对齐；旧签名不兼容时一次性回退，不影响既有调用方。
            _lm_aux = {}
            try:
                logits_lang, hidden_lang, _lm_aux = lang_model.lm_forward(
                    tokens,
                    sensory_context=sensory_ctx,
                    audio_context=audio_ctx,
                    consciousness_state=None,
                    return_hidden=True,
                    return_aux=True,
                )
            except TypeError as _sig_err:
                _logger.debug("[音频桥] lm_forward 不支持 return_aux，回退旧签名: %s",
                              str(_sig_err)[:80])
                logits_lang, hidden_lang = lang_model.lm_forward(
                    tokens,
                    sensory_context=sensory_ctx,
                    audio_context=audio_ctx,
                    consciousness_state=None,
                    return_hidden=True
                )

            # Step 2: 构造全脑感知输入，调用 BrainSoul.think()
            # 注意：用 hidden_lang.detach() 切断语言模型到认知模块的梯度，
            # 让认知模块有自己独立的计算图，梯度从融合点反向传播
            # [2026-08-20 防御隔离] detach().clone() 而非 detach()：detach 是
            # 视图（共享底层存储），think 内部若对 perception["hidden"] 做
            # inplace 写会改 hidden_lang 底层 buffer → 融合图 backward 版本
            # 不匹配（AsStrided inplace 崩溃候选）。clone 复制数据，think 的
            # 写只影响感知副本，与 hidden_lang 完全隔离。
            perception = {
                "tokens": tokens.detach(),
                "target": target.detach(),
                "hidden": (hidden_lang.detach().clone()
                           if isinstance(hidden_lang, torch.Tensor) else hidden_lang),
                "logits": (logits_lang.detach().clone()
                           if isinstance(logits_lang, torch.Tensor) else logits_lang),
            }
            if sensory_ctx is not None:
                perception["vision"] = sensory_ctx
            if audio_ctx is not None:
                perception["audio"] = audio_ctx
            if touch_ctx is not None:
                perception["touch"] = touch_ctx

            wb_result = soul.think(perception)
            wb_state = wb_result.get("state", {}) if wb_result else {}

            # [2026-08-20 collect_after_think] 在 think 之后、融合之前内部收集
            # BrainTrainChain 组件输出（根治共享实例 inplace 图改写崩溃）：
            # 链组件与 orchestrator 组件共享实例（实测同 [256,128] 缓冲 version
            # 被 think 重跑改写 200+ 次）→ think 前收集的图在 backward 前失效。
            # think 后收集 → 图新鲜直连 backward，稳定。
            if collect_extra_feats:
                try:
                    from common.L2_0_tools.training.brain_train_chain import (
                        BrainTrainChain,
                    )
                    _wbc = getattr(self, "_yaml_config", {}).get(
                        "whole_brain_chain", {}) or {}
                    if bool(_wbc.get("merge_into_language_graph", False)):
                        _chain = BrainTrainChain.get_instance()
                        if not getattr(_chain, "_forward_ok", None):
                            _chain._probe_all_forward()
                        _dev = None
                        try:
                            if isinstance(tokens, torch.Tensor):
                                _dev = tokens.device
                        except Exception:  # noqa: BLE001 — L8
                            _dev = None
                        extra_feats = _chain.collect_merge_features(
                            target_dim=0, device=_dev,
                            max_components=int(_wbc.get("merge_max_components", 24)))
                        _logger.debug("[全脑训练] think 后收集 extra_feats: %d 个",
                                      len(extra_feats) if extra_feats else 0)
                except Exception as _ce:  # noqa: BLE001 — L8 收集失败零回归
                    _logger.warning("[全脑训练] think 后收集 extra_feats 失败: %s",
                                    str(_ce)[:120])
                    extra_feats = None

            # Step 3: 从全脑状态中提取所有可训练的认知输出，融合回 hidden
            _deep_feats = []

            # [2026-08-20 融合图隔离] wb_state 特征以 detach 值参与融合：
            # 真实认知组件 forward 含 inplace 状态更新（实测 [256,128]
            # AsStrided 图在 backward 前被改写 → "inplace modified" 崩溃，
            # 完整装配全脑步 100 后全部降级 None 死循环根因之一）。
            # detach 值仍参与融合（投影层获得语言梯度，稳定）；组件参数经
            # 主 e2e 优化器（四头/矩阵/全局意识态/JEPA）获得语言梯度。
            # extra_feats 保持 live（BrainTrainChain 独立实例实测安全）。

            # 候选的深度认知特征输出 key（优先）
            _candidate_keys = [
                "deep_hidden", "cognitive_signal", "matrix_output",
                "graph_result", "fused_tensor", "cognitive_output",
                "cognitive_delta",
            ]
            for k in _candidate_keys:
                v = wb_state.get(k)
                if v is not None and isinstance(v, torch.Tensor) and v.requires_grad:
                    _deep_feats.append((k, v.detach()))
                    _logger.debug("[全脑训练] 从全脑状态提取认知特征: %s, shape=%s", k, v.shape)

            # 遍历 state 找所有有梯度的 tensor
            for k, v in wb_state.items():
                if k in dict(_deep_feats):
                    continue
                if (isinstance(v, torch.Tensor) and v.requires_grad
                        and v.dtype in (torch.float32, torch.float16, torch.bfloat16)
                        and v.numel() > 0):
                    _deep_feats.append((k, v.detach()))
                    _logger.debug("[全脑训练] 从全脑状态找到 tensor: %s, shape=%s", k, v.shape)

            # [2026-08-19 全脑梯度统一计算图] 外部组件特征注入（BrainTrainChain
            # 可训练组件输出）——语言 CE loss 梯度经 hidden_fused 贯穿外部组件。
            # 过滤：必须是 requires_grad 的 float 张量（无梯度组件不参与，融合零回归）。
            if extra_feats:
                for _fname, _ft in extra_feats:
                    try:
                        if (isinstance(_ft, torch.Tensor) and _ft.requires_grad
                                and _ft.dtype in (torch.float32, torch.float16,
                                                  torch.bfloat16)
                                and _ft.numel() > 0):
                            _deep_feats.append((_fname, _ft))
                            _logger.debug(
                                "[全脑训练] 外部组件特征注入: %s, shape=%s",
                                _fname, tuple(_ft.shape))
                    except Exception:  # noqa: BLE001 — L8 单特征失败跳过
                        continue

            # Step 4: 融合所有深度认知特征到 hidden，确保有梯度
            hidden = hidden_lang
            semantic_alignment_loss = None
            if _deep_feats:
                try:
                    _wb_cfg = getattr(self, '_yaml_config', {}).get('whole_brain_training', {})
                    _fusion_weight = float(
                        _wb_cfg.get('deep_fusion_weight', 0.3)
                    )
                    if _fusion_weight <= 0:
                        _fusion_weight = float(
                            getattr(self, '_yaml_config', {}).get('training', {}).get(
                                'deep_fusion_weight', 0.3
                            )
                        )
                    _per_feat_weight = _fusion_weight / max(len(_deep_feats), 1)

                    # P0-1 参数扩散：语义投影层 — 将语言空间特征投影到各认知组件空间
                    # 原理：预训练语言模型的语义空间是高质量的知识载体，
                    #       通过投影层让认知组件学习对齐到语义空间，实现知识扩散
                    _semantic_diffusion_enabled = bool(
                        _wb_cfg.get('semantic_diffusion_enabled', True)
                    )
                    _semantic_align_weight = float(
                        _wb_cfg.get('semantic_alignment_loss_weight', 0.1)
                    )

                    if _semantic_diffusion_enabled and isinstance(hidden_lang, torch.Tensor):
                        # 用语言模型的语义特征作为扩散源
                        # hidden_lang: [batch, seq_len, d_model]
                        _semantic_source = hidden_lang.detach()  #  detach 防止梯度回传到冻结的语言模型
                        _semantic_pooled = _semantic_source.mean(dim=1)  # [batch, d_model]

                        # 对每个深度认知特征计算语义对齐损失
                        # [2026-08-19 全脑梯度统一计算图] 每特征独立 try + 维度归一：
                        # BrainTrainChain 组件输出含 0 维标量（shape 为 torch.Size([])），
                        # 原循环 feat.shape[-1] / shape[0] 直接抛 "tuple index out of
                        # range" → 被外层 try 吞掉 → 整个融合段（含 extra_feats 融合）
                        # 全部失效 → 组件 0 梯度（完整装配训练实测 0/434 根因，与融合
                        # 循环 0/434 根因同源）。修复：单特征失败跳过，不影响其他特征。
                        _align_losses = []
                        for feat_name, feat in _deep_feats:
                            if not isinstance(feat, torch.Tensor) or not feat.requires_grad:
                                continue
                            try:
                                # 维度归一（镜像融合循环防护）：0 维→[1,1]，
                                # 1 维→[1, D]，高维→保持 [batch, ...] 结构
                                _f = feat
                                if _f.dim() == 0:
                                    _f = _f.reshape(1, 1)
                                elif _f.dim() == 1:
                                    _f = _f.unsqueeze(0)
                                elif _f.dim() > 3:
                                    _f = _f.flatten(2)

                                # 为每个认知特征创建语义投影层（语言空间 → 认知特征空间）
                                # 这实现了"权重种子→全脑组件"的参数扩散
                                proj_attr = f'_semantic_diff_proj_{feat_name}'
                                _feat_dim = _f.shape[-1]
                                _src_dim = _semantic_pooled.shape[-1]

                                if not hasattr(self, proj_attr):
                                    setattr(self, proj_attr, torch.nn.Linear(
                                        _src_dim, _feat_dim
                                    ).to(_f.device))
                                    _logger.info(
                                        "[语义扩散] 创建投影层 %s: %d → %d",
                                        feat_name, _src_dim, _feat_dim
                                    )

                                proj_layer = getattr(self, proj_attr)

                                # 投影语义源到认知特征空间
                                _semantic_proj = proj_layer(_semantic_pooled)  # [batch, feat_dim]

                                # 池化认知特征到相同维度（取均值）
                                _feat_pooled = _f
                                if _feat_pooled.dim() == 3:
                                    _feat_pooled = _feat_pooled.mean(dim=1)  # [batch, feat_dim]

                                # 确保 batch 维度一致
                                if _semantic_proj.shape[0] != _feat_pooled.shape[0]:
                                    _min_batch = min(_semantic_proj.shape[0],
                                                     _feat_pooled.shape[0])
                                    _semantic_proj = _semantic_proj[:_min_batch]
                                    _feat_pooled = _feat_pooled[:_min_batch]

                                # 语义对齐损失：双向 MSE 让投影层和认知特征都获得梯度
                                # _feat_pooled.detach() 侧：投影层学习向认知特征对齐（投影层有梯度）
                                # _semantic_proj.detach() 侧：认知特征学习向语义投影对齐（认知有梯度）
                                # 各占 50%，实现双向知识扩散
                                _align_loss = (
                                    torch.nn.functional.mse_loss(
                                        _feat_pooled.detach(), _semantic_proj
                                    ) * 0.5
                                    + torch.nn.functional.mse_loss(
                                        _feat_pooled, _semantic_proj.detach()
                                    ) * 0.5
                                )
                                _align_losses.append((feat_name, _align_loss))
                            except Exception as _se:
                                # L8：单特征对齐失败跳过（不影响其他特征/融合段）
                                _logger.warning("[语义扩散] 特征对齐跳过 %s: %s",
                                                feat_name, str(_se)[:160])

                        if _align_losses:
                            # 汇总所有对齐损失
                            semantic_alignment_loss = sum(
                                l for _, l in _align_losses
                            ) / len(_align_losses)
                            _logger.debug(
                                "[语义扩散] 对齐损失: %.6f (%d个组件)",
                                semantic_alignment_loss.item(), len(_align_losses)
                            )

                    # [2026-08-19 全脑梯度统一计算图] 每特征独立融合：
                    # 原单 try 包裹全部特征——任一特征（wb_state 认知特征 shape
                    # 异常等）抛异常会被 except 吞掉 → 全部融合（含 extra_feats）
                    # 失效 → 组件 0 梯度（完整装配训练实测 0/434 根因）。
                    # 修复：单特征失败跳过该特征，不影响其他特征继续融合。
                    _fused_count = 0
                    for feat_name, feat in _deep_feats:
                        try:
                            f = feat

                            # 维度适配（[2026-08-19 全脑梯度统一计算图] 补强：
                            # 覆盖 0 维标量/高维特征——BrainTrainChain 组件输出
                            # 含 0 维（()）、4 维等非常规形状，缺防护会让单个
                            # 特征抛异常中断全部融合（0/434 根因同源）。
                            if f.dim() == 0:
                                f = f.reshape(1, 1, 1)
                            elif f.dim() == 1:
                                f = f.unsqueeze(0).unsqueeze(0)
                            elif f.dim() == 2:
                                f = f.unsqueeze(1)
                            elif f.dim() == 3:
                                pass
                            else:
                                f = f.flatten(2)

                            # 为每个特征维度创建独立投影层
                            if f.shape[-1] != hidden.shape[-1]:
                                proj_attr = f'_wb_proj_{feat_name}'
                                if not hasattr(self, proj_attr):
                                    setattr(self, proj_attr, torch.nn.Linear(
                                        f.shape[-1], hidden.shape[-1]
                                    ).to(hidden.device))
                                f = getattr(self, proj_attr)(f)

                            # [2026-08-19 全脑梯度统一计算图] batch 对齐修复：
                            # 原 `f.expand(hidden.shape[0], ...)` 仅适用特征
                            # batch=1（wb_state 认知特征惯例）；BrainTrainChain
                            # 组件输出 batch=4（_candidate_inputs 多样本输入）
                            # 时 expand 4→1 抛异常 → 单特征中断全部融合。
                            # 修复：超长截断（保留前 batch），过短广播扩展。
                            if f.shape[0] != hidden.shape[0]:
                                if f.shape[0] > hidden.shape[0]:
                                    f = f[:hidden.shape[0]]
                                else:
                                    f = f.expand(hidden.shape[0], -1, -1)

                            if f.shape[1] != hidden.shape[1]:
                                f = f.mean(dim=1, keepdim=True).expand(
                                    -1, hidden.shape[1], -1
                                )

                            # 融合：确保 hidden 有梯度
                            if not hidden.requires_grad:
                                hidden = hidden.detach() + _per_feat_weight * f
                            else:
                                hidden = hidden + _per_feat_weight * f
                            _fused_count += 1
                        except Exception as _fe:
                            # L8：单特征融合失败跳过（不影响其他特征/extra_feats）
                            _logger.warning("[全脑训练] 特征融合跳过 %s: %s",
                                            feat_name, str(_fe)[:160])

                    _logger.debug("[全脑训练] %d/%d 认知特征已融合，总权重=%.3f, hidden.requires_grad=%s",
                                  _fused_count, len(_deep_feats), _fusion_weight,
                                  hidden.requires_grad)
                except Exception as _e:
                    _logger.warning("[全脑训练] 特征融合段异常: %s", str(_e)[:200])

            # Step 4.5: 意识 Top-Down 调制 — Hilbert 指标自上而下调制 hidden
            _consciousness_metrics = {}
            try:
                # 尝试多个来源获取 Hilbert 意识空间
                hcs = None
                assembler = soul.assembler if soul else None
                if assembler is not None:
                    hcs = assembler.get_component("hilbert_consciousness")
                if hcs is None:
                    # 回退到 orch.H（bootstrap 中创建的 Hilbert 实例）
                    hcs = getattr(self, 'H', None)
                if hcs is None:
                    # 回退到扩展模块中的 hilbert_space
                    ext = getattr(self, '_extension_modules', {})
                    if isinstance(ext, dict):
                        hcs = ext.get('hilbert_space') or ext.get('hilbert_consciousness')

                if hcs is not None and hasattr(hcs, 'coherence'):
                    _coh = hcs.coherence()
                    _ent = hcs.entropy()
                    _pur = hcs.purity()
                    # 转为标量
                    _coh_val = float(_coh.item()) if isinstance(_coh, torch.Tensor) else float(_coh)
                    _ent_val = float(_ent.item()) if isinstance(_ent, torch.Tensor) else float(_ent)
                    _pur_val = float(_pur.item()) if isinstance(_pur, torch.Tensor) else float(_pur)
                    _consciousness_metrics = {
                        "coherence": _coh_val,
                        "entropy": _ent_val,
                        "purity": _pur_val,
                    }

                    # Top-Down 调制：意识指标调制 hidden（可训练）
                    if isinstance(hidden, torch.Tensor) and hidden.requires_grad:
                        # 可训练调制参数（首次创建后复用）
                        if not hasattr(self, '_consciousness_mod_gate'):
                            self._consciousness_mod_gate = torch.nn.Linear(
                                3, hidden.shape[-1]
                            ).to(hidden.device)
                            # 注册到优化器
                            if hasattr(self, 'optimizer') and self.optimizer is not None:
                                self.optimizer.add_param_group({
                                    'params': list(self._consciousness_mod_gate.parameters()),
                                    'lr': 0.001
                                })
                            _logger.info("[全脑训练] 意识调制门控已初始化: 3 → %d", hidden.shape[-1])

                        # 构造意识调制向量
                        _cs_input = torch.tensor(
                            [_coh_val, _ent_val, _pur_val],
                            dtype=hidden.dtype, device=hidden.device
                        ).unsqueeze(0)  # [1, 3]
                        _mod_vec = torch.sigmoid(
                            self._consciousness_mod_gate(_cs_input)
                        )  # [1, hidden_dim]

                        # [P1-1 阶段一] 自适应调制强度
                        # coherence 高 → 增强调制（意识清醒时更有效地影响认知）
                        # entropy 高 → 降低调制（意识混乱时减少干扰）
                        # purity 高 → 适度增强（意识纯净时更有针对性）
                        _base_strength = float(
                            getattr(self, '_yaml_config', {}).get(
                                'whole_brain_training', {}
                            ).get('consciousness_mod_strength', 0.1)
                        )
                        _adaptive_factor = 1.0 + 0.5 * (_coh_val - _ent_val) + 0.3 * (_pur_val - 0.5)
                        _mod_strength = max(0.0, min(0.5, _base_strength * _adaptive_factor))

                        # [P1-1 阶段二] 多模式调制：乘性 + 加性 + 注意力
                        # 1. 乘性调制（主调制）：缩放特征幅度
                        _hidden_mul = hidden * (1.0 + _mod_strength * (_mod_vec.unsqueeze(1) - 0.5))

                        # 2. 加性调制：偏移特征基线
                        _add_scale = _mod_strength * 0.1
                        _hidden_add = hidden + _add_scale * _mod_vec.unsqueeze(1)

                        # 3. 注意力调制：门控特征通道
                        _attn_weight = torch.sigmoid(_mod_vec * 4.0 - 2.0)  # 扩展到[-2,2]再sigmoid
                        _hidden_attn = hidden * _attn_weight.unsqueeze(1)

                        # 融合三种调制模式
                        _mix_weights = getattr(self, '_yaml_config', {}).get(
                            'whole_brain_training', {}
                        ).get('consciousness_mod_mix', {'mul': 0.5, 'add': 0.3, 'attn': 0.2})
                        hidden = (
                            _hidden_mul * _mix_weights.get('mul', 0.5)
                            + _hidden_add * _mix_weights.get('add', 0.3)
                            + _hidden_attn * _mix_weights.get('attn', 0.2)
                        )

                        # [P1-1 阶段三] 门控正则化损失（稍后在损失计算阶段添加）
                        # 暂存调制向量和门控参数，在损失计算区统一加入 total_loss
                        if not hasattr(self, '_consciousness_mod_loss'):
                            self._consciousness_mod_loss = None
                        self._consciousness_mod_loss = {
                            'gate_weight': self._consciousness_mod_gate.weight,
                            'mod_vec': _mod_vec,
                        }

                    _logger.debug("[全脑训练] 意识Top-Down调制: coh=%.4f, ent=%.4f, pur=%.4f",
                                  _coh_val, _ent_val, _pur_val)
            except Exception as _e:
                _logger.debug("[全脑训练] 意识调制跳过: %s", _e)

            # Step 5: 计算 logits 和 loss
            lm_head = None
            if hasattr(lang_model, 'lm_head'):
                lm_head = lang_model.lm_head
            elif hasattr(lang_model, 'layers'):
                # 支持 nn.ModuleDict 或普通 dict
                layers = lang_model.layers
                if isinstance(layers, dict):
                    lm_head = layers.get("lm_head")
                elif hasattr(layers, 'get'):
                    lm_head = layers.get("lm_head")
                elif hasattr(layers, '__getitem__'):
                    try:
                        lm_head = layers["lm_head"]
                    except (KeyError, IndexError):
                        lm_head = None

            if lm_head is not None and callable(lm_head):
                logits = lm_head(hidden)
            else:
                logits = logits_lang

            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target.reshape(-1)
            )

            # [音频桥 2026-11-10] 音—义对齐并入同一 loss：audio_emb 来自
            # audio_mel_adapter（live 图）与语言语义池化向量余弦对齐，梯度只回该
            # 适配层；与 CE 同属一 loss → 单次 backward，不新增优化器（规则 1.2）。
            _audio_align_loss = None
            _wb_train_cfg = getattr(self, '_yaml_config', {}).get(
                'whole_brain_training', {}) or {}
            try:
                _aemb = (_lm_aux or {}).get("audio_emb") if isinstance(_lm_aux, dict) else None
                _w_aud = float(_wb_train_cfg.get("audio_align_weight", 0.1))
                if (isinstance(_aemb, torch.Tensor) and _aemb.requires_grad
                        and isinstance(hidden_lang, torch.Tensor) and _w_aud > 0):
                    _aud_vec = _aemb.squeeze(1) if _aemb.dim() == 3 else _aemb
                    _sem_vec = hidden_lang.mean(dim=1).detach()
                    if _aud_vec.dim() == 2 and _aud_vec.shape[-1] == _sem_vec.shape[-1]:
                        _mb = min(_aud_vec.shape[0], _sem_vec.shape[0])
                        _audio_align_loss = (1.0 - F.cosine_similarity(
                            _aud_vec[:_mb], _sem_vec[:_mb], dim=-1)).mean()
                        loss = loss + _w_aud * _audio_align_loss
                        _logger.debug("[音频桥] 音义对齐 loss=%.4f 权重=%.3f 已并入",
                                      float(_audio_align_loss.detach()), _w_aud)
                    else:
                        _logger.debug("[音频桥] 音义对齐跳过：维度不匹配 %s vs %s",
                                      tuple(_aud_vec.shape), tuple(_sem_vec.shape))
            except Exception as _aae:  # noqa: BLE001 — L8
                _logger.debug("[音频桥] 音义对齐计算跳过: %s", str(_aae)[:120])

            _logger.debug("[全脑训练] 全脑前向完成，loss=%.4f, requires_grad=%s",
                          loss.item(), loss.requires_grad)

            # 将意识指标附加到 wb_state 供外部读取
            if _consciousness_metrics:
                wb_state["_consciousness_metrics"] = _consciousness_metrics

            # P0-2 修复：将 hilbert_energy 同步到 wb_state，确保 hilbert_space 参数获得梯度
            if hcs is not None:
                try:
                    _h_e = None
                    # 尝试从多种接口获取能量输出
                    if hasattr(hcs, 'energy'):
                        _h_e = hcs.energy()
                    elif hasattr(hcs, 'get_energy'):
                        _h_e = hcs.get_energy()
                    elif hasattr(hcs, '_state_vec') and isinstance(hcs._state_vec, torch.Tensor):
                        _h_e = torch.abs(hcs._state_vec) ** 2
                    if _h_e is not None and isinstance(_h_e, torch.Tensor):
                        wb_state["hilbert_energy"] = _h_e
                except Exception as e:
                    _logger.warning("_whole_brain_forward 操作失败: %s", e)

            # P0-1 参数扩散：语义对齐损失并入 loss（原实现只塞 wb_state、从不
            # 参与 backward → 投影层/认知特征实际 0 梯度，属同类"悬空损失"）。
            if semantic_alignment_loss is not None:
                try:
                    _w_sem = float(_wb_train_cfg.get(
                        'semantic_alignment_loss_weight', 0.1))
                except Exception:  # noqa: BLE001 — L8
                    _w_sem = 0.1
                if _w_sem > 0 and isinstance(semantic_alignment_loss, torch.Tensor):
                    loss = loss + _w_sem * semantic_alignment_loss
                    _logger.debug("[语义扩散] 对齐损失已并入 loss: %.4f (权重 %.3f)",
                                  float(semantic_alignment_loss.detach()), _w_sem)
                wb_state["_semantic_alignment_loss"] = semantic_alignment_loss.detach()
            if _audio_align_loss is not None: wb_state["_audio_align_loss"] = _audio_align_loss.detach()

            return logits, hidden, loss, wb_state

        except Exception as e:
            _logger.warning("[全脑训练] 全脑前向异常(设备/算子): %s", str(e)[:200])
            return None, None, None, None

    def _is_module_executed(self, module_key: str) -> bool:
        """[去重保护] 检查模块是否已由 RuntimeCallOrchestrator 在当前 step 执行过。
        若已执行，硬编码调用应跳过以避免双重调用。"""
        _orch = getattr(self, '_call_orchestrator', None)
        if _orch is None:
            return False
        try:
            return _orch.was_executed(module_key)
        except Exception:
            return False

    def _run_boundary_detection(self, loss: float, step: int, entropy: float) -> None:
        """
        运行决策完备性边界检测（借鉴塔珀公式的不可达真理特性）

        在训练流程中集成：
        1. 计算当前训练状态指纹
        2. 调用边界检测器检查不可达模式
        3. 若检测到不可达状态，触发GodelAgent不可证明声明

        Args:
            loss: 当前损失值
            step: 当前训练步数
            entropy: 当前信息熵值
        """
        try:
            fp = self._extension_modules.get('self_state_fingerprinter')
            boundary = self._extension_modules.get('completeness_boundary')

            if fp is None or boundary is None:
                return

            state_dict = {
                'loss': float(loss),
                'step': step,
                'entropy': float(entropy) if entropy else 0.0,
                'model_state_hash': hash(tuple(self.model.parameters())) if hasattr(self, 'model') else 0
            }
            fingerprint, _ = fp.compute(state_dict)

            result = boundary.check(
                state_fingerprint=fingerprint,
                depth=step % 17,
                entropy=float(entropy) if entropy else 0.0
            )

            if result.get('unreachable', False):
                _logger.warning("[边界检测] 检测到不可达状态: %s (step=%d, loss=%.4f)",
                               result.get('reason'), step, loss)
                _logger.warning("[边界检测] 建议: %s", result.get('recommendation'))

                if getattr(self, 'godel', None) is not None:
                    try:
                        self.godel.declare_unprovability(result)
                    except Exception as e:
                        _logger.warning("_run_boundary_detection 操作失败: %s", e)

            if step % 50 == 0:
                state = boundary.get_state()
                _logger.debug("[边界检测] 状态: 深度=%d, 指纹历史=%d, 熵历史=%d",
                             state.get('current_depth', 0),
                             state.get('fingerprint_history_length', 0),
                             state.get('entropy_history_length', 0))

        except Exception as e:
            _logger.debug("[边界检测] 执行失败: %s", e)
    def save_checkpoint(self, path: str = None) -> bool:
        """[v7.0 升级] 保存完整系统 checkpoint + 统一权重持久化

        双轨保存:
          1. 完整 checkpoint (含 optimizer/scheduler/hilbert) — 用于恢复训练
          2. 纯模型权重 (safetensors + sha256) — 通过 WeightRegistry 统一管理, 用于推理/部署

        [v7.1 优化] 复用 _build_checkpoint_data，添加性能统计
        """
        self._init_async_checkpoint()
        checkpoint_path = Path(path) if path else self.replay.data_dir / "tiandao_main.pt"
        try:
            t0 = time.time()
            checkpoint = self._build_checkpoint_data()

            torch.save(checkpoint, checkpoint_path)
            elapsed_ms = (time.time() - t0) * 1000
            self._update_checkpoint_stats(elapsed_ms, async_save=False)

            # 提取 model_state 供 WeightRegistry 使用
            model_state = None
            for name, sd in checkpoint.get('modules', {}).items():
                if name == 'model' or 'self_assembling' in name.lower():
                    model_state = sd
                    break

            current_loss = None
            if hasattr(self.replay, '_recent_losses') and self.replay._recent_losses:
                current_loss = float(self.replay._recent_losses[-1])

            if model_state is not None:
                try:
                    from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
                    wr = WeightRegistry()
                    if not wr._loaded:
                        wr.load()
                    wr_count = 0
                    wr_res = wr.save_model_weights(
                        'self.assembling.model',
                        model_state,
                        version='0.1.0',
                        step=self.replay.current_step,
                        loss=current_loss,
                        fmt='safetensors',
                    )
                    if wr_res:
                        wr_count += 1
                    if getattr(self, 'optimizer', None) is not None:
                        wr_res2 = wr.save_checkpoint(
                            'self.assembling.model',
                            model_state,
                            optimizer_state=self.optimizer.state_dict(),
                            scheduler_state=(
                                self.scheduler.state_dict()
                                if getattr(self, 'scheduler', None) else None
                            ),
                            step=self.replay.current_step,
                            loss=current_loss,
                        )
                        if wr_res2:
                            wr_count += 1
                    if wr_count > 0:
                        _logger.info("WeightRegistry: %d 项已保存 (safetensors)", wr_count)
                except Exception as e:
                    _logger.warning("WeightRegistry 保存失败: %s", e)

            _logger.info("Checkpoint 已保存: step=%s, %d 个模块, %s",
                        self.replay.current_step,
                        len(checkpoint['modules']), checkpoint_path.name)

            # [P2-2] 知识图谱持久化 — 训练中演化的KG同步保存到文件
            try:
                _kg_ref = self._extension_modules.get('knowledge_graph') if hasattr(self, '_extension_modules') else None
                if _kg_ref is not None and hasattr(_kg_ref, 'save_to_file') and hasattr(_kg_ref, '_evolution_step'):
                    if _kg_ref._evolution_step > 0:
                        _kg_path = path_canon.canonicalize("data/knowledge/knowledge_graph.json")
                        _kg_ref.save_to_file(_kg_path)
                        _logger.info("[P2-2] 知识图谱已同步保存: step=%s, %d节点, %d边",
                                    self.replay.current_step,
                                    _kg_ref.get_entity_count(), _kg_ref.get_edge_count())
            except Exception as _kg_e:
                _logger.warning("[P2-2] 知识图谱保存失败: %s", _kg_e)

            return True
        except Exception as e:
            _logger.warning("Checkpoint 保存失败: %s", e)
            return False

    # ── 联网流量控制 ──

    def _project_deep_hidden(self, deep_h: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """将 deep_hidden 投影到与 hidden 相同的形状。

        deep_transformer 输出 256 维，hidden 是 1024 维，
        需要投影后再融合，保持梯度连接。
        """
        try:
            # 如果形状完全一致，直接返回
            if deep_h.shape == hidden.shape:
                return deep_h

            # 处理维度差异
            target_shape = hidden.shape
            target_last = target_shape[-1]
            src_last = deep_h.shape[-1]

            # 对最后一维做投影
            if src_last != target_last:
                cache_key = f"_deep_proj_{src_last}_{target_last}"
                if not hasattr(self, cache_key):
                    proj = torch.empty(src_last, target_last, device=deep_h.device)
                    torch.nn.init.xavier_uniform_(proj)
                    # 设为可训练参数
                    proj = torch.nn.Parameter(proj)
                    setattr(self, cache_key, proj)
                    # 注册到优化器
                    if hasattr(self, 'optimizer') and self.optimizer is not None:
                        self.optimizer.add_param_group({'params': [proj], 'lr': 0.001})
                        _logger.info("[维度投影] deep_hidden %d→%d 投影矩阵已注册到优化器", src_last, target_last)
                proj = getattr(self, cache_key)
                if proj.device != deep_h.device:
                    proj = proj.to(deep_h.device)
                deep_h = torch.matmul(deep_h.float(), proj)

            # 如果 seq_len 维度也不匹配，做插值
            if deep_h.dim() >= 2 and deep_h.shape[1] != target_shape[1]:
                # 对 seq 维度做截取或插值
                target_seq = target_shape[1]
                if deep_h.shape[1] < target_seq:
                    # 重复最后一个时间步
                    pad_len = target_seq - deep_h.shape[1]
                    deep_h = torch.cat([deep_h, deep_h[:, -1:, ...].expand(-1, pad_len, *deep_h.shape[2:])], dim=1)
                else:
                    deep_h = deep_h[:, :target_seq, ...]

            # 广播到完全匹配的形状
            if deep_h.shape != target_shape:
                deep_h = deep_h.expand_as(hidden) if deep_h.shape[0] == target_shape[0] else deep_h

            return deep_h
        except Exception as e:
            _logger.debug("[维度投影] deep_hidden 投影失败: %s, 跳过融合", e)
            return None

    # [P168] web_gateway 组已提取到 trainer_web_mixin.py
    # ── 异步检查点保存 ──

    # [P168] checkpoint 组已提取到 trainer_checkpoint_mixin.py
        return True


__all__ = [
    "SelfEvolvingOrchestratorTrainerMixin",
]








