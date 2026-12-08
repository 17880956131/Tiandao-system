# -*- coding: utf-8 -*-
"""ParamDiscoveryMixin — 自动发现 e2e 损失图候选参数

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责：
- 自动发现"哪些参数参与 e2e 统一训练损失图"（≈3.5M 精简集）
- 集中登记：四头/core/全局空间/JEPA/KAN/感知编码器/液态突触/双通道视觉/体态自指/TTS/跨模态对齐
- 自愈合并：运行时梯度诊断捕获的白算参数并入候选

依赖主类持有：_resolve_core() / _load_yaml_config() / _wbc_config() /
_orchestrator / _whitespace_grad_params
"""
from __future__ import annotations

from common.L1_0_definitions.strict_init import handle_init_error

import logging
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


class ParamDiscoveryMixin:
    """自动发现 e2e 损失图候选参数 Mixin

    用法：主类继承本 Mixin，即可获得 e2e 参数自动发现能力。
    依赖主类持有 _resolve_core / _load_yaml_config 等实例方法。
    """

    def _discover_e2e_param_sources(self) -> List[torch.nn.Parameter]:
        """[自动发现 2026-08-24] 自动发现"e2e 损失图候选参数"——统一优化器参数来源。

        替代原 `_ensure_unified_optimizer` 内联的手工白名单，把"哪些参数可能参与
        e2e 统一训练损失图"的判定集中到一处可复用的发现方法，便于：
          1. 新增机制时统一登记（而不必改优化器本体）；
          2. 与运行时梯度诊断联动——`_whitespace_grad_params`（诊断捕获的真实白算
             参数）并入候选，使任何漏登记机制在运行时被捕获后自愈闭合，避免断点。

        返回去重前的候选参数列表（含图对齐基线 + 历史白算自愈参数）。不做
        requires_grad 过滤（由 `_ensure_unified_optimizer` 统一去重过滤）。
        候选池保持"参与 e2e 损失图"的精简集（≈3.5M），避免 454M 全参遍历开销。
        L8：任一环节不可用跳过（不阻塞），已收集部分仍返回。
        """
        params: List[torch.nn.Parameter] = []
        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import (
                E2ELanguageBridge,
            )
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            bridge = E2ELanguageBridge.get_instance()
            if getattr(bridge, "_four_head", None) is not None:
                # [2026-08-23 端到端图对齐] 只收集当前激活配置（intent_from_midline=True）
                # 中线路径真正参与前向的四头参数——排除被结构性旁路的中线外分支：
                #   W_I.*            中线路径 I_eff 从 mid_flat（V 派生）计算，W_I(x) 的 I 未使用
                #   intent_bias_mlp.* 仅非中线 FOUR_HEAD 路径调用
                #   protocol_proj.*  中线路径输出被 .detach() 断开 → 无梯度
                #   protocol_weight / reflection_weight  前置定义但无使用点/仅非中线触发
                # 这些分支在当前配置下无梯度（诊断实证），纳入统一优化器只会遭 weight_decay
                # 零梯度衰减误伤；其由全参优化器/各自机制负责。
                _FOUR_HEAD_SKIP = ("W_I.", "intent_bias_mlp.", "protocol_proj.",
                                   "protocol_weight", "reflection_weight")
                for _n, _p in bridge._four_head.named_parameters():
                    if any(_n.startswith(_s) for _s in _FOUR_HEAD_SKIP):
                        continue
                    params.append(_p)
            core = self._resolve_core()  # 同一实例/配置驱动（补丁34-速度）
            if core is not None:
                # [2026-08-23 端到端图对齐] 只收集 core 主链可训练参数（认知意识矩阵主链：
                # 状态参数/门控融合/输入投影/波演化/意识解码/概念解码）。排除：
                #   ① comp_* 辅助子系统（add_module 动态挂载组件：情感/基底节/小脑/JEPA
                #      世界模型/知识迁移等）；
                #   ② 不在 core.forward 主链上的注册 encoder_*/decoder_* 子模块。
                # 二者均不在 e2e loss 计算图上——core.forward 只走 _fuse_state/_wave_evolve/
                # _compress_state/consciousness_decoder，compute_e2e_loss 仅额外调用
                # concept_decoder。纳入统一优化器反使 AdamW 的 weight_decay 每步把这些
                # 零梯度参数衰减向 0（误伤其为各自机制维护的训练权），且放大覆盖率分母。
                _E2E_CORE_PREFIXES = (
                    "_state_param", "_fusion_gate", "_input_proj",
                    "_wave_evolver", "consciousness_decoder", "concept_decoder",
                )
                for _n, _p in core.named_parameters():
                    if _n.startswith("comp_") or ".comp_" in _n:
                        continue
                    if not any(_n.startswith(_p0) for _p0 in _E2E_CORE_PREFIXES):
                        continue
                    params.append(_p)
            gs = None
            try:
                gs = ConsciousnessRegistry.get_instance().global_space
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            if gs is not None:
                for _attr in ("_state_vec_param", "input_proj", "hamiltonian"):
                    _m = getattr(gs, _attr, None)
                    if isinstance(_m, torch.nn.Parameter):
                        params.append(_m)
                    elif _m is not None and hasattr(_m, "parameters"):
                        params += list(_m.parameters())
            # [2026-08-23 端到端图对齐·修复] 世界模型 JEPA 参与损失图的参数纳入统一
            # 优化器。WorldModelTrainHook.parameters() 现只返回真正参与 compute_loss 损失图的
            # 子模块参数（encoder+predictor）；decoder/energy_model/physics_encoder/cognitive_*
            # 无损失项触达（零梯度），不入优化器避免覆盖率分母失准与 weight_decay 误伤。
            # 调用 parameters() 触发 _ensure_model() 懒构建，保证优化器先于 loss 构建的时序下
            # JEPA 参数也已就位。
            try:
                from common.L4_0_engines.cognitive.world_model_train import (
                    WorldModelTrainHook,
                )
                params += WorldModelTrainHook.get_instance().parameters()
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [治理收尾 v1.3.0] KAN 可解释映射层参数纳入统一优化器（KAN 辅助损失进 e2e 梯度）。
            # 时序修复：KAN 为懒加载（首次 loss 计算才构造），优化器先于 loss 构建 →
            # 未初始化时主动预初始化（out_dim=2*state_dim=compact 维度，与 _kan_aux_loss 中
            # compact.size(-1) 一致），否则 KAN 参数进 loss 图却不被 step。
            try:
                kan = getattr(bridge, "_kan_layer", None)
                if kan is None and core is not None:
                    bridge._init_kan(
                        out_dim=2 * int(getattr(core, "state_dim", 256)))
                    kan = getattr(bridge, "_kan_layer", None)
                if kan is not None:
                    params += list(kan.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [P48-R8 感知对齐训练] 感知编码器参数纳入统一优化器（配置驱动，L8 不可用跳过）。
            # [2026-08-23 端到端图对齐 + STT 根因修复] audio 编码器是否纳入统一优化器，
            # 取决于 STT（modality_align）audio 模态是否激活：
            #   - 未激活：audio 帧不进 e2e 批次（非三条扩散路径之一），_perception_to_semantic
            #     中 input_proj 零梯度；纳入只会放大覆盖率分母并遭 weight_decay 误伤 → 跳过。
            #   - 激活：_modal_sem("audio") → _perception_to_semantic({"audio": data}) 把真实
            #     audio 帧喂入 AuditorySpikeTrain，梯度真实回传至编码器参数；若仍跳过，则出现
            #     "梯度在算却从不 step"（梯度白算），参数永不更新。故 STT 激活时须收集。
            # 此外 STT 激活时即使 perception_alignment 关闭，audio 编码器与 _percept_proj 也
            # 仍在 STT 梯度图内（_modal_sem → _perception_to_semantic → _percept_proj）。
            try:
                _cfg = self._load_yaml_config() or {}
                _pa_cfg = _cfg.get("perception_alignment", {}) or {}
                # 判定 STT/audio 是否激活：modality_align 使能 且 audio 模态开 且 stt_weight>0
                _stt_audio_active = False
                try:
                    from common.L4_0_engines.cognitive.modality_align_trainer import (
                        ModalityAlignTrainer,
                    )
                    _mat_inst = ModalityAlignTrainer.get_instance()
                    _stt_audio_active = bool(
                        getattr(_mat_inst, "ok", False)
                        and getattr(_mat_inst, "_modalities", {}).get("audio", False)
                        and getattr(_mat_inst, "stt_weight", 0) > 0)
                except Exception:  # noqa: BLE001 — L8
                    _stt_audio_active = False
                if _pa_cfg.get("enabled", False) or _stt_audio_active:
                    _pe = getattr(bridge, "_percept_encoders", None) or {}
                    _pkeys = getattr(bridge, "_PERCEPT_MODAL_KEYS",
                                     ("vision", "audio", "touch"))
                    for _k, _enc in _pe.items():
                        if _k not in _pkeys:
                            continue  # [容器化] 跳过 proj/auto_blocks（下方单独收集）
                        if _k == "audio" and not _stt_audio_active:
                            continue
                        params += list(_enc.parameters())
                    _pp = getattr(bridge, "_percept_proj", None)
                    if _pp is not None:
                        params += list(_pp.parameters())
                    # [感知子空间自治 2026-08-26] 块对角自治块纳入统一优化器：
                    # 启用时其在前向参与 autol latent 计算，梯度真实回传，必须被 step
                    # （否则梯度白算，参数永不更新）。L8：不可用/未启用 → None → 跳过。
                    _blocks = getattr(bridge, "_percept_auto_blocks", None)
                    if _blocks is not None:
                        for _blk in _blocks:
                            if _blk is not None:
                                params += list(_blk.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [修复 2026-08-17 全脑断点 P1-1] 三个"在图中但不在优化器"的组件纳入统一
            # 优化器：液态突触时序整合层（W_base/tau_net）、双通道视觉编码器、体态自指
            # 旁路——梯度每步在感知路径计算但此前从不被 step（参数永不更新=梯度白算）。
            try:
                _li = getattr(bridge, "_liquid_integrator", None)
                if _li is not None:
                    params += list(_li.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            try:
                from common.L4_0_engines.cognitive.dual_channel_vision import (
                    DualChannelVisionEncoder,
                )
                _dc = DualChannelVisionEncoder.get_instance()
                if _dc is not None:
                    # 非 nn.Module 单例：遍历子分支（_DetailBranch/_SemanticBranch/_FusionGate）
                    for _attr in ("detail_branch", "semantic_branch", "fusion_gate"):
                        _m = getattr(_dc, _attr, None)
                        if _m is not None:
                            params += list(_m.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            try:
                _bsr = getattr(bridge, "_body_self_ref", None)
                if _bsr is not None and hasattr(_bsr, "proj"):
                    # BodySelfRef 非 nn.Module：proj(Linear) 才是可训练参数
                    params += list(_bsr.proj.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [2026-08-21 统一训练图] merge_loss_into_main=true：并入全脑链
            # 38 组件参数 → 统一优化器 → 与主链同一张图一次 backward/step。
            # 组件参数量小（数百个）→ 遍历开销可控。
            try:
                if (self._wbc_config().get("merge_loss_into_main")
                        and self._orchestrator is None):
                    from common.L2_0_tools.training.brain_train_chain import (
                        BrainTrainChain,
                    )
                    _chain = BrainTrainChain.get_instance()
                    params += _chain._collect_participating_params()
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [P80-TTS 2026-08-23] TTS 半环解码器参数纳入统一优化器（懒构建，就绪才收集；
            # 未就绪由 _sync_lazy_optimizer_params 下一步检测缺失并重建，防"梯度白算"）。
            try:
                from common.L4_0_engines.cognitive.modality_align_trainer import (
                    ModalityAlignTrainer,
                )
                _mat_inst = ModalityAlignTrainer.get_instance()
                _tts_dec = getattr(_mat_inst, "_tts_decoder", None)
                if getattr(_mat_inst, "ok", False) and _tts_dec is not None:
                    params += list(_tts_dec.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [读文本脑内多模态想象 2026-08-25] TextImaginationBridge 参数纳入统一优化器
            # （text_proj/decoder 懒构建，就绪才收集；未就绪由 _sync_lazy_optimizer_params
            # 下一步检测缺失并重建，防"梯度白算"）。L8 跳过不阻塞。
            try:
                from common.L4_0_engines.cognitive.imagination.text_imagination import (
                    TextImaginationBridge,
                )
                _tib = TextImaginationBridge.get_instance()
                if getattr(_tib, "ok", False):
                    _tp = getattr(_tib, "text_proj", None)
                    if _tp is not None:
                        params += list(_tp.parameters())
                    _dec = getattr(_tib, "decoder", None)
                    if _dec is not None:
                        params += list(_dec.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [读文本脑内多模态想象 A 2026-08-25] UnifiedCrossModalLatentAligner 四通道
            # 投影参数纳入统一优化器（懒构建，就绪才收集；未就绪由 _sync_lazy_optimizer_params
            # 下一步检测缺失并重建，防"梯度白算"）。L8 跳过不阻塞。
            try:
                from common.L4_0_engines.cognitive.unified_cross_modal_align import (
                    UnifiedCrossModalLatentAligner,
                )
                _ucma = UnifiedCrossModalLatentAligner.get_instance()
                if getattr(_ucma, "ok", False):
                    params += list(_ucma.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
            # [P348-P0B] MTP 多 Token 预测头参数纳入统一优化器（懒构建——首次前向
            # 才创建；就绪才收集，未就绪由 _sync_lazy_optimizer_params 下一步检测缺失
            # 并重建，防"梯度白算"）。头挂在训练引擎上（self._mtp_head）。L8 跳过不阻塞。
            try:
                _mtp_head = getattr(self, "_mtp_head", None)
                if _mtp_head is not None:
                    params += list(_mtp_head.parameters())
            except Exception as e:  # noqa: BLE001
                handle_init_error("param_discovery_mixin", e, logger=logger)
                logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("自动发现 e2e 候选参数降级: %s", e)
            return params
        # [自动发现 2026-08-24] 自愈合并：把运行时梯度诊断捕获的真实白算参数并入候选，
        # 使漏登记机制在诊断触发后于下一步重建优化器时被纳入 → 断点闭合。
        try:
            for _p in self._whitespace_grad_params:
                if _p is not None:
                    params.append(_p)
        except Exception as e:  # noqa: BLE001
            handle_init_error("param_discovery_mixin", e, logger=logger)
            logger.debug("_discover_e2e_param_sources 操作失败: %s", e)
        return params
