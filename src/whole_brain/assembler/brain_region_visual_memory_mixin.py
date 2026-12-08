# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 脑区初始化和视觉记忆Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含脑区初始化和视觉记忆相关的方法：
- _init_corpus_callosum: 初始化胼胝体
- _init_workflow_registry: 初始化工作流注册表
- set_training_pipeline_controller: 设置训练管道控制器
- _transmit_inter_region: 跨区域传递
- _transmit_inferior_longitudinal: 下纵束传递
- _init_visual_memory_retriever: 初始化视觉记忆检索器
- _retrieve_visual_memory: 检索视觉记忆
- _trim_visual_memory: 修剪视觉记忆
- _init_visual_memory_writeback: 初始化视觉记忆回写
- _writeback_visual_memory: 回写视觉记忆
- _init_visual_semantic_bridge: 初始化视觉语义桥接
- _update_visual_semantic_cognition: 更新视觉语义认知

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L1_0_definitions.strict_init import handle_init_error

_logger = logging.getLogger(__name__)

# ── [拆分补齐 2026-09-10] 胼胝体/下纵束/工作流 依赖符号 ──
# 原为 dynamic.py 顶部模块级 import 与可用性门控变量，2026-09-03 拆分到本
# mixin 时遗漏未随迁，导致 _init_corpus_callosum / _init_visual_memory_* /
# _init_workflow_registry 运行时 NameError。此处按 dynamic.py 同款 try/except
# 补齐（L8 降级，不可导入时置 False/跳过，不影响其它脑区激活）。
try:
    from common.L4_0_engines.modeling.corpus_callosum import (
        CorpusCallosum, DIRECTION_BIDIRECTIONAL, Hemisphere,
    )
    _CC_AVAILABLE = True
except ImportError:  # noqa: BLE001
    _CC_AVAILABLE = False

try:
    from common.L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
    _HBR_AVAILABLE = True
except ImportError:  # noqa: BLE001
    _HBR_AVAILABLE = False

try:
    from common.L4_1_models.cognitive.retrieval.semantic_bridge import SemanticBridge
    _SEMANTIC_BRIDGE_AVAILABLE = True
except ImportError:  # noqa: BLE001
    _SEMANTIC_BRIDGE_AVAILABLE = False

try:
    from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
    from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
    _WRITEBACK_MEMORY_AVAILABLE = True
except ImportError:  # noqa: BLE001
    _WRITEBACK_MEMORY_AVAILABLE = False

try:
    from common.L4_0_engines.modeling.workflow import WorkflowRegistry
    from common.L4_0_engines.modeling.workflow.builtin import BUILTIN_SKILLS
    _WORKFLOW_SKILL_AVAILABLE = True
except ImportError:  # noqa: BLE001
    _WORKFLOW_SKILL_AVAILABLE = False


class BrainRegionAndVisualMemoryMixin:
    """脑区初始化和视觉记忆Mixin

    提供脑区初始化和视觉记忆相关的方法。
    依赖主类的以下实例变量和方法：
    - self._reg: 组件注册表
    - self._regions: 脑区字典
    - self._corpus_callosum: 胼胝体
    - self._workflow_registry: 工作流注册表
    - self._visual_memory_retriever: 视觉记忆检索器
    - self._visual_memory_writeback: 视觉记忆回写
    - self._visual_semantic_bridge: 视觉语义桥接
    - 以及其他全脑模型相关的方法和属性
    """

    def _init_corpus_callosum(self):
        """初始化胼胝体 — 注册左右半球和标准纤维束

        双脑体工作流 Phase 1（双脑体分工专项方案 §四）：
          - 左半球：workflow_role = "builder"（构建者，扫描架构→自组装→注入权重）
          - 右半球：workflow_role = "reviewer"（审查者，验证匹配性/完整性/推理可行性）
          - 专用纤维束：builder_result (L→R) + reviewer_feedback (R→L)
            （已通过 STANDARD_TRACTS 自动注册，此处做存在性双保险检查）
        """
        try:
            cc = CorpusCallosum()
            # [P494 修复] 按细胞分化逻辑：先有基础结构（胼胝体本体），左右共建者（分工）在
            # 同一结构上分化。register_hemisphere 幂等保留现有——此处复用现有半球并施加
            # lateralization/workflow_role，而非 new 后覆盖（覆盖会丢失另一处设置的 processor）。
            left_hemi = cc.get_hemisphere("left")
            if left_hemi is None:
                left_hemi = cc.register_hemisphere(
                    "left", Hemisphere("left", lateralization=["reasoning", "language", "decision"]))
            else:
                for _d in ("reasoning", "language", "decision"):
                    left_hemi.add_domain(_d)
            right_hemi = cc.get_hemisphere("right")
            if right_hemi is None:
                right_hemi = cc.register_hemisphere(
                    "right", Hemisphere("right", lateralization=["vision", "audio", "touch"]))
            else:
                for _d in ("vision", "audio", "touch"):
                    right_hemi.add_domain(_d)
            # Phase 1: 双脑体工作流角色绑定（施加到实际生效实例）
            left_hemi.set_workflow_role("builder")
            right_hemi.set_workflow_role("reviewer")
            left_hemi.activate()
            right_hemi.activate()

            # Phase 1: 专用纤维束双保险注册
            # （通常已通过 create_standard_tracts 自动注册；如缺失则手动补齐）
            tracts = cc.list_tracts() if hasattr(cc, "list_tracts") else list(cc._tracts.keys())
            if "builder_result" not in tracts or "reviewer_feedback" not in tracts:
                try:
                    from common.L4_0_engines.modeling.corpus_callosum import (
                        BuilderResultTract, ReviewerFeedbackTract,
                    )
                    if "builder_result" not in tracts and hasattr(cc, "register_tract"):
                        cc.register_tract("builder_result", BuilderResultTract())
                    if "reviewer_feedback" not in tracts and hasattr(cc, "register_tract"):
                        cc.register_tract("reviewer_feedback", ReviewerFeedbackTract())
                    _logger.info(
                        "[胼胝体] 补齐双脑体专用纤维束注册: builder_result, reviewer_feedback"
                    )
                except Exception as te:  # noqa: BLE001
                    handle_init_error("visual_memory_mixin", te, logger=_logger)
                    _logger.warning(
                        "[胼胝体] 专用纤维束补齐失败(降级): %s", te,
                    )

            # Phase 2: 向左右半球注册双脑体工作流处理器（builder/reviewer）
            # 注册后可通过 hemi.process(data, skill_id=SKILL_ID) 调度
            try:
                SKILL_ID = "dual_brain_builder_reviewer"
                left_hemi.register_processor(SKILL_ID, self._builder_process)
                right_hemi.register_processor(SKILL_ID, self._reviewer_process)
            except Exception as pe:  # noqa: BLE001
                handle_init_error("visual_memory_mixin", pe, logger=_logger)
                _logger.warning(
                    "[胼胝体] 双脑体处理器注册失败(降级): %s", pe,
                )

            self._corpus_callosum = cc
            final_tracts = (
                len(cc.list_tracts())
                if hasattr(cc, "list_tracts")
                else len(getattr(cc, "_tracts", {}))
            )
            self._record_activation_success(
                "corpus_callosum",
                tracts=final_tracts,
                left_role=left_hemi.get_workflow_role(),
                right_role=right_hemi.get_workflow_role(),
                has_builder_result_tract=("builder_result" in (
                    cc.list_tracts() if hasattr(cc, "list_tracts") else list(cc._tracts.keys())
                )),
                has_reviewer_feedback_tract=("reviewer_feedback" in (
                    cc.list_tracts() if hasattr(cc, "list_tracts") else list(cc._tracts.keys())
                )),
            )
            _logger.info(
                "[胼胝体] 初始化完成: %d 条纤维束, 左半球(builder:认知)+右半球(reviewer:感知)",
                final_tracts,
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("visual_memory_mixin", e, logger=_logger)
            _logger.warning("[胼胝体] 初始化失败: %s。脑区间信号传递将受限。", e, exc_info=True)
            self._record_activation_failure(
                "corpus_callosum", "init_error",
                f"胼胝体初始化失败: {e}",
                error=str(e),
            )

    def _init_workflow_registry(self):
        """初始化工作流注册表 — 注册并激活内置 Skill

        将系统基础工作流（构建审查/种子注入/认知梯度/信息流）封装为 Skill，
        通过 WorkflowRegistry 动态管理，实现工作流的加载/卸载/编排。
        设计文档: docs/design/脑区工作流动态扩展专项方案.md
        """
        try:
            registry = WorkflowRegistry()
            cc = self._corpus_callosum
            # 优先用公开 API get_hemisphere，回退到 _hemispheres 属性
            get_hemi = getattr(cc, "get_hemisphere", None)
            if callable(get_hemi):
                hemispheres = {
                    "left": get_hemi("left"),
                    "right": get_hemi("right"),
                }
            else:
                hemispheres = {
                    "left": cc._hemispheres.get("left") if hasattr(cc, "_hemispheres") else None,
                    "right": cc._hemispheres.get("right") if hasattr(cc, "_hemispheres") else None,
                }

            # 注册内置 Skill，通过 default_config 注入 assembler 引用
            # （避免 Skill 与 assembler 循环依赖）
            registered_count = 0
            for skill_class in BUILTIN_SKILLS:
                try:
                    sid = registry.register(
                        skill_class,
                        default_config={"assembler": self},
                    )
                    if sid:
                        registered_count += 1
                except Exception as se:  # noqa: BLE001
                    handle_init_error("visual_memory_mixin", se, logger=_logger)
                    _logger.warning(
                        "[工作流] 注册 Skill %s 失败: %s",
                        getattr(skill_class, "SKILL_ID", "?"), se,
                    )

            # 激活已注册的 Skill（优雅降级：单个失败不影响其他）
            activated_count = 0
            for sid in registry.list_registered():
                try:
                    if registry.activate(sid, cc, hemispheres):
                        activated_count += 1
                except Exception as ae:  # noqa: BLE001
                    handle_init_error("visual_memory_mixin", ae, logger=_logger)
                    _logger.warning(
                        "[工作流] 激活 Skill %s 失败: %s", sid, ae,
                    )

            self._workflow_registry = registry
            self._record_activation_success(
                "workflow_registry",
                registered=registered_count,
                activated=activated_count,
            )
            _logger.info(
                "[工作流] 注册表初始化完成: 已注册 %d, 已激活 %d 个 Skill",
                registered_count, activated_count,
            )

            # 创建学习型 Skill 产出工厂（脑区工作流动态扩展 Phase 3）
            # 桥接 KnowledgeDistiller + WorkflowRegistry + TrainingPipelineController
            self._skill_factory = None
            try:
                from common.L4_0_engines.modeling.workflow.learned import SkillFactory
                # 尝试获取 KnowledgeDistiller（可能未初始化，优雅降级）
                distiller = getattr(self, "_distiller", None) or getattr(
                    self, "_knowledge_distiller", None
                )
                factory = SkillFactory(
                    registry=registry,
                    distiller=distiller,
                    maturation_tracker=None,  # 可选组件，暂不接入
                    config={},
                )
                self._skill_factory = factory

                # 连接到训练管道控制器（如果已可用）
                pipe_ctrl = getattr(self, "_training_pipeline_controller", None)
                if pipe_ctrl is not None and hasattr(pipe_ctrl, "set_skill_factory"):
                    pipe_ctrl.set_skill_factory(factory)
                    _logger.info(
                        "[工作流] SkillFactory 已连接到训练管道控制器"
                    )
                else:
                    _logger.info(
                        "[工作流] SkillFactory 已创建，训练管道控制器暂未就绪，"
                        "将在训练开始时连接"
                    )
            except Exception as sf_err:  # noqa: BLE001
                handle_init_error("visual_memory_mixin", sf_err, logger=_logger)
                _logger.warning(
                    "[工作流] SkillFactory 创建失败: %s。学习型 Skill 产出不可用。",
                    sf_err, exc_info=True,
                )

            # 加载组合 Skill 配置（脑区工作流动态扩展 Phase 4）
            # 从 configs/services/pipelines/composite_skills.yaml 加载组合 Skill 定义
            try:
                composite_count = registry.load_composites_from_yaml(
                    auto_activate=True,
                    corpus_callosum=self._corpus_callosum,
                    hemispheres=hemispheres,
                )
                if composite_count > 0:
                    _logger.info(
                        "[工作流] 加载 %d 个组合 Skill", composite_count
                    )
            except Exception as cs_err:  # noqa: BLE001
                handle_init_error("visual_memory_mixin", cs_err, logger=_logger)
                _logger.warning(
                    "[工作流] 组合 Skill 加载失败: %s。组合编排不可用。",
                    cs_err, exc_info=True,
                )
        except Exception as e:  # noqa: BLE001
            handle_init_error("visual_memory_mixin", e, logger=_logger)
            _logger.warning(
                "[工作流] 注册表初始化失败: %s。工作流动态扩展将不可用。", e,
                exc_info=True,
            )
            self._record_activation_failure(
                "workflow_registry", "init_error",
                f"工作流注册表初始化失败: {e}",
                error=str(e),
            )

    def set_training_pipeline_controller(self, controller):
        """重写：注入训练管道控制器时自动连接 SkillFactory

        脑区工作流动态扩展 Phase 3：当训练管道控制器延迟注入时，
        自动将已创建的 SkillFactory 连接到它，实现训练钩子自动注册。
        """
        # 调用父类方法（通过 MRO 链）
        super_method = getattr(super(), "set_training_pipeline_controller", None)
        if callable(super_method):
            super_method(controller)

        # 自动连接 SkillFactory（如果已创建）
        factory = getattr(self, "_skill_factory", None)
        if factory is not None and controller is not None:
            if hasattr(controller, "set_skill_factory"):
                try:
                    controller.set_skill_factory(factory)
                    _logger.info(
                        "[工作流] SkillFactory 延迟连接到训练管道控制器"
                    )
                except Exception as e:  # noqa: BLE001
                    handle_init_error("visual_memory_mixin", e, logger=_logger)
                    _logger.warning(
                        "[工作流] SkillFactory 延迟连接失败: %s", e
                    )

    def _transmit_inter_region(self, state: Dict[str, Any]):
        """通过胼胝体在脑区间传递信号 — 感知半球 → 认知半球

        在 sensory_input 阶段后调用，将各模态编码传递到认知侧。
        """
        if self._corpus_callosum is None:
            return
        cc = self._corpus_callosum
        # 感知 → 认知的纤维束映射
        tract_map = {
            "visual_encoded": "visual",
            "audio_encoded": "auditory",
        }
        for state_key, tract_name in tract_map.items():
            data = state.get(state_key)
            if data is None:
                continue
            try:
                result = cc.transmit(
                    source="right", target="left",
                    data=data, tract_name=tract_name,
                )
                if result is not None:
                    # 纤维束返回的是嵌套dict，提取原始tensor数据
                    # 结构: {"visual_encoded": {"raw": tensor}}
                    if isinstance(result, dict):
                        for vk in ("visual_encoded", "auditory_encoded", state_key):
                            if vk in result:
                                inner = result[vk]
                                if isinstance(inner, dict) and "raw" in inner:
                                    result = inner["raw"]
                                elif isinstance(inner, torch.Tensor):
                                    result = inner
                                break
                    state[f"cognitive_{state_key}"] = result
            except Exception as e:
                _logger.debug("认知状态提取失败: %s", e)

    def _transmit_inferior_longitudinal(self, state: Dict[str, Any]):
        """下纵束（枕颞束 ILF）— 视觉 → 记忆/语义 同侧长程直达

        与 _transmit_inter_region（跨半球胼胝体）本质不同：
        - 胼胝体：感知半球 → 认知半球（跨左右脑），走 transmit(source, target)
        - 下纵束：枕叶（视觉）→ 颞叶（记忆/语义）同侧长程，不跨左右半球，
          走 get_tract("inferior_longitudinal").forward() 直达。

        作用：把视觉特征投影进语义记忆表征空间，产出
        - visual_semantic_vector：底层语义（供语义/认知组件）
        - visual_memory_trace：记忆检索码（供记忆/回写组件）
        - visual_memory_meta：来源与维度元数据
        从而打通"看到的 ↔ 记住了/认识的"闭环。
        """
        if self._corpus_callosum is None:
            return
        data = state.get("visual_encoded")
        if data is None:
            return
        tract = self._corpus_callosum.get_tract("inferior_longitudinal")
        if tract is None:
            return
        try:
            result = tract.forward(data, DIRECTION_BIDIRECTIONAL)
        except Exception as e:
            _logger.debug("下纵束传递失败: %s", e)
            return
        if not isinstance(result, dict):
            return
        semantic = result.get("semantic_embedding")
        if semantic is None:
            _logger.debug("下纵束：视觉特征为空，未产出语义/记忆表征")
            return
        state["visual_semantic_vector"] = semantic
        state["visual_memory_trace"] = result.get("memory_embedding")
        state["visual_memory_meta"] = {
            "origin": "visual",
            "track": "inferior_longitudinal",
            "visual_dim": result.get("visual_dim", 0),
        }

    def _init_visual_memory_retriever(self):
        """初始化下纵束记忆检索引擎 — HybridRetriever 真实余弦召回

        把 ILF 产出的视觉记忆检索码接入脑区层记忆闭环。
        L8 优雅降级：HybridRetriever 不可导入时置 None，跳过记忆闭环，
        不影响其它脑区激活与信息流。
        """
        if not _HBR_AVAILABLE:
            _logger.info("[下纵束] HybridRetriever 不可用，视觉记忆闭环降级跳过")
            return
        cfg = self._visual_memory_cfg
        try:
            self._visual_memory_retriever = HybridRetriever(
                embedding_dim=int(cfg.get("embedding_dim", 128)),
                dense_weight=float(cfg.get("dense_weight", 0.7)),
                sparse_weight=float(cfg.get("sparse_weight", 0.3)),
                use_fts5=False,
            )
            self._record_activation_success(
                "visual_memory_retriever",
                embedding_dim=int(cfg.get("embedding_dim", 128)),
                top_k=int(cfg.get("top_k", 3)),
                memory_size=int(cfg.get("memory_size", 50)),
            )
            _logger.info(
                "[下纵束] 视觉记忆检索引擎已启用: embedding_dim=%d, top_k=%d, memory_size=%d",
                int(cfg.get("embedding_dim", 128)),
                int(cfg.get("top_k", 3)),
                int(cfg.get("memory_size", 50)),
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("visual_memory_mixin", e, logger=_logger)
            _logger.warning("[下纵束] 视觉记忆检索引擎初始化失败(降级): %s", e)
            self._visual_memory_retriever = None
            self._record_activation_failure(
                "visual_memory_retriever", "init_error",
                f"视觉记忆检索引擎初始化失败: {e}", error=str(e),
            )

    def _retrieve_visual_memory(self, state: Dict[str, Any]):
        """下纵束 → 语义记忆回看闭环（真实余弦召回，非占位）

        把 ILF 产出的视觉记忆检索码接入 HybridRetriever 密集余弦召回，打通
        "看到 ↔ 想起相似经历/记住的"的脑区层记忆闭环。

        顺序固定为「先检索、后写入」：
          - 先检索：用本次视觉记忆检索码查询过去记忆，当前尚未入库，避免自匹配。
          - 后写入：把本次"看到"编码为新记忆，供后续回看。
        L8 优雅降级：检索器不可用 / 无视觉记忆检索码 / 检索异常时跳过，不崩溃。
        """
        retriever = self._visual_memory_retriever
        if retriever is None:
            return
        query = state.get("visual_memory_trace")
        if query is None:
            return
        import numpy as np
        q = np.asarray(query, dtype=np.float32)
        top_k = int(self._visual_memory_cfg.get("top_k", 3))
        try:
            hits = retriever.retrieve(query_embedding=q, top_k=top_k)
            state["visual_memory_retrieval"] = {
                "hits": [{"id": cid, "score": float(score)} for cid, score in hits],
                "top_k": top_k,
                "memory_size": retriever.get_stats().get("total_documents", 0),
            }
            _logger.debug(
                "[下纵束] 视觉记忆回看: hits=%d, memory_size=%d",
                len(hits), state["visual_memory_retrieval"]["memory_size"],
            )
        except Exception as e:
            _logger.debug("视觉记忆检索失败(降级): %s", e)
            return
        # 写入：把本次"看到"的视觉记忆检索码编码进记忆库（供后续回看）
        doc_id = f"visual_memory::{self._tick_count}::{len(retriever._doc_embeddings)}"
        try:
            retriever.index_document(
                doc_id, q,
                metadata={
                    "origin": "visual",
                    "track": "inferior_longitudinal",
                    "tick": self._tick_count,
                },
            )
        except Exception as e:
            _logger.debug("视觉记忆编码失败(降级): %s", e)
        self._trim_visual_memory()

    def _trim_visual_memory(self):
        """控制下纵束记忆库规模 — 仅保留最近 memory_size 条记忆 (FIFO)"""
        retriever = self._visual_memory_retriever
        if retriever is None:
            return
        max_size = int(self._visual_memory_cfg.get("memory_size", 50))
        total = len(retriever._doc_embeddings)
        if total <= max_size:
            return
        excess = total - max_size
        for doc_id in sorted(retriever._doc_embeddings.keys())[:excess]:
            retriever._doc_embeddings.pop(doc_id, None)
            retriever._doc_metadata.pop(doc_id, None)

    def _init_visual_memory_writeback(self):
        """初始化系统级结构化记忆回填 — ReflectionLoop + MemoryRecall

        P115 方向②：把 ILF 产出的 visual_memory_trace(128 维) 作为记忆检索码回填到
        ReflectionLoop 的真实结构化记忆（落盘 jsonl），MemoryRecall 从中读取召回，
        让"看到↔想起"闭环从 HybridRetriever 向量库上卷到系统级记忆。

        L8 优雅降级：ReflectionLoop/MemoryRecall 不可导入或初始化失败时置 None，
        跳过回填链路，不影响其它脑区激活与信息流。
        """
        if not _WRITEBACK_MEMORY_AVAILABLE:
            _logger.info("[下纵束] ReflectionLoop/MemoryRecall 不可用，记忆回写链路降级跳过")
            return
        cfg = self._visual_writeback_cfg
        try:
            self._reflection_loop = ReflectionLoop.get_instance()
            if self._reflection_loop is None or not getattr(
                    self._reflection_loop, "ok", False):
                _logger.warning("[下纵束] ReflectionLoop 未激活(降级跳过记忆回写)")
                self._reflection_loop = None
                return
            self._memory_recall = MemoryRecall.get_instance()
            self._record_activation_success(
                "visual_memory_writeback",
                notes_count=len(getattr(self._reflection_loop, "_notes", []) or []),
                recall_ok=bool(getattr(self._memory_recall, "ok", False)),
            )
            _logger.info(
                "[下纵束] 系统级结构化记忆回写已启用: notes=%d, recall_ok=%s",
                len(getattr(self._reflection_loop, "_notes", []) or []),
                bool(getattr(self._memory_recall, "ok", False)),
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("visual_memory_mixin", e, logger=_logger)
            _logger.warning("[下纵束] 结构化记忆回写初始化失败(降级): %s", e)
            self._reflection_loop = None
            self._memory_recall = None
            self._record_activation_failure(
                "visual_memory_writeback", "init_error",
                f"结构化记忆回写初始化失败: {e}", error=str(e),
            )

    def _writeback_visual_memory(self, state: Dict[str, Any]):
        """下纵束 → 系统级结构化记忆回填（ReflectionLoop 真实落盘）

        把 ILF 产出的 visual_memory_trace 作为记忆检索码，结构化编码为
        ReflectionLoop note（goal/action 契约），回填到系统级结构化记忆，
        从而让 MemoryRecall.recall(goal) 能从系统级记忆召回"曾经看到的"。

        设计：视觉记忆不是失败经验，category 用 "visual_memory" 区分；
        goal 用视觉来源命名空间，action 存视觉记忆检索码摘要 + 来源元数据，
        保持 note 契约字段可审计、可钻取（note_id 由 _gen_note_id 幂等生成）。
        L8 优雅降级：回写器不可用 / 无视觉记忆检索码 / 回填异常时跳过，不崩溃。
        """
        refl = self._reflection_loop
        if refl is None:
            return
        trace = state.get("visual_memory_trace")
        if trace is None:
            return
        meta = state.get("visual_memory_meta") or {}
        import time as _time
        try:
            import numpy as np
            t = np.asarray(trace, dtype=np.float32).ravel()
            if t.size == 0:
                return
            # 视觉来源检索命名空间：trace 摘要 + 来源元数据（回填到 goal/action 契约）
            trace_action = (
                f"[visual_memory:{meta.get('origin', 'visual')}] "
                f"tick={self._tick_count} dim={int(meta.get('visual_dim', t.size))} "
                f"sum={float(t.sum()):.3f}"
            )
            note = {
                "time": _time.strftime("%Y-%m-%d %H:%M:%S"),
                "goal": str(meta.get("goal",
                            self._visual_writeback_cfg.get("goal", "[visual_memory]"))),
                "action": trace_action,
                "category": "visual_memory",
                "error": "",
            }
            refl._append_note(note)
            state["visual_memory_writeback"] = {
                "note_id": note.get("note_id", ""),
                "goal": note["goal"],
                "action": note["action"],
                "category": note["category"],
                "notes_count": len(getattr(refl, "_notes", []) or []),
            }
            _logger.debug(
                "[下纵束] 视觉记忆已回填系统级结构化记忆: goal=%s notes=%d",
                note["goal"], state["visual_memory_writeback"]["notes_count"],
            )
        except Exception as e:
            _logger.debug("视觉记忆回填失败(降级): %s", e)
            return

    def _init_visual_semantic_bridge(self):
        """初始化下纵束语义桥接器 — SemanticBridge 视觉语义 → 认知矩阵

        把 ILF 产出的 visual_semantic_vector(512 维) 喂入 SemanticBridge.update_cognitive_matrix，
        更新认知矩阵状态（energy/attention/entropy/state_vector），打通"视觉语义 → 认知"链路。
        P115 方向③：SemanticBridge.d_model=512 与 ILF semantic_dim=512 刻意对齐。

        L8 优雅降级：SemanticBridge 不可导入/初始化失败时置 None，跳过链路，
        不影响其它脑区激活与信息流。
        """
        if not _SEMANTIC_BRIDGE_AVAILABLE:
            _logger.info("[下纵束] SemanticBridge 不可用，视觉语义→认知链路降级跳过")
            return
        cfg = self._visual_semantic_cfg
        try:
            self._semantic_bridge = SemanticBridge(
                d_model=int(cfg.get("d_model", 512)),
                cognitive_dim=int(cfg.get("cognitive_dim", 240)),
                intent_dim=int(cfg.get("intent_dim", 128)),
                num_intents=int(cfg.get("num_intents", 20)),
                seed=int(cfg.get("seed", 42)),
            )
            self._record_activation_success(
                "visual_semantic_bridge",
                d_model=int(cfg.get("d_model", 512)),
                cognitive_dim=int(cfg.get("cognitive_dim", 240)),
            )
            _logger.info(
                "[下纵束] 视觉语义桥接器已启用: d_model=%d, cognitive_dim=%d",
                int(cfg.get("d_model", 512)),
                int(cfg.get("cognitive_dim", 240)),
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("visual_memory_mixin", e, logger=_logger)
            _logger.warning("[下纵束] 视觉语义桥接器初始化失败(降级): %s", e)
            self._semantic_bridge = None
            self._record_activation_failure(
                "visual_semantic_bridge", "init_error",
                f"视觉语义桥接器初始化失败: {e}", error=str(e),
            )

    def _update_visual_semantic_cognition(self, state: Dict[str, Any]):
        """下纵束 → 视觉语义 → 认知矩阵更新（SemanticBridge 真实投影）

        把 ILF 产出的 visual_semantic_vector(512 维) 喂入 SemanticBridge.update_cognitive_matrix，
        更新会话级认知矩阵状态（energy/attention/entropy/state_vector），并回写
        state["visual_cognitive_state"]。打通"看到 ↔ 认知"链路。

        设计：认知矩阵状态作为本装配器的会话级累积器（self._visual_cognitive_state），
        每 tick 视觉语义持续调制，形成"看到越多，认知越活"的闭环。
        L8 优雅降级：桥接器不可用 / 无视觉语义向量 / 更新异常时跳过，不崩溃。
        """
        bridge = self._semantic_bridge
        if bridge is None:
            return
        semantic_vec = state.get("visual_semantic_vector")
        if semantic_vec is None:
            return
        import numpy as np
        try:
            sv = np.asarray(semantic_vec, dtype=np.float32).ravel()
            # 防御：归一化到 d_model=512，避免变长视觉编码导致的维度错位
            if sv.size < bridge.d_model:
                pad = np.zeros(bridge.d_model, dtype=np.float32)
                pad[:sv.size] = sv
                sv = pad
            energy = self._visual_cognitive_state.get("energy", 0.5)
            attention = self._visual_cognitive_state.get("attention", 0.5)
            updated = bridge.update_cognitive_matrix(
                sv, self._visual_cognitive_state, energy, attention)
            # 仅合并认知键，丢弃绘画专用 painting_progress 键（避免绘画语义泄漏到视觉认知）
            for k in ("energy", "attention", "entropy", "state_vector"):
                if k in updated:
                    self._visual_cognitive_state[k] = updated[k]
            state["visual_cognitive_state"] = dict(self._visual_cognitive_state)
            _logger.debug(
                "[下纵束] 视觉语义→认知: energy=%.3f attention=%.3f entropy=%.3f",
                state["visual_cognitive_state"]["energy"],
                state["visual_cognitive_state"]["attention"],
                state["visual_cognitive_state"]["entropy"],
            )
        except Exception as e:
            _logger.debug("视觉语义→认知更新失败(降级): %s", e)

