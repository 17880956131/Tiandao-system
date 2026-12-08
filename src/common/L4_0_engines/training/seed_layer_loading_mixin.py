# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 种子层加载Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含种子层加载相关的方法：
- _load_seed_layers: 三版本预训练种子世代化叠加注入
- _compute_cognitive_gradient: 计算认知梯度
- _register_seed_provenance: 注册种子来源

设计理念：
- 权重作为世代快照注入 CognitiveWeightStack，不做静态加权平均
- 保留每代快照而非合并，以保持代际认知梯度计算能力
- 逐代 push 而非平均成一个静态权重集
- 认知梯度 = 相邻世代权重之差

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)


class SeedLayerLoadingMixin:
    """种子层加载Mixin

    提供种子层加载相关的方法。
    依赖主类的以下实例变量和方法：
    - self._reg: 组件注册表
    - self._regions: 脑区字典
    - self._preload_report: 预加载报告
    - self._activation_status: 激活状态
    - 以及其他全脑模型相关的方法和属性
    """

    def _load_seed_layers(self) -> int:
        """Phase 1.5: 三版本预训练种子世代化叠加注入。

        从 pretrained.yaml 读取 sources 列表，按代际顺序提取每个 GGUF 种子权重，
        逐代 push 到 CognitiveWeightStack 保留世代快照，计算认知梯度，
        然后注入到 SelfAssemblingModel。

        核心原则（硬约束 project_memory.md L24/L31/L34）：
          - 权重作为世代快照注入 CognitiveWeightStack，不做静态加权平均
          - 保留每代快照而非合并，以保持代际认知梯度计算能力
          - 逐代 push 而非平均成一个静态权重集
          - 认知梯度 = 相邻世代权重之差: ∇C[n→n+1] = W(gen[n+1]) - W(gen[n])

        代际顺序（按发布时间，非按大小或分数）：
          gen1: Qwen2.5-0.5B-Instruct (Q4_K_M)  — 2024年 基础语言层
          gen2: Qwen3-0.6B (Q4_K_M)             — 2025年初 语义推理层
          gen3: Qwen3.5-0.8B (Q3_K_M)           — 2025年末 工具调用+深度思考层

        认知梯度指标：
          - 梯度范数 ‖∇C‖₂: 认知变化强度
          - 方向余弦 cos(∇C₁,∇C₂): 演化方向一致性
            >0.5 线性演化 / -0.5~0.5 正交变化 / <-0.5 振荡回退

        Returns:
            成功注入的参数总数
        """
        import os
        import yaml

        # 读取 pretrained.yaml 获取三版本种子配置
        # [P327] 优先走配置路由（pretrained.yaml 可能已迁移到 configs/model/）；
        # 路由不可用时回退旧相对路径（L8，不崩）。
        pretrained_cfg_path = None
        try:
            from common.L3_0_base.config.config_router import (get_config_path as _get_cfg)
            pretrained_cfg_path = _get_cfg("pretrained", required=False)
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            _logger.debug("_load_seed_layers 执行失败: %s", e)
            pretrained_cfg_path = None
        if not pretrained_cfg_path:
            for p in ("configs/model/pretrained.yaml", "configs/model/pretrained.yaml", "../configs/model/pretrained.yaml"):
                if os.path.exists(p):
                    pretrained_cfg_path = p
                    break
        if not pretrained_cfg_path:
            _logger.debug("Phase1.5: pretrained.yaml 不存在，跳过种子叠加")
            return 0

        try:
            with open(pretrained_cfg_path, "r", encoding="utf-8") as f:
                pt_cfg = yaml.safe_load(f) or {}
        except Exception as e:
            _logger.warning("Phase1.5: 读取 pretrained.yaml 失败: %s", e)
            return 0

        pretrained = pt_cfg.get("pretrained", {})
        if not pretrained.get("enabled", False):
            _logger.debug("Phase1.5: pretrained.enabled=false，跳过种子叠加")
            return 0

        # 获取种子源列表（新格式 sources 或旧格式 source 回退）
        sources = pretrained.get("sources", [])
        blend_method = pretrained.get("blend_method", "weighted_sum")
        # [P本专项] 目标参数命名空间（P363 配置化，P678 four_head 分支消费点）：
        #   默认 self_assembling 与历史逐键一致；four_head 输出 layers.N.* 与当前四头键对齐。
        #   不硬编码：值来自 pretrained.yaml，缺省回退 self_assembling 零回归。
        target_namespace = pretrained.get("target_namespace", "self_assembling")

        # 旧格式回退：单 source 转为单元素列表
        if not sources and pretrained.get("source"):
            sources = [{"path": pretrained["source"], "role": "legacy", "alpha": 1.0}]

        if not sources:
            _logger.debug("Phase1.5: 无种子源配置，跳过")
            return 0

        # 种子文件存在性检测 + 自动降级（硬约束 L13 动态激活+优雅降级）
        # 符合用户硬约束：所有模块必须先激活无失败，失败模块记日志+失败原因，不崩溃
        auto_disable = pretrained.get("auto_disable_on_missing_seed", True)
        missing_seeds = [s.get("path", "?") for s in sources if not os.path.exists(s.get("path", ""))]
        if missing_seeds:
            if auto_disable:
                _logger.warning(
                    "Phase1.5: 种子文件缺失，自动降级为 realtime 模式（随机初始化从零训练）。"
                    "缺失文件: %s。如需启用种子叠加，请下载文件后重试。",
                    ", ".join(missing_seeds),
                )
                self._record_activation_failure(
                    "seed_loading", "missing_seed_files",
                    f"缺失 {len(missing_seeds)} 个种子文件，自动降级为 realtime",
                    missing_files=missing_seeds,
                )
                return 0
            else:
                _logger.error(
                    "Phase1.5: 种子文件缺失且 auto_disable_on_missing_seed=false，"
                    "无法继续。缺失文件: %s",
                    ", ".join(missing_seeds),
                )
                self._record_activation_failure(
                    "seed_loading", "missing_seed_files_strict",
                    f"缺失 {len(missing_seeds)} 个种子文件，严格模式不降级",
                    missing_files=missing_seeds,
                )
                return 0

        # 延迟导入（避免循环依赖和启动时间开销）
        try:
            from common.L2_0_tools.seeds.pretrained_inject import gguf_to_state_dict
            from common.L2_0_tools.seeds.cross_arch_proj import CrossArchitectureProjection
            from common.L2_0_tools.modeling.weights.cognitive_stack import CognitiveWeightStack
        except ImportError as e:
            _logger.warning("Phase1.5: 种子提取/堆栈模块不可用: %s", e)
            self._record_activation_failure(
                "seed_loading", "import_error",
                f"种子模块导入失败: {e}",
            )
            return 0

        # 代际排序映射（按发布时间，非按大小或分数）
        # 硬约束 L30/L35: 必须按发布时间排序
        _GEN_ORDER = {
            "qwen2": 1, "qwen2.5": 1,
            "qwen3": 2,
            "qwen3.5": 3, "qwen35": 3,
        }

        def _gen_sort_key(spec):
            """按发布代际排序，确保认知梯度方向有意义。"""
            role = spec.get("role", "").lower()
            name = os.path.basename(spec.get("path", "")).lower()
            for key, order in _GEN_ORDER.items():
                if key in role or key in name:
                    return order
            return 99  # 未知版本排最后

        # 按代际排序（非按 alpha 或文件大小）
        sorted_sources = sorted(sources, key=_gen_sort_key)

        # 创建认知权重堆栈
        # 硬约束 L24/L34: 逐代 push，不做静态加权平均
        stack = CognitiveWeightStack(
            max_generations=5,
            blend_method=blend_method,
        )

        loaded_versions: list = []
        # 世代快照列表（保留每代快照，不合并）
        # 硬约束 L31: preserve per-generation snapshots instead of merging
        generation_snapshots: list = []  # [(state_dict, alpha, role, gen_order), ...]

        for spec in sorted_sources:
            seed_path = spec.get("path", "")
            role = spec.get("role", "unknown")
            alpha = spec.get("alpha", 1.0)

            if not seed_path or not os.path.exists(seed_path):
                _logger.warning(
                    "Phase1.5: 种子文件不存在 (%s): %s。该世代跳过，继续处理其他世代。",
                    role, seed_path,
                )
                self._record_activation_failure(
                    "seed_loading", "seed_file_not_found",
                    f"种子文件不存在: {role} ({seed_path})",
                    role=role, seed_path=seed_path,
                )
                continue

            try:
                # 从 GGUF 提取权重 → 目标命名空间 state_dict（P678 four_head 分支由配置驱动）
                # [2026-08-01] gguf_to_state_dict 新增第 5 返回值：fingerprint
                # （build_qwen_to_tiandao_mapping 已作为向后兼容别名存在，不需改调用点）
                res = gguf_to_state_dict(seed_path, target_namespace=target_namespace)
                state_dict, config, vocab, quant_fmt, fingerprint = res
                if not state_dict:
                    _logger.warning("Phase1.5: GGUF 提取为空: %s", seed_path)
                    self._record_activation_failure(
                        "seed_loading", "gguf_extract_empty",
                        f"GGUF 提取为空: {seed_path}",
                        role=role, seed_path=seed_path,
                    )
                    continue

                # [Phase 1-4 兜底] unknown / low confidence → 跳过权重注入，不中断世代化
                need_confirm = bool(fingerprint and fingerprint.get("user_confirmation_required", False))
                if need_confirm:
                    _logger.warning(
                        "Phase1.5: 指纹需要用户确认 arch=%s confidence=%.2f。"
                        "按自组装方案 §3.3 兜底：该种子仅生成指纹信息，不注入权重。",
                        fingerprint.get("arch_family", "?"),
                        fingerprint.get("confidence", 0.0),
                    )
                    self._record_activation_failure(
                        "seed_loading", "fingerprint_needs_user_confirmation",
                        f"arch={fingerprint.get('arch_family')} confidence="
                        f"{fingerprint.get('confidence', 0.0):.2f}，跳过权重注入",
                        role=role, seed_path=seed_path, fingerprint=fingerprint,
                    )
                    continue

                # 硬约束 L36: fingerprint.num_layers 不超过 6（上游已裁剪）
                fp_layers = int(fingerprint.get("num_layers", 0)) if fingerprint else 0
                if fp_layers > 6:
                    _logger.warning(
                        "Phase1.5: fingerprint num_layers=%d 超过硬约束 6（可能上游未裁剪）。"
                        "自动裁剪为 6（硬约束 L36）。", fp_layers,
                    )
                    fingerprint["num_layers"] = 6
                    fingerprint["num_layers_raw"] = fp_layers

                # 逐代 push 到 CognitiveWeightStack（保留世代快照）
                # 硬约束 L34: push each model generation sequentially
                gen = stack.push(
                    weights=state_dict,
                    phase=f"seed_{role}",
                    loss=0.0,
                    alpha=alpha,
                    metadata={
                        "source_path": seed_path,
                        "quant_format": quant_fmt,
                        "vocab_size": len(vocab),
                        "role": role,
                        "fingerprint": fingerprint,  # 2026-08-01：世代快照也保留指纹
                    },
                )

                # 保留每代快照（不合并）
                gen_order = _gen_sort_key(spec)
                generation_snapshots.append((state_dict, alpha, role, gen_order))
                loaded_versions.append(f"{role}(g{gen},α={alpha},{len(state_dict)}张量)")
                self._record_activation_success(
                    "seed_loading", role=role, generation=gen_order,
                    tensors=len(state_dict), alpha=alpha,
                )
                _logger.info(
                    "Phase1.5 种子提取: %s role=%s gen=%d α=%.2f 张量=%d 量化=%s",
                    os.path.basename(seed_path), role, gen_order, alpha,
                    len(state_dict), quant_fmt,
                )

            except Exception as e:
                _logger.warning(
                    "Phase1.5: 种子提取失败 (%s): %s。该世代跳过，继续处理其他世代。",
                    role, e, exc_info=True,
                )
                self._record_activation_failure(
                    "seed_loading", "gguf_extract_error",
                    f"种子提取失败: {role} - {e}",
                    role=role, seed_path=seed_path, error=str(e),
                )
                continue

        if not loaded_versions:
            _logger.info("Phase1.5: 无可用种子文件（可能尚未下载），跳过种子叠加")
            return 0

        # 计算代际认知梯度
        # 硬约束 L25/L27: 认知梯度 = 相邻世代权重之差
        cog_grad_info = self._compute_cognitive_gradient(stack, generation_snapshots)

        # [P445-G2] 持久化认知梯度产物到 assembler 实例状态，作为真实消费方：
        #   - _cognitive_stack / _generation_snapshots：此前为局部变量，函数返回即丢弃，
        #     导致 CognitiveGradientSkill._execute 经 getattr(assembler, "_cognitive_stack")
        #     永远拿不到数据（梯度算完即丢）。这里挂到实例上供 Skill 复用。
        #   - _last_cognitive_gradient_info：此前 cog_grad_info 仅用于打日志（见末尾
        #     _logger.info），不落状态；这里同时发布为可读状态，供 HUD/外部与 Skill 消费。
        self._cognitive_stack = stack
        self._generation_snapshots = generation_snapshots
        self._last_cognitive_gradient_info = {
            "success": bool(cog_grad_info),
            "gradient_info": cog_grad_info,
            "direction_cosine": cog_grad_info.get("direction_cosine"),
            "direction_interpretation": cog_grad_info.get(
                "direction_interpretation", "unknown"
            ),
            "error": None,
        }

        # 使用 CognitiveWeightStack 的 blend 结果注入
        # 注意：blend 产生统筹权重用于注入，但世代快照已保留用于梯度计算
        blended_sd = stack.blend(method=blend_method)
        if not blended_sd:
            _logger.warning("Phase1.5: 权重融合结果为空")
            return 0

        # [Phase 3] 架构驱动装配：根据指纹自动配置 SelfAssemblingModel 超参
        # 在权重注入前调用，确保模型架构与种子权重匹配
        _assembly_report = None
        if fingerprint and isinstance(fingerprint, dict):
            fp_arch = fingerprint.get("arch_family", "unknown")
            if fp_arch != "unknown" and not fingerprint.get("user_confirmation_required", False):
                for region_name, region in self._regions.items():
                    for comp_name, component in region.components.items():
                        if hasattr(component, "assemble_from_fingerprint"):
                            try:
                                _assembly_report = component.assemble_from_fingerprint(fingerprint)
                                if _assembly_report and _assembly_report.get("reconfigured"):
                                    _logger.info(
                                        "Phase3: 架构驱动装配完成 arch=%s "
                                        "d_model=%d→%d n_layers=%d→%d",
                                        fp_arch,
                                        _assembly_report["old_config"]["d_model"],
                                        _assembly_report["new_config"]["d_model"],
                                        _assembly_report["old_config"]["n_layers"],
                                        _assembly_report["new_config"]["n_layers"],
                                    )
                                    self._record_activation_success(
                                        "fingerprint_driven_assembly",
                                        arch=fp_arch,
                                        reconfigured=True,
                                        new_config=_assembly_report["new_config"],
                                    )
                                break  # 只对第一个 SelfAssemblingModel 调用
                            except Exception as asm_err:
                                _logger.warning(
                                    "Phase3: 架构驱动装配失败: %s（继续使用原有配置）",
                                    asm_err, exc_info=True,
                                )
                                self._record_activation_failure(
                                    "fingerprint_driven_assembly",
                                    "assemble_error",
                                    f"架构驱动装配失败: {asm_err}",
                                    error=str(asm_err),
                                )
                    if _assembly_report is not None:
                        break

        # 注入到 SelfAssemblingModel（脑区 language_system 的 model 组件）
        # [Phase 2] 集成跨架构投影层：shape 不匹配时自动投影（硬约束 L13：投影层不冻结）
        total_loaded = 0
        # 延迟创建投影管理器（按第一个组件的 d_model 确定目标维度）
        _cross_proj = None
        for region_name, region in self._regions.items():
            for comp_name, component in region.components.items():
                if not hasattr(component, "state_dict"):
                    continue
                try:
                    comp_sd = component.state_dict()
                    matched = 0
                    projected = 0
                    loaded_dict = {}
                    for key, tensor in blended_sd.items():
                        if key not in comp_sd:
                            continue
                        target_shape = comp_sd[key].shape
                        if target_shape == tensor.shape:
                            # shape 完全匹配 — 直接注入
                            loaded_dict[key] = tensor
                            matched += 1
                        else:
                            # [Phase 2] shape 不匹配 → 跨架构投影
                            if _cross_proj is None:
                                # 从组件推断目标维度
                                _target_dim = getattr(component, "d_model", _DEFAULT_TARGET_DIM)
                                _cross_proj = CrossArchitectureProjection(target_dim=_target_dim)
                                # 绑定 _auto_trainables（硬约束 L13：投影层注册为可训练）
                                _auto_t = getattr(self, "_auto_trainables", None)
                                if _auto_t is not None:
                                    _cross_proj.set_auto_trainables(_auto_t)
                                else:
                                    _auto_t = {}
                                    self._auto_trainables = _auto_t
                                    _cross_proj.set_auto_trainables(_auto_t)

                            # 提取源架构族名（从 fingerprint 或默认）
                            _src_arch = "unknown"
                            if fingerprint and isinstance(fingerprint, dict):
                                _src_arch = str(fingerprint.get("arch_family", "unknown"))

                            try:
                                proj_tensor = _cross_proj.project_weight(
                                    tensor, tuple(target_shape),
                                    param_name=key, source_arch=_src_arch,
                                )
                                if proj_tensor is not None:
                                    loaded_dict[key] = proj_tensor
                                    projected += 1
                            except Exception as proj_err:
                                _logger.debug(
                                    "Phase2: 投影失败 key=%s: %s（跳过该参数）",
                                    key, proj_err,
                                )

                    if matched + projected > 0:
                        component.load_state_dict(loaded_dict, strict=False)
                        total_loaded += matched + projected
                        if projected > 0:
                            _logger.info(
                                "Phase2: 组件 %s.%s 投影注入: matched=%d projected=%d",
                                region_name, comp_name, matched, projected,
                            )
                except Exception as e:
                    _logger.warning(
                        "Phase1.5: 组件 %s.%s 注入失败: %s。该组件跳过，继续处理其他组件。",
                        region_name, comp_name, e, exc_info=True,
                    )
                    self._record_activation_failure(
                        "seed_injection", "component_inject_error",
                        f"组件 {region_name}.{comp_name} 注入失败: {e}",
                        region=region_name, component=comp_name, error=str(e),
                    )

        # [Phase 2] 记录投影统计
        if _cross_proj is not None:
            proj_stats = _cross_proj.get_stats()
            if proj_stats["projections_created"] > 0:
                _logger.info(
                    "Phase2 跨架构投影统计: created=%d reused=%d projected=%d "
                    "skipped_same_dim=%d active=%d",
                    proj_stats["projections_created"],
                    proj_stats["projections_reused"],
                    proj_stats["tensors_projected"],
                    proj_stats["tensors_skipped_same_dim"],
                    proj_stats["active_projections"],
                )
                self._record_activation_success(
                    "cross_arch_projection",
                    projections_created=proj_stats["projections_created"],
                    tensors_projected=proj_stats["tensors_projected"],
                )

        # Provenance 追踪注册
        try:
            self._register_seed_provenance(sources, loaded_versions, stack)
            self._record_activation_success("provenance_registration", nodes=len(loaded_versions))
        except Exception as e:
            _logger.warning(
                "Phase1.5: provenance 注册失败: %s。权重已注入，但来源追溯记录不完整。",
                e, exc_info=True,
            )
            self._record_activation_failure(
                "provenance_registration", "register_error",
                f"provenance 注册失败: {e}",
                error=str(e),
            )

        _logger.info(
            "Phase1.5 三版本种子世代化叠加完成: %d世代push, %d参数注入 [%s]",
            len(loaded_versions), total_loaded, ", ".join(loaded_versions),
        )
        if cog_grad_info:
            _logger.info(
                "Phase1.5 认知梯度: %s, 方向余弦=%.4f (%s)",
                ", ".join(cog_grad_info.get("gradient_summary", [])),
                cog_grad_info.get("direction_cosine", 0.0),
                cog_grad_info.get("direction_interpretation", "unknown"),
            )

        return total_loaded

    def _compute_cognitive_gradient(self, stack, generation_snapshots: list) -> Dict[str, Any]:
        """计算代际认知梯度。

        硬约束 L25/L27: 认知梯度 = 相邻世代权重之差
          ∇C[n→n+1] = W(gen[n+1]) - W(gen[n])

        指标：
          - 梯度范数 ‖∇C‖₂: 认知变化强度
          - 方向余弦 cos(∇C₁,∇C₂): 演化方向一致性
            >0.5 线性演化 / -0.5~0.5 正交变化 / <-0.5 振荡回退

        Args:
            stack: CognitiveWeightStack 实例（已 push 多代）
            generation_snapshots: [(state_dict, alpha, role, gen_order), ...]

        Returns:
            认知梯度信息字典
        """
        if len(generation_snapshots) < 2:
            _logger.debug("Phase1.5: 世代数 < 2，无法计算认知梯度")
            return {}

        result: Dict[str, Any] = {
            "generations": len(generation_snapshots),
            "generation_names": [s[2] for s in generation_snapshots],
            "gradient_summary": [],
            "direction_cosine": None,
            "direction_interpretation": "unknown",
        }

        try:
            # 计算相邻世代梯度范数
            for i in range(len(generation_snapshots) - 1):
                sd_from, _, role_from, _ = generation_snapshots[i]
                sd_to, _, role_to, _ = generation_snapshots[i + 1]

                # 梯度 = W(gen[n+1]) - W(gen[n])（仅对同名同shape参数）
                grad_norm_sq = 0.0
                params_changed = 0
                for key, w_to in sd_to.items():
                    if key in sd_from:
                        w_from = sd_from[key]
                        if hasattr(w_from, 'shape') and hasattr(w_to, 'shape') and w_from.shape == w_to.shape:
                            diff = w_to.detach() - w_from.detach()
                            grad_norm_sq += float((diff ** 2).sum())
                            params_changed += 1

                import math
                grad_norm = math.sqrt(grad_norm_sq / max(params_changed, 1))
                result["gradient_summary"].append(
                    f"{role_from}→{role_to}: ‖∇C‖={grad_norm:.4f}, changed={params_changed}"
                )
                _logger.debug(
                    "Phase1.5 认知梯度 %s→%s: norm=%.4f changed=%d",
                    role_from, role_to, grad_norm, params_changed,
                )

            # 方向余弦（需要至少3代）
            if len(generation_snapshots) >= 3 and hasattr(stack, 'gradient_direction_cosine'):
                try:
                    from common.L2_0_tools.modeling.weights.cognitive_stack import classify_direction_cosine
                    cosine = stack.gradient_direction_cosine(
                        gen1_from=0, gen1_to=1,
                        gen2_from=1, gen2_to=2,
                    )
                    result["direction_cosine"] = cosine
                    result["direction_interpretation"] = classify_direction_cosine(cosine)
                except Exception as e:
                    _logger.debug("Phase1.5: 方向余弦计算失败: %s", e)

        except Exception as e:
            _logger.warning("Phase1.5: 认知梯度计算异常: %s", e)

        return result

    def _register_seed_provenance(self, sources: list, loaded_versions: list, stack) -> None:
        """注册三版本种子的 provenance 追踪节点。"""
        import time
        try:
            from common.L2_0_tools.weights.provenance import (
                ProvenanceTracker, DerivationMethod,
            )
        except ImportError as e:
            _logger.debug("_register_seed_provenance 执行失败: %s", e)
            return

        tracker = ProvenanceTracker()
        ts = int(time.time())

        # 为每个成功加载的种子版本注册独立 seed_import 节点
        seed_node_ids = []
        for i, (spec, ver_info) in enumerate(zip(sources, loaded_versions)):
            seed_path = spec.get("path", "")
            role = spec.get("role", f"seed_{i}")
            node_id = f"seed_{role}_{ts}"

            tracker.register_seed(
                node_id=node_id,
                source_model=os.path.basename(seed_path),
                license_type="apache-2.0",
                attribution="Qwen Team, Alibaba Cloud",
                metadata={"role": role, "alpha": spec.get("alpha", 1.0)},
            )
            seed_node_ids.append(node_id)

        # 注册融合节点（architecture_graft）
        if len(seed_node_ids) > 1:
            graft_id = f"seed_blended_{ts}"
            tracker.derive(
                node_id=graft_id,
                parent_id=seed_node_ids[-1],  # 以最后加载的版本为父节点
                derivation_method=DerivationMethod.ARCHITECTURE_GRAFT,
                training_steps=0,
                metadata={
                    "blend_method": stack._blend_method,
                    "seed_versions": seed_node_ids,
                    "description": "三版本迭代叠加融合种子",
                },
            )
            _logger.info("Phase1.5 provenance: %d种子 + 1融合节点已注册", len(seed_node_ids))

