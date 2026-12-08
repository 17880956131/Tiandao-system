# -*- coding: utf-8 -*-
"""
预训练注入 — 语言模型树构建与注入子模块（P168 拆分）

从 pretrained_inject.py 提取：build_language_model_tree / inject_language_model_tree_weights 等
主文件在末尾 re-export 本模块函数，外部 import 路径不变。
"""
from __future__ import annotations

import os
import re
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)
_logger = logger  # [P494] 兼容：代码用 _logger 而模块定义 logger，名称不匹配 NameError

def build_language_model_tree(seed_models: List[Dict[str, Any]],
                                hardware_max_d_model: int = 1024,
                                hardware_max_vocab: int = 50000,
                                hardware_max_layers: int = 6) -> Dict[str, Any]:
    """构建语言模型树 — 多预训练模型架构叠加合并

    核心：将多个预训练模型的架构特征合并为统一语言中枢的 model_spec。
    - 重复结构（embedding/norm/attention/ffn）合并：取最大维度作为公共主干
    - 不同方向（code/chat/embedding/reasoning）列出：作为方向标签记录
    - 输出统一 model_spec 用于 SelfAssemblingModel 初始化

    Args:
        seed_models: scan_pretrained_models 返回的种子模型列表
        hardware_max_d_model: 硬件上限 d_model
        hardware_max_vocab: 硬件上限 vocab_size
        hardware_max_layers: 硬件上限 n_layers

    Returns:
        {
            "model_spec": {d_model, n_heads, n_layers, vocab_size, ...},
            "merged_layers": [合并的层结构描述],
            "distinct_directions": [不同方向标签],
            "source_models": [来源模型信息],
            "tree_structure": {语言模型树结构描述},
        }
    """
    if not seed_models:
        return {
            "model_spec": None,
            "merged_layers": [],
            "distinct_directions": ["general"],
            "source_models": [],
            "tree_structure": {"root": "empty", "branches": []},
        }

    # [P494 三十七轮] 函数内局部导入（避免模块级循环导入：
    # pretrained_inject.py 末尾 re-export 本模块）
    from common.L2_0_tools.seeds.pretrained_inject import extract_model_spec
    from common.L2_0_tools.seeds.pretrained_inject import _infer_model_direction  # [P494] 新暴露：调用但未导入

    tree_branches = []
    all_specs = []
    all_directions = set()

    for sm in seed_models:
        try:
            spec = extract_model_spec(sm["path"], format_hint=sm.get("format", "auto"))
            directions = _infer_model_direction(sm.get("name", ""))
            all_directions.update(directions)

            branch = {
                "name": sm.get("name", "?"),
                "path": sm.get("path", ""),
                "format": sm.get("format", "?"),
                "directions": directions,
                "spec": spec,
                "size_mb": sm.get("size_mb", 0),
            }
            tree_branches.append(branch)
            all_specs.append(spec)
            _logger.info(
                "[语言模型树] 分支 %s: d_model=%d heads=%d layers=%d vocab=%d directions=%s",
                branch["name"], spec.get("d_model", 0), spec.get("n_heads", 0),
                spec.get("n_layers", 0), spec.get("vocab_size", 0), directions,
            )
        except Exception as e:
            _logger.warning("[语言模型树] 提取 %s spec 失败: %s", sm.get("name", "?"), e)

    if not all_specs:
        return {
            "model_spec": None,
            "merged_layers": [],
            "distinct_directions": list(all_directions) or ["general"],
            "source_models": tree_branches,
            "tree_structure": {"root": "failed", "branches": tree_branches},
        }

    # ── 1. 合并重复结构（取最大维度作为公共主干）──
    # 原则：所有模型共享 embedding/norm/attention/ffn 的最大维度
    # 这样可以让任意一个分支的权重都能投影到统一空间
    merged_d_model = max(s.get("d_model", 0) for s in all_specs)
    merged_n_heads = max(s.get("n_heads", 0) for s in all_specs)
    merged_n_layers = max(s.get("n_layers", 0) for s in all_specs)
    merged_vocab = max(s.get("vocab_size", 0) for s in all_specs)

    # 应用硬件上限保护
    merged_d_model = min(merged_d_model, hardware_max_d_model)
    merged_vocab = min(merged_vocab, hardware_max_vocab)
    merged_n_layers = min(merged_n_layers, hardware_max_layers)

    # 确保 n_heads 能整除 d_model
    if merged_d_model > 0 and merged_n_heads > 0:
        while merged_n_heads > 0 and merged_d_model % merged_n_heads != 0:
            merged_n_heads -= 1
        merged_n_heads = max(merged_n_heads, 1)

    # [Phase 6.5 P3 T3] 除零兜底：所有 specs 的 n_heads 均为 0 时保底为 1
    # 否则下方 merged_d_model // merged_n_heads 会 ZeroDivisionError
    merged_n_heads = max(merged_n_heads, 1)
    # d_model 也需保底，否则 0 // 1 = 0 导致 attention shape 退化
    merged_d_model = max(merged_d_model, 1)

    # ── 2. 列出不同方向（每个模型的方向标签）──
    # 区分共性方向和差异化方向
    direction_counts: Dict[str, int] = {}
    for branch in tree_branches:
        for d in branch["directions"]:
            direction_counts[d] = direction_counts.get(d, 0) + 1
    # 共性方向（多个模型都有） vs 差异化方向（仅一个模型有）
    common_directions = [d for d, c in direction_counts.items() if c > 1]
    distinct_directions = [d for d, c in direction_counts.items() if c == 1]

    # ── 2.5 [P294] 推断合并树的架构族并声明注意力类型 ──
    # 语言模型树由第三方预训练「标准 Transformer 解码器」(Qwen/Ministral/DeepSeek/
    # Gemma/...) 合并而成，其权重是按标准注意力(RMSNorm+SwiGLU+GQA)训练的。
    # 若不显式声明，SelfAssemblingModel 的 _use_standard_attention 会因
    # arch_family 缺失、source="language_model_tree" 不在 _standard_archs 中而判为
    # False，改用自定义认知四头层(FourHeadAttention + LayerNorm)承载标准权重，
    # 使注入的第三方权重被 intent/reflection/cognitive 计算干扰而失效(见 [P226])。
    _family_votes: Dict[str, int] = {}
    for _b in tree_branches:
        _fam = str((_b.get("spec") or {}).get("arch_family", "unknown")).lower()
        if _fam and _fam != "unknown":
            _family_votes[_fam] = _family_votes.get(_fam, 0) + 1
    _dominant_family = (
        max(_family_votes, key=_family_votes.get) if _family_votes else "unknown"
    )

    # ── 3. 形成统一 model_spec ──
    model_spec = {
        "d_model": merged_d_model,
        "n_heads": merged_n_heads,
        "n_layers": merged_n_layers,
        "vocab_size": merged_vocab,
        "format": "merged_tree",
        "source": "language_model_tree",
        "arch_family": _dominant_family,
        "attention_type": "standard",
        "tree_branches_count": len(tree_branches),
        "common_directions": common_directions,
        "distinct_directions": distinct_directions,
    }

    # ── 4. 描述合并的层结构 ──
    merged_layers = [
        {"name": "embedding", "shape": [merged_vocab, merged_d_model],
         "merge_strategy": "max_vocab_union",  # 词表取并集，未知用 <UNK>
         "sources": [b["name"] for b in tree_branches]},
        {"name": "core_encoder", "shape": [merged_n_layers, merged_d_model],
         "merge_strategy": "layer_stacking",  # 多模型层叠加（深度扩展）
         "sources": [b["name"] for b in tree_branches]},
        {"name": "attention", "shape": [merged_n_heads, merged_d_model // merged_n_heads],
         "merge_strategy": "head_concat",  # 多头合并（每个模型贡献部分头）
         "sources": [b["name"] for b in tree_branches]},
        {"name": "ffn", "shape": [merged_d_model, merged_d_model * 4],
         "merge_strategy": "svd_merge",  # SVD 降维合并
         "sources": [b["name"] for b in tree_branches]},
        {"name": "lm_head", "shape": [merged_d_model, merged_vocab],
         "merge_strategy": "max_vocab_union",
         "sources": [b["name"] for b in tree_branches]},
        {"name": "norm", "shape": [merged_d_model],
         "merge_strategy": "average",  # 多模型 norm 平均
         "sources": [b["name"] for b in tree_branches]},
    ]

    # ── 5. 树结构描述 ──
    tree_structure = {
        "root": "TiandaoSAM",  # 自组装语言中枢为根
        "merged_d_model": merged_d_model,
        "merged_vocab": merged_vocab,
        "merged_layers": merged_n_layers,
        "branches": [
            {
                "name": b["name"],
                "directions": b["directions"],
                "contributes": _describe_branch_contribution(b, merged_d_model, merged_vocab),
            }
            for b in tree_branches
        ],
        "common_directions": common_directions,
        "distinct_directions": distinct_directions,
        "merge_philosophy": "重复合并、差异并列、统一空间、统筹优化",
    }

    _logger.info(
        "[语言模型树] 构建: branches=%d merged_d=%d heads=%d layers=%d vocab=%d "
        "common=%s distinct=%s",
        len(tree_branches), merged_d_model, merged_n_heads, merged_n_layers, merged_vocab,
        common_directions, distinct_directions,
    )

    return {
        "model_spec": model_spec,
        "merged_layers": merged_layers,
        "distinct_directions": distinct_directions,
        "common_directions": common_directions,
        "source_models": tree_branches,
        "tree_structure": tree_structure,
    }


def _describe_branch_contribution(branch: Dict[str, Any],
                                    merged_d_model: int,
                                    merged_vocab: int) -> Dict[str, Any]:
    """描述一个分支对语言模型树的贡献"""
    spec = branch.get("spec", {})
    return {
        "direction": branch.get("directions", ["general"]),
        "original_d_model": spec.get("d_model", 0),
        "original_layers": spec.get("n_layers", 0),
        "original_vocab": spec.get("vocab_size", 0),
        "contribution_ratio": min(1.0, spec.get("d_model", 0) / max(merged_d_model, 1)),
        "vocab_coverage": min(1.0, spec.get("vocab_size", 0) / max(merged_vocab, 1)),
        "role": "main_trunk" if spec.get("d_model", 0) >= merged_d_model else "branch_enrichment",
    }


def inject_language_model_tree_weights(model: Any,
                                        tree_result: Dict[str, Any],
                                        max_tensors: int = 0) -> Dict[str, Any]:
    """将语言模型树中所有分支的权重视觉合并注入到 SelfAssemblingModel

    [P1-fix 2026-07-29] 修复断点问题:
    - 原实现: 多分支顺序覆盖注入(后覆盖前),浅层模型在深层位置形成断点
    - 新策略: 层映射 + 加权融合 + 断点填充

    策略：
    1. 主干分支（d_model 与合并后一致）直接注入
    2. 增强分支（d_model 较小）通过 SVD 降维补充注入
    3. 不同方向的权重通过加权平均融合（而非顺序覆盖）
    4. 断点填充: 浅层模型的深层位置用最后一层复制填充
    Args:
        model: SelfAssemblingModel 实例
        tree_result: build_language_model_tree 的返回值
        max_tensors: 每个分支最大张量数

    Returns:
        注入统计报告
    """
    # [P494 四十轮] 函数内局部导入（一次清完本模块未导入调用，避免反复 NameError）：
    from common.L2_0_tools.seeds.pretrained_inject_adapt import adapt_state_dict_to_model
    from common.L2_0_tools.seeds.pretrained_inject_gguf import gguf_to_state_dict
    from common.L2_0_tools.seeds.pretrained_inject import hf_to_state_dict
    from common.L2_0_tools.modeling.weights.cognitive_stack import classify_direction_cosine
    import torch
    import numpy as _np

    report = {
        "success": False,
        "branches_injected": 0,
        "total_tensors_loaded": 0,
        "branch_reports": [],
        "merge_strategy": "weighted_fusion_with_breakpoint_fill",
        "cognitive_gradient": None,   # [P1-fix 2026-07-30] 认知梯度信息
        "error": None,
    }

    # [P1-fix 2026-07-30] 世代化记录: 每个分支注入后的模型快照作为一代权重
    # 不是加权平均抹平差异, 而是保留各代权重 → 计算代际认知梯度
    _generation_snapshots: List[Dict[str, Any]] = []  # 每代: {name, sd, phase, loss_est}

    try:
        branches = tree_result.get("source_models", [])
        if not branches:
            report["error"] = "无分支可注入"
            return report

        # 获取目标模型的层数信息
        _target_n_layers = 1
        if hasattr(model, 'layers') and "core_encoder" in model.layers:
            _ce = model.layers["core_encoder"]
            if hasattr(_ce, '__len__'):
                _target_n_layers = len(_ce)
        _target_d_model = getattr(model, 'd_model', 1024)

        # [P1-fix 2026-07-30] 综合贡献度排序:
        # 原排序仅按 d_model, 同维度时顺序不稳定, 导致大模型(如Qwen3.5-0.8B文件更大)排后
        # 新指标 = d_model * n_layers * log(size_mb+1) (深度×宽度×文件规模, 近似知识量)
        def _branch_score(b: dict) -> float:
            sp = b.get("spec", {}) or {}
            dm = sp.get("d_model", 0) or 0
            nl = sp.get("n_layers", 0) or 0
            sz = b.get("size_mb", 0) or 0
            import math as _m
            # 粗略知识量: 宽度×深度×log(文件大小+1); 加0.1避免0
            return dm * max(nl, 1) * _m.log(sz + 1.0) + 0.1

        sorted_branches = sorted(branches, key=lambda b: -_branch_score(b))

        # 累积权重融合: 记录每个参数的累加值和权重
        _param_accumulator: Dict[str, tuple] = {}  # key -> (weighted_sum, total_weight)

        for branch in sorted_branches:
            try:
                _branch_spec = branch.get("spec", {})
                _branch_d_model = _branch_spec.get("d_model", 0)
                _branch_n_layers = _branch_spec.get("n_layers", 0)
                _branch_name = branch.get("name", "?")

                # [P1-fix 2026-07-30] 融合权重改用综合贡献度(不再仅按 d_model):
                # - 参数量大/层数多/文件大的模型权重大
                # - 最大分数作为基准做归一化, 避免同d_model不同分差被抹平
                _max_score = max((_branch_score(b) for b in sorted_branches), default=1.0)
                _fusion_weight = max(0.05, min(1.0, _branch_score(branch) / max(_max_score, 1e-9)))
                # 方向加权: 多方向模型权重略高(如chat+general = 2方向→+10%)
                _directions = branch.get("directions", ["general"])
                _fusion_weight *= (1.0 + 0.1 * (len(_directions) - 1))
                # chat方向专用加权(对话增强,实际业务高价值场景)
                if "chat" in _directions:
                    _fusion_weight = min(1.0, _fusion_weight * 1.08)

                _logger.info(
                    "[语言模型树] 注入分支 %s: d_model=%d layers=%d fusion_weight=%.3f",
                    _branch_name, _branch_d_model, _branch_n_layers, _fusion_weight,
                )

                # 提取该分支的 state_dict（不直接注入到 model，而是累积）
                _format = branch.get("format", "auto")
                _path = branch["path"]

                # 提取 state_dict
                if _format == "gguf":
                    # [2026-08-01] gguf_to_state_dict 返回 5 项，丢弃 fingerprint
                    _res = gguf_to_state_dict(_path, max_tensors=max_tensors)
                    _sd, _, _, _, *_ = _res
                elif _format in ("safetensors", "hf", "huggingface"):
                    _sd, _, _ = hf_to_state_dict(_path)
                else:
                    _ckpt = torch.load(_path, map_location="cpu")
                    _sd = _ckpt.get("model_state_dict", _ckpt)

                # [P1-fix] 不手动调用 _preprocess_external_state_dict,
                # adapt_state_dict_to_model 内部会调用,避免双调用导致 key 丢失
                _adapted = adapt_state_dict_to_model(_sd, model)
                _adapted.pop("_adapt_stats", None)
                _clean_sd = {k: v for k, v in _adapted.items() if not k.startswith("_")}

                # 加权融合到累加器（而非直接 load_state_dict 覆盖）
                _loaded = 0
                for _k, _v in _clean_sd.items():
                    try:
                        if hasattr(_v, 'numpy'):
                            _v_np = _v.numpy()
                        else:
                            _v_np = _np.asarray(_v)
                        _v_t = torch.from_numpy(_v_np.copy()).float()

                        if _k in _param_accumulator:
                            _old_sum, _old_w = _param_accumulator[_k]
                            # 加权平均: (old_sum + new * w) / (old_w + w)
                            _param_accumulator[_k] = (
                                _old_sum + _v_t * _fusion_weight,
                                _old_w + _fusion_weight,
                            )
                        else:
                            _param_accumulator[_k] = (_v_t * _fusion_weight, _fusion_weight)
                        _loaded += 1
                    except Exception as e:
                        logger.debug("inject_language_model_tree_weights 操作失败: %s", e)

                # 断点填充: 检查 core_encoder 层是否完整
                _filled = _fill_breakpoints(model, _param_accumulator, _branch_n_layers, _target_n_layers)

                # [P1-fix 2026-07-30] 世代化快照: 记录该分支单独注入后的模型权重
                # 用于后续计算代际认知梯度 (gen N → gen N+1 的权重差)
                if _loaded > 0:
                    _gen_sd = {k: v.detach().clone() if hasattr(v, 'detach') else v
                               for k, v in _clean_sd.items()}
                    _generation_snapshots.append({
                        "name": _branch_name,
                        "sd": _gen_sd,
                        "phase": f"pretrained_inject_{_branch_name}",
                        "directions": _directions,
                        "d_model": _branch_d_model,
                        "n_layers": _branch_n_layers,
                    })

                report["branch_reports"].append({
                    "name": _branch_name,
                    "directions": _directions,
                    "loaded": _loaded,
                    "adapted": len(_clean_sd) - _loaded,
                    "fusion_weight": _fusion_weight,
                    "breakpoints_filled": _filled,
                })
                if _loaded > 0:
                    report["branches_injected"] += 1
                    report["total_tensors_loaded"] += _loaded

            except Exception as e:
                _logger.warning("[语言模型树] 分支 %s 注入失败: %s", branch.get("name"), e)
                report["branch_reports"].append({
                    "name": branch.get("name"),
                    "error": str(e),
                })

        # 将融合后的权重一次性注入模型
        _fused_sd = {}
        for _k, (_sum, _w) in _param_accumulator.items():
            if _w > 0:
                _fused_sd[_k] = _sum / _w
            else:
                _fused_sd[_k] = _sum

        if _fused_sd:
            _missing, _unexpected = model.load_state_dict(_fused_sd, strict=False)
            _logger.info(
                "[语言模型树] 融合注入完成: fused=%d missing=%d unexpected=%d",
                len(_fused_sd), len(_missing), len(_unexpected),
            )

        report["success"] = report["branches_injected"] > 0

        # ═══════════════════════════════════════════════════════════════════
        # [P1-fix 2026-07-30] 认知梯度计算
        # 核心: 3个模型版本不是加权平均抹平, 而是作为3个世代保留各自权重
        #       认知梯度 = gen[N+1].weights - gen[N].weights
        #       证明语言中枢对不同代际预训练模型有认知演化轨迹
        # ═══════════════════════════════════════════════════════════════════
        if len(_generation_snapshots) >= 2:
            try:
                from common.L2_0_tools.modeling.weights.cognitive_stack import (
                    CognitiveWeightStack,
                )
                _cog_stack = CognitiveWeightStack(
                    max_generations=len(_generation_snapshots) + 2,
                    blend_method="weighted_sum",
                    alpha_decay=0.8,
                )
                # [P1-fix 2026-07-30] 按真实代际时间顺序push (不是贡献度排序)
                # Qwen2.5(2024) → Qwen3(2025) → Qwen3.5(2025末), 保证认知梯度方向有意义
                _GEN_ORDER = {
                    "qwen2": 1, "qwen2.5": 1,
                    "qwen3": 2,
                    "qwen3.5": 3, "qwen35": 3,
                }
                def _gen_sort_key(snap):
                    _ln = snap["name"].lower()
                    for _pat, _ord in _GEN_ORDER.items():
                        if _pat in _ln:
                            return _ord
                    return 99  # 未知版本排最后
                _ordered_snaps = sorted(_generation_snapshots, key=_gen_sort_key)

                for _gi, _snap in enumerate(_ordered_snaps):
                    _cog_stack.push(
                        weights=_snap["sd"],
                        phase=_snap["phase"],
                        loss=0.0,  # 预训练模型无训练loss, 用0占位
                        metadata={
                            "model_name": _snap["name"],
                            "d_model": _snap["d_model"],
                            "n_layers": _snap["n_layers"],
                            "directions": _snap["directions"],
                        },
                    )

                _grad_info = {
                    "generations": len(_ordered_snaps),
                    "generation_names": [s["name"] for s in _ordered_snaps],
                    "gradients": [],  # 每对相邻世代的梯度信息
                }

                # 计算每对相邻世代的认知梯度
                for _gi in range(len(_ordered_snaps) - 1):
                    _gen_from_idx = _gi      # 0-based
                    _gen_to_idx = _gi + 1
                    _grad_norm = _cog_stack.gradient_norm(
                        gen_from=_gen_from_idx, gen_to=_gen_to_idx,
                    )
                    _grad = _cog_stack.cognitive_gradient(
                        gen_from=_gen_from_idx, gen_to=_gen_to_idx,
                    )
                    _n_changed = len(_grad) if _grad else 0
                    _grad_info["gradients"].append({
                        "from": _ordered_snaps[_gi]["name"],
                        "to": _ordered_snaps[_gi + 1]["name"],
                        "gradient_norm": round(_grad_norm, 6),
                        "params_changed": _n_changed,
                    })

                # 方向余弦: 需要至少3代才能计算
                if len(_ordered_snaps) >= 3:
                    _cosine = _cog_stack.gradient_direction_cosine(
                        gen1_from=0, gen1_to=1,  # gen1→gen2 的梯度方向
                        gen2_from=1, gen2_to=2,  # gen2→gen3 的梯度方向
                    )
                    _grad_info["direction_cosine"] = round(_cosine, 6)
                    _grad_info["direction_interpretation"] = classify_direction_cosine(_cosine)

                report["cognitive_gradient"] = _grad_info
                _logger.info(
                    "[认知梯度] 世代数=%d 梯度范数=%s 方向余弦=%s",
                    _grad_info["generations"],
                    [g["gradient_norm"] for g in _grad_info["gradients"]],
                    _grad_info.get("direction_cosine", "N/A"),
                )
            except ImportError:
                _logger.warning("[认知梯度] CognitiveWeightStack 不可用, 跳过梯度计算")
            except Exception as _e:
                _logger.warning("[认知梯度] 计算失败: %s", _e)

        _logger.info(
            "[语言模型树] 注入完成: branches=%d tensors=%d 策略=%s",
            report["branches_injected"], report["total_tensors_loaded"],
            report["merge_strategy"],
        )
    except Exception as e:
        report["error"] = str(e)
        _logger.error("[语言模型树] 注入失败: %s", e)

    return report


def _fill_breakpoints(model: Any,
                       param_accumulator: Dict[str, tuple],
                       branch_n_layers: int,
                       target_n_layers: int) -> int:
    """断点填充: 用最近邻已存在层填补 accumulator 中缺失的目标层

    [P1-fix 2026-7-30] 适配多层比例映射后的新结构:
    - 比例映射后, accumulator 中的层号是目标模型层号(0~target-1), 不再是源模型层号
    - 原逻辑用 branch_n_layers-1 作源层索引, 在比例映射后查找不到, 填充失效
    - 新策略: 扫描 accumulator 中实际存在的目标层号, 用最近邻填充缺失层

    当源模型层数 < 目标模型层数且比例映射未完全覆盖所有目标层时
    (如2层→6层, 源层0→目标0, 源层1→目标5, 目标1~4缺失),
    用最近的存在层复制填充, 避免随机初始化导致的梯度噪声。

    Args:
        model: 目标模型
        param_accumulator: 参数累加器 (key -> (weighted_sum, total_weight))
        branch_n_layers: 源模型层数 (仅用于判断是否需要填充)
        target_n_layers: 目标模型层数
    Returns:
        填充的断点参数数量
    """
    import torch
    import re as _re

    if target_n_layers <= 0:
        return 0
    if not hasattr(model, 'layers') or "core_encoder" not in model.layers:
        return 0

    _ce = model.layers["core_encoder"]
    if not hasattr(_ce, '__len__') or not isinstance(_ce, torch.nn.ModuleList):
        return 0

    # ── 扫描 accumulator 中实际存在的目标层号 ──
    _layer_pat = _re.compile(r'^layers\.core_encoder\.(\d+)\.')
    _existing_layers: set = set()
    for _k in param_accumulator:
        _m = _layer_pat.match(_k)
        if _m:
            _existing_layers.add(int(_m.group(1)))

    if not _existing_layers:
        return 0  # 没有任何层参数, 无法填充

    # ── 找出缺失的目标层 ──
    _missing_layers = [i for i in range(target_n_layers) if i not in _existing_layers]
    if not _missing_layers:
        return 0  # 比例映射已完全覆盖, 无需填充

    # ── 对每个缺失层, 找最近邻存在层并复制 ──
    _sorted_existing = sorted(_existing_layers)
    _filled = 0
    for _dst_idx in _missing_layers:
        # 找最近邻: 距离最小的已存在层
        _src_idx = min(_sorted_existing, key=lambda x: abs(x - _dst_idx))
        _src_prefix = f"layers.core_encoder.{_src_idx}."
        _dst_prefix = f"layers.core_encoder.{_dst_idx}."

        for _k in list(param_accumulator.keys()):
            if _k.startswith(_src_prefix):
                _dst_k = _dst_prefix + _k[len(_src_prefix):]
                if _dst_k not in param_accumulator:
                    _sum, _w = param_accumulator[_k]
                    param_accumulator[_dst_k] = (_sum.clone(), _w)
                    _filled += 1

    if _filled > 0:
        _logger.info(
            "[语言模型树] 断点填充(最近邻): 缺失层=%s 目标层数=%d 填充=%d 个参数 (从最近存在层复制)",
            _missing_layers, target_n_layers, _filled,
        )
    return _filled


__all__ = [
    "scan_pretrained_models",
    "register_seed_in_registry",
    "build_language_model_tree",
    "inject_language_model_tree_weights",
]

# P37: 扫描函数已下沉到 pretrained_scan.py（向后兼容）
# P1-2 fix: 懒加载打破 L2 同层循环
def scan_pretrained_models(*args, **kwargs):
    from common.L2_0_tools.seeds.pretrained_scan import scan_pretrained_models as _impl
    return _impl(*args, **kwargs)

def register_seed_in_registry(*args, **kwargs):
    from common.L2_0_tools.seeds.pretrained_scan import register_seed_in_registry as _impl
    return _impl(*args, **kwargs)

# [P348-P0C] 移除错位别名：build_qwen_to_*_mapping 的归属模块是 pretrained_inject
# （见 seeds/__init__.py 懒加载表），此处引用未导入名会导致模块级 NameError。
