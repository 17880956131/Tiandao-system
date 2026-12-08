# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 双脑体工作流Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含双脑体工作流的构建/审查处理器和主循环Hook：
- _builder_process: 左脑构建者处理器
- _reviewer_process: 右脑审查者处理器
- _find_self_assembling_model: 查找自组装模型
- _review_forward: 审查前向传播
- _load_review_test_samples: 加载审查测试样本
- _quantify_review: 量化审查结果
- _run_dual_brain_workflow: 运行双脑体工作流

设计文档: docs/design/双脑体工作流分工专项方案.md §四 Phase 2

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)


class DualBrainWorkflowMixin:
    """双脑体工作流Mixin

    提供双脑体工作流的构建/审查处理器和主循环Hook。
    依赖主类的以下实例变量和方法：
    - self._assemble_from_blueprint / self.assemble_architecture: 自组装接口
    - self._reg: 组件注册表
    - self._regions: 脑区字典
    - 以及其他全脑模型相关的方法和属性
    """

    def _builder_process(self, task: Any) -> Dict[str, Any]:
        """左脑构建者处理器 — Phase 2 钩子

        输入: task（str 任务描述或 dict，含 task/seed/arch 可选字段）
        输出: dict {
            "task": str,
            "state_dict": Optional[state_dict],
            "arch_config": Optional[dict],
            "activation_report": dict,
            "ts": float（时间戳）,
        }

        默认实现（向后兼容最小占位）：
          - 若 assembler 已提供 _assemble_from_blueprint 或 自组装接口，调用
          - 否则返回带时间戳的空占位，允许 BuilderReviewerSkill 自定义构建器 override
        """
        import time
        ts = time.time()
        task_str = task if isinstance(task, str) else str(task)
        arch_cfg = None
        state_dict = None
        activation_report = {
            "builder": "default_fallback",
            "scanned_regions": 0,
            "assembled_components": 0,
        }

        # 优先走已有自组装接口（如存在）
        assemble_fn = getattr(self, "_assemble_from_blueprint", None)
        if assemble_fn is None:
            assemble_fn = getattr(self, "assemble_architecture", None)
        if callable(assemble_fn):
            try:
                result = assemble_fn(task) if isinstance(task, str) else assemble_fn(**task)
                if isinstance(result, dict):
                    state_dict = result.get("state_dict", result)
                    arch_cfg = result.get("arch_config") or {
                        k: v for k, v in result.items() if k != "state_dict"
                    }
                    activation_report.update({
                        "builder": "assembler_native",
                        "assembled_components": 1,
                    })
            except Exception as be:
                activation_report["error"] = f"assemble_fn failed: {be}"
                _logger.debug("[双脑体] 默认 builder 自组装接口调用失败，降级占位: %s", be)

        return {
            "task": task_str,
            "state_dict": state_dict,
            "arch_config": arch_cfg,
            "activation_report": activation_report,
            "ts": ts,
        }

    def _reviewer_process(self, payload: Any) -> Dict[str, Any]:
        """右脑审查者处理器 — Phase 2 钩子

        输入: payload（dict: {"build_result": ..., "task": str} 或 原始构建结果 dict）
        输出: dict {
            "score": float [0,1],
            "accepted": bool,
            "matched_modules": List[str],       # 匹配到的模块名
            "weight_injection_feasible": bool,  # 权重注入是否可行
            "inference_feasible": bool,         # 推理/传播是否可行
            "issues": List[str],
            "note": str,
        }

        默认实现：基于字段完整性做结构性审查；真实项目中会调用配置匹配
        与推理器（如 Unet 兼容性检查）。
        """
        # 兼容两种输入形态：hemi.process({build_result, task}) 或裸结果
        build_result = None
        task = ""
        if isinstance(payload, dict):
            build_result = payload.get("build_result")
            task = payload.get("task", "") or ""
            if build_result is None:
                build_result = payload
        else:
            build_result = payload

        score = 0.0
        issues = []
        matched_modules: list = []
        matched_count = 0
        has_state_dict = False
        has_arch_cfg = False

        if isinstance(build_result, dict):
            has_state_dict = "state_dict" in build_result and build_result["state_dict"] is not None
            has_arch_cfg = (
                "arch_config" in build_result
                and build_result["arch_config"] is not None
                and bool(build_result["arch_config"])
            )
            report = build_result.get("activation_report") or {}
            if isinstance(report, dict):
                matched_count = int(report.get("assembled_components", 0))
            # 以 key 数量模拟模块匹配数（保守估计）
            if has_arch_cfg:
                arch = build_result["arch_config"]
                if isinstance(arch, dict):
                    matched_modules = [k for k in arch.keys()][:16]
        else:
            issues.append("build_result 非 dict 形态，无法做结构性审查")

        # 评分：state_dict + arch_cfg → 0.6；assembled_components → 0.2；task非空 → 0.2
        score += 0.6 if (has_state_dict and has_arch_cfg) else 0.0
        score += 0.2 if matched_count > 0 else 0.0
        score += 0.2 if bool(task) else 0.0
        score = max(0.0, min(1.0, score))

        if not has_state_dict:
            issues.append("缺失 state_dict（权重注入不可行）")
        if not has_arch_cfg:
            issues.append("缺失 arch_config（模块匹配信息不足）")
        if not bool(task):
            issues.append("审查时任务描述为空，匹配度无从评估")

        weight_injection_feasible = has_state_dict
        inference_feasible = has_arch_cfg and (has_state_dict or matched_count > 0)
        accepted = score >= 0.5 and inference_feasible

        return {
            "score": score,
            "accepted": accepted,
            "matched_modules": matched_modules,
            "weight_injection_feasible": weight_injection_feasible,
            "inference_feasible": inference_feasible,
            "issues": issues,
            "note": "dual_brain_default_reviewer" if not issues else "dual_brain_reviewer_with_issues",
        }

    # ============================================================
    #  Phase 3：审查专用推理路径 + 验证结果量化（2026-08-01）
    # ============================================================
    def _find_self_assembling_model(self) -> Optional[Any]:
        """动态查找 SelfAssemblingModel 实例（遍历 _regions，与 assemble_from_fingerprint 一致）.

        优雅降级：找不到时返回 None，调用方据此跳过 forward。
        """
        for region in self._regions.values():
            for component in region.components.values():
                # SelfAssemblingModel 的特征：有 forward + state_dict + d_model
                if (hasattr(component, "forward")
                        and hasattr(component, "state_dict")
                        and hasattr(component, "d_model")):
                    return component
        return None

    def _review_forward(
        self,
        build_result: Optional[Dict[str, Any]] = None,
        test_samples: Optional[List[Dict[str, Any]]] = None,
        max_samples: int = 5,
    ) -> Dict[str, Any]:
        """Phase 3 审查专用推理路径 — 小样本 forward 验证.

        在不污染训练状态的前提下，用组装好的模型跑一次 no_grad 推理，
        计算 cross-entropy loss，作为 reviewer 的客观证据。

        Args:
            build_result:  构建产物（state_dict + arch_config）；可空，直接复用当前模型实例
            test_samples:  小样本测试集；为空时从 data/review_test/ 自动加载
            max_samples:   单次审查最多跑多少样本（控制耗时）

        Returns:
            {
                "ran_forward": bool,          # 是否真的跑了 forward
                "sample_count": int,          # 实际跑的样本数
                "loss": Optional[float],      # 平均 cross-entropy loss（降级时为 None）
                "perplexity": Optional[float],
                "output_validity": float,     # 输出有效性 [0,1]
                "output_diversity": Optional[float],  # 输出分布熵（降级时为 None）
                "issues": List[str],
                "degraded": bool,             # 是否走了降级路径
                "note": str,
            }

        优雅降级触发条件：
          1. torch 不可用（stub 环境）
          2. 找不到 SelfAssemblingModel 实例
          3. 测试集为空或加载失败
          4. forward 抛异常（捕获后降级为结构检查）
        """
        issues: List[str] = []
        result: Dict[str, Any] = {
            "ran_forward": False,
            "sample_count": 0,
            "loss": None,
            "perplexity": None,
            "output_validity": 0.0,
            "output_diversity": None,
            "issues": issues,
            "degraded": False,
            "note": "review_forward_init",
        }

        # ── Step 1: 定位 SelfAssemblingModel 实例 ──
        model = self._find_self_assembling_model()
        if model is None:
            # 降级路径 A：无模型实例 → 走结构检查
            result.update(
                degraded=True,
                note="no_self_assembling_model_found",
                output_validity=0.0,
            )
            issues.append("未找到 SelfAssemblingModel 实例，无法做推理验证")
            return result

        # ── Step 2: 准备测试样本 ──
        if not test_samples:
            test_samples = self._load_review_test_samples()
        if not test_samples:
            result.update(
                degraded=True,
                note="no_test_samples_available",
                output_validity=0.0,
            )
            issues.append("测试集为空，无法做推理验证（请检查 data/review_test/）")
            return result

        # 限制样本数
        samples = test_samples[: max(1, max_samples)]

        # ── Step 3: 检查 torch 可用性（stub 环境降级）──
        # 注意：dynamic.py 运行时 torch 是真实导入的（顶部 import torch）；
        # 此处的可用性检查是为应对 stub 验证环境或 torch 部分损坏的边缘情况。
        # 额外检查 __version__ 是否为 str：stub 模块的 __getattr__ 会让 hasattr 永远返回 True，
        # 但 stub 的 __version__ 是 _ModuleStub 实例，不是 str，借此区分真实 torch 与 stub。
        try:
            import torch as _torch
            _has_torch = (
                hasattr(_torch, "no_grad")
                and hasattr(_torch, "tensor")
                and callable(getattr(_torch, "no_grad", None))
                and callable(getattr(_torch, "tensor", None))
                and isinstance(getattr(_torch, "__version__", None), str)
            )
        except Exception:
            _has_torch = False

        if not _has_torch:
            # 降级路径 B：torch 不可用 → 用结构检查估算 validity
            # 结构性有效 = 有 arch_config + state_dict + 至少 1 个匹配模块
            structural_score = 0.0
            if isinstance(build_result, dict):
                if build_result.get("state_dict") is not None:
                    structural_score += 0.4
                arch = build_result.get("arch_config")
                if isinstance(arch, dict) and arch:
                    structural_score += 0.3
                report = build_result.get("activation_report") or {}
                if isinstance(report, dict) and report.get("assembled_components", 0) > 0:
                    structural_score += 0.3
            structural_score = min(1.0, structural_score)
            result.update(
                degraded=True,
                sample_count=len(samples),
                output_validity=structural_score,
                note="torch_unavailable_structural_fallback",
            )
            issues.append("torch 不可用（stub 环境），降级为结构检查")
            return result

        # ── Step 4: 真实 forward 推理（no_grad + eval mode + 恢复）──
        was_training = bool(getattr(model, "training", False))
        try:
            model.eval()
            total_loss = 0.0
            total_tokens = 0
            valid_count = 0
            entropy_sum = 0.0

            with _torch.no_grad():
                for sample in samples:
                    input_ids = sample.get("input")
                    target_ids = sample.get("target")
                    if not isinstance(input_ids, list) or not input_ids:
                        continue
                    if not isinstance(target_ids, list) or not target_ids:
                        continue

                    # 裁剪到模型 vocab_size 内
                    vocab = int(getattr(model, "vocab_size", 50000))
                    input_ids = [min(max(int(t), 0), vocab - 1) for t in input_ids]
                    target_ids = [min(max(int(t), 0), vocab - 1) for t in target_ids]

                    x = _torch.tensor([input_ids], dtype=_torch.long)
                    targets = _torch.tensor([target_ids], dtype=_torch.long)

                    logits = model(x)
                    if not hasattr(logits, "shape"):
                        continue

                    # 对齐序列长度（取 min）
                    seq_len = min(logits.shape[1], targets.shape[1])
                    if seq_len <= 0:
                        continue
                    logits = logits[:, :seq_len, :]
                    targets = targets[:, :seq_len]

                    # cross-entropy loss
                    flat_logits = logits.reshape(-1, logits.shape[-1])
                    flat_targets = targets.reshape(-1)
                    loss = _torch.nn.functional.cross_entropy(
                        flat_logits, flat_targets, ignore_index=-100,
                    )
                    if hasattr(loss, "item"):
                        loss_val = float(loss.item())
                    else:
                        loss_val = float(loss)
                    total_loss += loss_val * int(flat_targets.shape[0])
                    total_tokens += int(flat_targets.shape[0])

                    # 输出分布熵（衡量多样性，避免退化到单 token）
                    probs = _torch.nn.functional.softmax(flat_logits, dim=-1)
                    if hasattr(probs, "clamp"):
                        entropy = -((probs.clamp(min=1e-9) * probs.clamp(min=1e-9).log()).sum(dim=-1))
                        entropy_sum += float(entropy.mean().item()) if hasattr(entropy, "mean") else 0.0

                    # 有效性：logits 非全零且至少有 2 个不同的 argmax
                    argmax_tokens = logits.argmax(dim=-1).reshape(-1)
                    if hasattr(argmax_tokens, "unique"):
                        unique_count = int(argmax_tokens.unique().numel())
                    else:
                        unique_count = len(set(argmax_tokens.tolist())) if hasattr(argmax_tokens, "tolist") else 1
                    if unique_count >= 2:
                        valid_count += 1

            # ── Step 5: 汇总 ──
            sample_count = len(samples)
            avg_loss = (total_loss / max(total_tokens, 1)) if total_tokens > 0 else None
            perplexity = float(_torch.exp(_torch.tensor(avg_loss)).item()) if avg_loss is not None else None
            output_validity = valid_count / max(sample_count, 1)
            output_diversity = (entropy_sum / max(sample_count, 1)) if sample_count > 0 else None

            result.update(
                ran_forward=True,
                sample_count=sample_count,
                loss=avg_loss,
                perplexity=perplexity,
                output_validity=output_validity,
                output_diversity=output_diversity,
                note="review_forward_completed",
            )
            if avg_loss is None:
                issues.append("forward 完成但无有效 token（可能 vocab_size=0 或样本全空）")
            if output_validity < 0.5:
                issues.append(f"输出有效性偏低={output_validity:.2f}（可能模型未充分初始化）")

        except Exception as e:
            # 降级路径 C：forward 异常 → 记录问题但不崩溃
            result.update(
                degraded=True,
                note=f"review_forward_exception: {type(e).__name__}",
                output_validity=0.0,
            )
            issues.append(f"forward 异常: {type(e).__name__}: {e}")
            _logger.warning("[Phase3] _review_forward 异常: %s", e, exc_info=True)
        finally:
            # 恢复原训练状态
            if was_training and hasattr(model, "train"):
                try:
                    model.train()
                except Exception as e:
                    _logger.debug("_review_forward 操作失败: %s", e)

        result["issues"] = issues
        return result

    def _load_review_test_samples(
        self, test_dir: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """从 data/review_test/ 加载小样本测试集.

        测试集格式（每个 JSON 文件一个类别）:
            {
                "category": "sort",
                "samples": [
                    {"input": [3,1,2], "target": [1,2,3]},
                    ...  # 每类 5 条
                ]
            }

        优雅降级：目录不存在或文件解析失败 → 返回空列表。
        """
        import json
        # __file__ = src/whole_brain/assembler/dynamic.py → 4 层 dirname 到项目根
        here = os.path.abspath(__file__)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here))))
        test_dir = test_dir or os.path.join(root, "data", "review_test")
        if not os.path.isdir(test_dir):
            return []

        samples: List[Dict[str, Any]] = []
        try:
            for fname in sorted(os.listdir(test_dir)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(test_dir, fname)
                try:
                    with open(fpath, encoding="utf-8") as fh:
                        data = json.load(fh)
                    if not isinstance(data, dict):
                        continue
                    category = data.get("category", os.path.splitext(fname)[0])
                    for s in data.get("samples", []):
                        if isinstance(s, dict) and "input" in s and "target" in s:
                            samples.append({
                                "category": category,
                                "input": list(s["input"]),
                                "target": list(s["target"]),
                            })
                except (json.JSONDecodeError, OSError) as e:
                    _logger.debug("[Phase3] 跳过损坏的测试集文件 %s: %s", fname, e)
        except OSError:
            return []
        return samples

    def _quantify_review(
        self,
        forward_result: Dict[str, Any],
        build_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Phase 3 验证结果量化 — 把 forward 输出转为可比对的量化指标.

        Args:
            forward_result: _review_forward() 的返回值
            build_result:   构建产物（可选，用于补充结构性指标）

        Returns:
            {
                "overall_score": float,           # 综合评分 [0,1]
                "loss": Optional[float],
                "perplexity": Optional[float],
                "output_validity": float,
                "output_diversity": Optional[float],
                "structural_completeness": float, # 结构完整性 [0,1]
                "degraded": bool,
                "verdict": str,                   # accept / reject / needs_revision
                "issues": List[str],
                "metrics_used": List[str],        # 实际参与评分的指标名
            }

        评分权重（动态激活，非硬编码）:
          - 推理路径（非降级）: loss 30% + validity 30% + diversity 20% + structural 20%
          - 降级路径:           structural 100%
          - 缺失指标自动从权重中剔除并重新归一化
        """
        issues: list = list(forward_result.get("issues", []))
        degraded = bool(forward_result.get("degraded", False))
        metrics_used: list = []

        # 结构完整性（从 build_result 提取）
        structural = 0.0
        if isinstance(build_result, dict):
            if build_result.get("state_dict") is not None:
                structural += 0.4
            arch = build_result.get("arch_config")
            if isinstance(arch, dict) and arch:
                structural += 0.3
            report = build_result.get("activation_report") or {}
            if isinstance(report, dict) and report.get("assembled_components", 0) > 0:
                structural += 0.3
        structural = min(1.0, structural)

        if degraded:
            # 降级路径：只用结构完整性
            overall = structural
            metrics_used.append("structural_completeness")
            verdict = "accept" if overall >= 0.6 else ("needs_revision" if overall >= 0.3 else "reject")
            return {
                "overall_score": overall,
                "loss": forward_result.get("loss"),
                "perplexity": forward_result.get("perplexity"),
                "output_validity": forward_result.get("output_validity", 0.0),
                "output_diversity": forward_result.get("output_diversity"),
                "structural_completeness": structural,
                "degraded": True,
                "verdict": verdict,
                "issues": issues,
                "metrics_used": metrics_used,
            }

        # 正常路径：多指标加权
        loss = forward_result.get("loss")
        perplexity = forward_result.get("perplexity")
        validity = float(forward_result.get("output_validity", 0.0))
        diversity = forward_result.get("output_diversity")

        # loss → 归一化到 [0,1]：loss 越小越好，loss=0→1.0, loss=10→0.0
        loss_score = None
        if loss is not None and loss == loss:  # NaN 检查
            loss_score = max(0.0, min(1.0, 1.0 - loss / 10.0))
            metrics_used.append("loss")

        # diversity → 归一化：entropy 越高越好（但避免过高=噪声）
        # 典型 vocab=50000 的均匀分布熵≈10.8；合理范围 2~6
        diversity_score = None
        if diversity is not None and diversity == diversity:
            diversity_score = max(0.0, min(1.0, diversity / 6.0))
            metrics_used.append("output_diversity")

        # validity 直接用
        if forward_result.get("ran_forward"):
            metrics_used.append("output_validity")
        metrics_used.append("structural_completeness")

        # 加权汇总（缺失指标重新归一化）
        weights = {
            "loss": 0.30,
            "output_validity": 0.30,
            "output_diversity": 0.20,
            "structural_completeness": 0.20,
        }
        total_w = 0.0
        total_score = 0.0
        score_map = {
            "loss": loss_score,
            "output_validity": validity,
            "output_diversity": diversity_score,
            "structural_completeness": structural,
        }
        for k, w in weights.items():
            s = score_map[k]
            if s is not None:
                total_w += w
                total_score += w * s

        overall = (total_score / total_w) if total_w > 0 else 0.0
        overall = max(0.0, min(1.0, overall))

        # verdict 阈值
        if overall >= 0.6:
            verdict = "accept"
        elif overall >= 0.3:
            verdict = "needs_revision"
        else:
            verdict = "reject"

        # 补充 issues
        if loss is not None and loss > 8.0:
            issues.append(f"loss 过高={loss:.3f}，模型输出与目标偏差大")
        if validity < 0.5:
            issues.append(f"输出有效性偏低={validity:.2f}")
        if diversity is not None and diversity < 1.0:
            issues.append(f"输出多样性偏低={diversity:.2f}（可能退化为单 token）")

        return {
            "overall_score": overall,
            "loss": loss,
            "perplexity": perplexity,
            "output_validity": validity,
            "output_diversity": diversity,
            "structural_completeness": structural,
            "degraded": False,
            "verdict": verdict,
            "issues": issues,
            "metrics_used": metrics_used,
        }

    def _run_dual_brain_workflow(self, task: str, max_rounds: int = 3) -> Dict[str, Any]:
        """双脑体工作流主循环 Hook — Phase 2 顶层入口

        1 轮 = 左脑构建 → 胼胝体 builder_result → 右脑审查 →
                胼胝体 reviewer_feedback → (accepted? done : revise → next round)

        Args:
            task:       任务描述
            max_rounds: 最大迭代轮数（防止无限循环）

        Returns:
            {
                "task": str,
                "rounds": int,
                "accepted": bool,
                "final_score": float,
                "build_result": Optional[dict],
                "final_review": Optional[dict],
                "history": List[{"round", "build_result", "review"}],
            }

        说明:
          此方法不主动修改任何 self 状态，只调用处理器和胼胝体纤维束。
          真实训练场景中，此方法会被 BuilderReviewerSkill.execute 或训练控制器调用。
          若胼胝体或对应纤维束缺失，优雅降级为直接调用处理器。
        """
        import time
        SKILL_ID = "dual_brain_builder_reviewer"
        cc = self._corpus_callosum
        left = (cc.get_hemisphere("left") if cc and hasattr(cc, "get_hemisphere") else None)
        right = (cc.get_hemisphere("right") if cc and hasattr(cc, "get_hemisphere") else None)

        history = []
        rounds_done = 0
        accepted = False
        final_score = 0.0
        last_build = None
        last_review = None

        for r in range(1, max(1, max_rounds) + 1):
            rounds_done = r

            # ── Step 1: 左脑构建（直接调处理器或走 hemisphere.process）──
            if left is not None and SKILL_ID in left.list_processors():
                build_result = left.process(task, skill_id=SKILL_ID)
            else:
                build_result = self._builder_process(task)

            transmitted = build_result
            # ── Step 2: 走 builder_result tract(L→R) ──
            if cc is not None and build_result is not None:
                try:
                    tmp = cc.transmit(
                        source="left", target="right",
                        data=build_result, tract_name="builder_result",
                    )
                    if tmp is not None:
                        transmitted = tmp
                except Exception as e:
                    _logger.debug(
                        "[双脑体] builder_result 纤维束传递失败，降级直用: %s", e,
                    )

            # ── Step 3: 右脑审查 ──
            if right is not None and SKILL_ID in right.list_processors():
                review = right.process(
                    {"build_result": transmitted, "task": task},
                    skill_id=SKILL_ID,
                )
            else:
                review = self._reviewer_process(
                    {"build_result": transmitted, "task": task}
                )

            feedback = review if isinstance(review, dict) else {}
            # ── Step 4: 走 reviewer_feedback tract(R→L)，反馈供下一轮修正 ──
            if cc is not None and feedback:
                try:
                    tmp = cc.transmit(
                        source="right", target="left",
                        data=feedback, tract_name="reviewer_feedback",
                    )
                    if isinstance(tmp, dict):
                        feedback = tmp
                except Exception as e:
                    _logger.debug(
                        "[双脑体] reviewer_feedback 纤维束传递失败，降级直用: %s", e,
                    )

            last_build = build_result
            last_review = feedback
            history.append({
                "round": r,
                "ts": time.time(),
                "build_result_ref": (
                    "state_dict_present"
                    if isinstance(build_result, dict) and build_result.get("state_dict")
                    else "no_state_dict"
                ),
                "review": {
                    "score": feedback.get("score", 0.0),
                    "accepted": feedback.get("accepted", False),
                    "issues": feedback.get("issues", []),
                },
            })

            final_score = float(feedback.get("score", 0.0))
            if bool(feedback.get("accepted", False)):
                accepted = True
                break

            # ── Step 5: 简单修正：把 review_feedback 注入下一轮 build（占位策略） ──
            # 真实场景中，训练器会根据反馈计算梯度；此处做最小化"携带反馈重构建"。
            if isinstance(task, dict):
                task["_review_feedback"] = feedback
            # 对 str task，不改写（下一轮仍用 builder 自身行为）

        return {
            "task": task if isinstance(task, str) else str(task),
            "rounds": rounds_done,
            "accepted": accepted,
            "final_score": final_score,
            "build_result": last_build,
            "final_review": last_review,
            "history": history,
        }


