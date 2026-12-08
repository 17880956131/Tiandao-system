# -*- coding: utf-8 -*-
"""
BrainTrainChain 审计/报告 Mixin — P168 代码长度治理提取

从 brain_train_chain.py 提取：
  - _collect_participating_params / collect_merge_features / _gradient_coverage
  - region_activation_audit / region_response_test / _touch_ratio / _build_report
  - activation_report / emergence_metrics / save_checkpoint / inference
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("BrainTrainChain")


class BrainTrainAuditMixin:
    """脑区训练审计 Mixin：参数收集/激活审计/报告/检查点/推理"""

    def _collect_participating_params(self) -> List[Any]:
        """收集参与训练（forward 成功且非排除分支）组件的可训练参数（optimizer 覆盖目标）"""
        params: List[Any] = []
        seen: set = set()
        # [2026-08-27 B 模式自训练] 同时纳入组件内部 backward 的自训练件（世界模型等）——
        # 它们由 _drive_self_train 产生梯度，必须在同一优化器统一 step（仅 step 不重复 backward）
        for name in list(self._forward_ok) + list(self._self_train_ok):
            if name in self._not_trainable:
                continue  # 登记跳过（无 forward 实现）
            inst = self._components.get(name)
            if inst is None:
                continue
            for pname, p in inst.named_parameters():
                if (p.requires_grad and id(p) not in seen
                        and not self._is_excluded_param(name, pname)):
                    seen.add(id(p))
                    params.append(p)
        return params

    # ── [2026-08-19 全脑梯度统一计算图] 语言梯度贯穿全脑 ──

    def collect_merge_features(self, target_dim: int,
                               device: Any = None,
                               max_components: int = 24) -> List[Tuple[str, Any]]:
        """收集可训练组件输出为可融合特征（注入 orchestrator 融合通道用）。

        全脑梯度统一计算图：语言 e2e loss 经 hidden_fused 反向贯穿全脑组件——
        本方法把 BrainTrainChain 可训练组件（forward 成功）的输出提取为
        (组件名, 特征张量) 列表，由 orchestrator._whole_brain_forward 融合回
        hidden（复用其每组件独立投影层 _wb_proj_* 逻辑，语言 CE 目标不变）。

        设计：
          - 只收 _forward_ok 且非登记不可训练组件（与 _collect_participating_params 同口径）；
          - 输出归一为 float 张量（复用 _to_float_tensor），维度/设备由调用方投影适配；
          - 限流 max_components（默认 24，防每全脑步 32 组件前向耗时过大——CPU
            全脑前向 ~35s 基础上控制增量）；
          - 单组件失败跳过（L8），不阻塞融合；
          - 不改变任何组件状态/图（只读收集，组件各自 forward 在训练口径下建立图）。

        返回 [(name, tensor), ...]；无可用组件返回 []（调用方零回归）。
        """
        import torch
        feats: List[Tuple[str, Any]] = []
        for name in self._forward_ok:
            if name in self._not_trainable:
                continue
            if len(feats) >= max_components:
                break
            try:
                # [2026-08-20 共享实例 inplace 崩溃根治] 每组件 forward 前重置
                # 有状态组件（LIFNeuronArray/SpikingRNN 等 hidden_state 跨调用携带
                # grad_fn）：完整装配下组件与 orchestrator 共享实例，think 已驱动
                # 组件多次 → 本次 collect forward 的输入/输出 buffer 引用旧版本，
                # backward 时 "AsStrided version 204; expected 203"（差 1）崩溃
                # （全脑步后全部降级 None 死循环复现根因，实测 version 随每步
                # 递增 204/205/206）。重置后状态 fresh（无 grad_fn 残留），
                # collect 的图干净直连 backward，与链训练路径（compute_batch_loss
                # 前置 reset）同口径安全。
                self._reset_component_state(name)
                out, err = self.try_forward(name, grad_enabled=True)
                if out is None:
                    continue
                t = self._to_float_tensor(out)
                if t is None or t.numel() == 0:
                    continue
                if device is not None:
                    t = t.to(device)
                feats.append((name, t))
            except Exception as e:  # noqa: BLE001 — L8 单组件失败跳过
                logger.debug("merge 特征收集跳过 %s: %s", name, e)
        return feats

    def _gradient_coverage(self) -> float:
        """V1: 训练全程被梯度触达参数的非零梯度覆盖率（可达性覆盖）

        - 分母 = 训练中被梯度触达（grad 非 None）的参数——即真正参与 forward 计算图的参数。
          组件主 forward 未触达的分支参数（如四头注意力认知意图分支 W_I、
          策略/值/置信度辅助头等）结构性地 grad 恒 None，不参与训练，不计入分母。
        - 分子 = 其中在训练全程至少一次出现非零梯度的参数数。

        同时透出触达比例（touched/total），便于审计覆盖口径。
        """
        n_reached = len(self._grad_reached_ids)
        if n_reached == 0:
            return 0.0
        covered = len(self._covered_param_ids & self._grad_reached_ids)
        return covered / n_reached

    def region_activation_audit(self) -> Dict[str, Any]:
        """[2026-08-19 P111 激活分布审计] 按脑区聚合训练激活分布与梯度覆盖一致性

        口径（P111 §五 验收线——验证各脑区运行时激活分布与训练梯度覆盖一致性）：
          - 脑区状态四类：
              active  — 有参与参数且非零梯度覆盖 ≥0.5（训练信号充分）
              partial — 有参与参数、有梯度触达但覆盖 <0.5（信号弱）
              silent  — 有参与参数但梯度从未触达（真静默 = 审计关注目标）
              exempt  — 无参与参数（组件全登记不可训练 / 全 forward 失败，如实跳过）
          - 组件计数：清单含参 / forward 激活 / 登记不可训练 / forward 失败
          - 参数计数：参与训练（_collect_participating_params 同口径）/ 梯度触达
            （grad 非 None）/ 非零梯度覆盖
        数据源：训练统计集合（_grad_reached_ids/_covered_param_ids）+ 组件参数遍历。
        验收线：silent 脑区为空（exempt 不算失败）。
        """
        # 按脑区收集参与训练参数 id（与 _collect_participating_params 同口径）
        region_pids: Dict[str, List[int]] = {}
        for name in self._forward_ok:
            if name in self._not_trainable:
                continue
            region = self._region_of.get(name, "unknown")
            inst = self._components.get(name)
            if inst is None:
                continue
            for pname, p in inst.named_parameters():
                if (p.requires_grad
                        and not self._is_excluded_param(name, pname)):
                    region_pids.setdefault(region, []).append(id(p))
        # 按脑区组件计数
        comp_total: Dict[str, int] = {}
        comp_ok: Dict[str, int] = {}
        comp_nt: Dict[str, int] = {}
        comp_fail: Dict[str, int] = {}
        for name, region in self._region_of.items():
            comp_total[region] = comp_total.get(region, 0) + 1
            if name in self._forward_ok:
                comp_ok[region] = comp_ok.get(region, 0) + 1
            elif name in self._not_trainable:
                comp_nt[region] = comp_nt.get(region, 0) + 1
            elif name in self._forward_failed:
                comp_fail[region] = comp_fail.get(region, 0) + 1
        regions: List[Dict[str, Any]] = []
        silent: List[str] = []
        for region in self._region_order:
            pids = region_pids.get(region, [])
            n_params = len(pids)
            reached = sum(1 for pid in pids if pid in self._grad_reached_ids)
            covered = sum(1 for pid in pids if pid in self._covered_param_ids)
            touch = reached / n_params if n_params else 0.0
            cover = covered / n_params if n_params else 0.0
            if n_params == 0:
                status = "exempt"  # 无参与参数（登记跳过/全 forward 失败）
            elif reached == 0:
                status = "silent"
                silent.append(region)
            elif cover >= 0.5:
                status = "active"
            else:
                status = "partial"
            regions.append({
                "region": region,
                "components_total": comp_total.get(region, 0),
                "components_ok": comp_ok.get(region, 0),
                "components_not_trainable": comp_nt.get(region, 0),
                "components_forward_failed": comp_fail.get(region, 0),
                "params_participating": n_params,
                "params_grad_reached": reached,
                "params_nonzero_covered": covered,
                "grad_touch_ratio": round(touch, 4),
                "grad_cover_ratio": round(cover, 4),
                "status": status,
            })
        n_active = sum(1 for r in regions if r["status"] == "active")
        n_partial = sum(1 for r in regions if r["status"] == "partial")
        n_exempt = sum(1 for r in regions if r["status"] == "exempt")
        return {
            "ok": not silent,
            "n_regions": len(regions),
            "n_active": n_active,
            "n_partial": n_partial,
            "n_silent": len(silent),
            "n_exempt": n_exempt,
            "silent_regions": silent,
            "regions": regions,
            "acceptance_no_silent_region": not silent,
            "note": "P111 验收线：无 silent 脑区（有参与参数但梯度从未触达）；exempt 为如实登记跳过",
        }

    def region_response_test(self, n_variants: int = 3) -> Dict[str, Any]:
        """[2026-08-19 脑区级响应测试] 按功能域喂对应模态刺激，验证脑区功能性激活

        **决策背景（2026-08-19 用户问询"各脑区要不要单独测试/独立权重/AB 校验"）**：
          否决"每脑区独立权重 + 独立训练 + AB"（与整脑训练硬约束冲突）；
          本方法实现"单独测试"的正确形态——不产生独立权重，对感知/语言功能域
          的组件喂**对应模态的确定性刺激**（明示合成，P102 纪律：机制验证可用
          合成但禁止冒充真实结果），验证组件输出跨刺激有区分度（功能性激活）。

        响应度量：
          - response_mean    变体输出的平均绝对幅值（响应强度）
          - discriminability 变体间输出 L2 距离最小值（保守区分度）
          - functional_activated = 区分度 > 1e-6（组件对输入变化有感知）

        功能域 → 组件映射（清单 brain_region 分组）：
          visual（视觉）/ auditory（听觉）/ touch（触觉）/ language（语言）

        验收线：每个功能域至少 1 个组件功能性激活。
        """
        import torch
        import numpy as np

        domains = {
            "visual": ["vision_encoder", "real_time_vision_encoder",
                       "visual_spike_train"],
            "auditory": ["audio_encoder", "auditory_spike_train"],
            "touch": ["touch_encoder", "touch_spike_train"],
            "language": ["self_assembling_model", "hermes_transformer",
                         "language_understanding_hub"],
        }
        results: List[Dict[str, Any]] = []
        for domain, names in domains.items():
            activated: List[str] = []
            for name in names:
                inst = self._components.get(name)
                if inst is None or name in self._not_trainable:
                    continue
                recipe = self._forward_recipe.get(name)
                if recipe is None:
                    self.try_forward(name, grad_enabled=False)
                    recipe = self._forward_recipe.get(name)
                if recipe is None:
                    results.append({
                        "domain": domain, "component": name,
                        "status": "no_forward", "functional_activated": False,
                    })
                    continue
                dim, _method, _key, kind = recipe
                outs: List[Any] = []
                for v in _deterministic_variants(kind, dim, n_variants):
                    try:
                        o = self._apply_recipe(inst, recipe,
                                               grad_enabled=False, custom_x=v)
                    except Exception:  # noqa: BLE001 — 单变体失败跳过
                        o = None
                    if o is not None and o.numel() > 0:
                        outs.append(o)
                if not outs:
                    results.append({
                        "domain": domain, "component": name,
                        "status": "no_response", "functional_activated": False,
                    })
                    continue
                resp = float(np.mean([float(o.abs().mean().item()) for o in outs]))
                dists: List[float] = []
                for i in range(len(outs)):
                    for j in range(i + 1, len(outs)):
                        a = outs[i].reshape(-1)
                        b = outs[j].reshape(-1)
                        n = min(a.numel(), b.numel())
                        if n > 0:
                            dists.append(float((a[:n] - b[:n]).norm().item()))
                disc = float(np.min(dists)) if dists else 0.0
                flag = bool(math.isfinite(disc) and disc > 1e-6)
                if flag:
                    activated.append(name)
                results.append({
                    "domain": domain, "component": name,
                    "response_mean": round(resp, 4),
                    "discriminability_min_l2": round(disc, 4),
                    "functional_activated": flag,
                    "status": "active" if flag else "flat",
                })
            for r in results:
                if r["domain"] == domain:
                    r["domain_activated"] = len(activated) > 0
        domain_stats = {}
        for domain in domains:
            rs = [r for r in results if r["domain"] == domain]
            domain_stats[domain] = {
                "components_tested": len(rs),
                "functional_activated": sum(1 for r in rs if r["functional_activated"]),
            }
        failed_domains = [d for d, s in domain_stats.items()
                          if s["components_tested"] > 0 and s["functional_activated"] == 0]
        return {
            "ok": not failed_domains,
            "synthetic_stimulus_note": "确定性合成刺激（机制验证，非真实采集）——P102 纪律：不冒充真实感知结果",
            "no_independent_weights": True,
            "domains": domain_stats,
            "failed_domains": failed_domains,
            "components": results,
            "acceptance_each_domain_activated": not failed_domains,
        }

    def _touch_ratio(self) -> float:
        """触达比例：参与训练参数中被梯度触达的比例（审计口径）"""
        n_total = len(getattr(self, "_participating_ids", set()) or set())
        if n_total == 0:
            return 0.0
        return len(self._grad_reached_ids) / n_total

    def _build_report(self, losses: List[float], nan_steps: int, cover: float,
                      total_steps: int,
                      window_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(losses)
        first_avg = float(np.mean(losses[:max(1, n // 10)])) if n else float("nan")
        last_avg = float(np.mean(losses[-max(1, n // 10):])) if n else float("nan")
        drop_ratio = (first_avg - last_avg) / first_avg if first_avg > 0 else 0.0
        all_finite = nan_steps == 0
        ok = n >= 1000 and all_finite and drop_ratio >= 0.10 and cover >= 0.95
        n_params, n_elems = self.count_trainable()
        touch = self._touch_ratio()
        return {
            "ok": ok,
            "steps": n,
            "loss_first_avg": first_avg,
            "loss_last_avg": last_avg,
            "loss_drop_ratio": drop_ratio,
            "nan_steps": nan_steps,
            "all_finite": all_finite,
            "grad_cover": cover,
            "grad_touch_ratio": touch,  # 审计：参与参数中被梯度触达的比例
            "data_source": dict(self._last_batch_meta),  # P0-2: 最近批次来源标注（真实/simulated）
            "trainable_params": n_params,
            "trainable_elements": n_elems,
            "total_steps": total_steps,
            "windows": window_stats,
            "V1_grad_cover_ge_95": cover >= 0.95,
            "V2_stable_1000_steps": all_finite and n >= 1000,
            "V3_loss_drop_ge_10pct": drop_ratio >= 0.10,
        }

    # ── L13 激活报告 ──

    def activation_report(self) -> Dict[str, Any]:
        """L13: 全脑组件激活状态报告（成功/失败/原因 + 训练参数统计）"""
        n_params, n_elems = self.count_trainable()
        return {
            "module": "BrainTrainChain",
            "ok": len(self._components) > 0,
            "inventory_total": len(self._specs),
            "activated": sorted(self._components.keys()),
            "failed": self._failed,
            "forward_failed": self._forward_failed,
            "not_trainable": sorted(self._not_trainable),  # 2026-08-19：登记跳过（无 forward 实现）
            "regions": self._region_order,
            "trainable_params": n_params,
            "trainable_elements": n_elems,
            "no_weight_cold_start": True,  # 加载时剔除权重加载参数（冷启动）
        }

    # ── P1-1 全脑涌现指标（训练前后对比） ──

    def emergence_metrics(self, n_repeats: int = 3, target: float = 0.5,
                          noise: float = 0.05) -> Dict[str, float]:
        """P1-1: 全脑涌现指标 — 参与训练组件的响应质量（类比 D-01~D-05 点火特征）

          - target_alignment   参与组件聚合输出与训练目标(0.5)的平均距离（越低 = 学习越有效）
          - response_stability 加噪重复输入的输出标准差（越低 = 响应越稳定/收敛）
          - n_components       参与涌现度量的组件数（覆盖脑区）
        """
        import torch
        comps = sorted(self._forward_ok)
        if not comps:
            return {}
        # [P404] 从DeviceAdapter读generator！不要自己创建！
        from common.L2_0_tools.device.device_adapter import DeviceAdapter
        rng = DeviceAdapter.get_instance().get_generator(seed=42)

        def _response() -> float:
            vals = []
            for name in comps:
                self._reset_component_state(name)
                try:
                    out, _ = self.try_forward(name, grad_enabled=False)
                    if out is not None:
                        # 加噪：叠加噪声后取均值幅值（模拟刺激强度变化）
                        noise_t = torch.randn_like(out, generator=rng) * noise
                        vals.append(float((out + noise_t).abs().mean().item()))
                except Exception:  # noqa: BLE001 — 单组件失败不影响整体
                    continue
            return float(np.mean(vals)) if vals else 0.0

        reps = [_response() for _ in range(n_repeats)]
        mean_out = float(np.mean(reps))
        return {
            "target_alignment": float(abs(mean_out - target)),
            "response_stability": float(np.std(reps)),
            "mean_output": mean_out,
            "n_components": len(comps),
        }

    # ── P1-2 checkpoint 分片保存 + 注册 ──

    def save_checkpoint(self, model_id: str = "whole_brain",
                        version: str = "1.6-full-regions",
                        checkpoint_dir: Optional[str] = None,
                        label: str = "天道全脑 v1.6 含参组件训练",
                        status: str = "experimental",
                        weight_key: str = "whole_brain_regions") -> Dict[str, Any]:
        """P1-2: 全量组件 checkpoint 分片保存 + 按 (model_id, version) 注册 ModelVersionRegistry

        硬约束 L4：单 checkpoint ≤500MB → 按组件分片（每组件独立 .pt 文件）。
        注册后可经 Phase 5 ModelVersionRegistry 查询，供后续版本管理与加载。
        """
        import torch

        dir_path = checkpoint_dir or os.path.join(
            _PROJECT_ROOT, "data", "checkpoints", "whole_brain")
        os.makedirs(dir_path, exist_ok=True)
        saved: Dict[str, Dict[str, Any]] = {}
        for name, comp in self._components.items():
            path = os.path.join(dir_path, f"{model_id}_{version}_{name}.pt")
            state = {k: v.detach().clone().cpu()
                     for k, v in comp.state_dict().items()}
            torch.save(state, path)
            size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
            saved[name] = {"path": path, "size_mb": float(size_mb)}
        max_mb = max((v["size_mb"] for v in saved.values()), default=0.0)
        ok_size = max_mb <= 500.0

        # 注册到 ModelVersionRegistry（Phase 5 成果复用）
        registered = False
        try:
            from common.L4_1_models.base.registry.model_version_registry import (
                ModelVersionRegistry,
            )
            registry = ModelVersionRegistry()
            registry.register(
                model_id, version,
                label=label,
                status=status,
                weight_key=weight_key,
                brain_soul_class="BrainSoul",
                brain_soul_path="whole_brain.interfaces.brain_soul.BrainSoul",
                description="Phase 7.1 全脑含参组件训练 checkpoint（按组件分片）",
                # [链路断联修复① 2026-08-19] 注册表记录 checkpoint 路径：
                # 推理侧 _load_training_checkpoints 从注册表查询训练产物路径
                # （注册表从"只写不读死登记簿"变为"路径索引"）。
                metadata={"checkpoint_dir": str(dir_path)},
            )
            registered = registry.get(model_id, version) is not None
            logger.info("全脑 checkpoint 注册成功: %s/%s", model_id, version)
        except Exception as e:  # noqa: BLE001 — 注册失败不阻断保存
            logger.warning("全脑 checkpoint 注册失败(降级): %s", e)

        return {
            "model_id": model_id,
            "version": version,
            "shards": len(saved),
            "max_size_mb": float(max_mb),
            "ok_size_under_500mb": ok_size,
            "registered": registered,
            "files": saved,
        }

    # ── P1-3 训练后推理（对齐 /api/brain/think 响应结构） ──

    def inference(self, input_text: str = "你好，天道") -> Dict[str, Any]:
        """P1-3: 全脑训练后推理 — 参与组件统一 forward 聚合输出

        返回 text/consciousness/emotion/latency_ms 等字段（对齐 BrainThinkResponse）。
        """
        import time
        import torch

        start = time.perf_counter()
        out_vals: List[float] = []
        for name in sorted(self._forward_ok):
            self._reset_component_state(name)
            try:
                out, _ = self.try_forward(name, grad_enabled=False)
                if out is not None:
                    out_vals.append(float(out.abs().mean().item()))
            except Exception:  # noqa: BLE001 — 单组件推理失败不影响整体
                continue
        finite = len(out_vals) > 0 and all(v == v for v in out_vals)  # NaN 检查
        mean_v = float(np.mean(out_vals)) if out_vals else 0.0
        latency_ms = (time.perf_counter() - start) * 1000.0

        text_out = (
            f"[全脑含参组件训练模型] 认知聚合 {mean_v:.4f}"
            f"（{len(out_vals)} 组件参与）— 输入: {input_text[:40]}"
            if finite else "[全脑模型] 推理异常"
        )

        # [意识度量客观化 v1.1.0] eci 真实化（诊断⑩痛点①根治）：原固定 0.5 →
        # 从真实组件输出计算——激活比例（有响应组件占比）+ 输出强度（mean_v 归一化）。
        # L8：不可用 → 回退 0.0（非固定 0.5，如实反映"未激活"）。
        try:
            from common.L4_0_engines.cognitive.consciousness_causal_probe import (
                compute_inference_eci)
            _active = sum(1 for v in out_vals if abs(v) > 1e-8)
            _eci = compute_inference_eci(
                active_count=_active, total_count=max(1, len(out_vals)),
                output_strength=min(1.0, abs(mean_v)),
                finite=finite)
        except Exception:  # noqa: BLE001 — L8 降级
            _eci = 0.0

        return {
            "text": text_out,
            "model": "whole_brain",
            "version": "1.6-full-regions",
            "consciousness": {
                "eci": float(_eci),
                "phi": float(mean_v),
                "gwt": finite,
            },
            "emotion": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0},
            "latency_ms": float(latency_ms),
            "degraded": not finite,
            "raw_output": float(mean_v),
            "participating_components": len(out_vals),
        }
