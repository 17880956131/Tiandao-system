# -*- coding: utf-8 -*-
"""意识度量客观化探针（ConsciousnessCausalProbe）— 系统论诊断⑩落地

问题（实锤）：推理输出 ECI/Φ/GWT 为粗略值（brain_train_chain/cold_start
推理侧 eci=0.5 固定常数；dynamic 多处 _last_eci 兜底 0.5），且无独立意识
状态验证闭环——核心宣称"认知意识模型"无独立验证。

方案（复用不重造）：
  - 复用 CognitiveMatrixCore.consciousness_decoder（7 维意识预测：eci/phi/
    gwt/activation/coherence/valence/arousal）+ forward（语义→compact→预测）
  - 独立验证闭环：确定性扰动核心意识态（±δ / 随机方向 δ，固定种子）
    → 重新 forward → 观测意识预测与 compact 的因果响应
  - 效应量 = mean_i(||pred_i - pred0||)（意识指标响应）+ compact_eff（状态响应）
  - 判定：eff > threshold → 因果链在岗（objective=True，意识度量客观反映状态）；
    否则 objective=False（如实登记"未验证"——不宣称意识证明）
  - 配置驱动（unified_training.yaml consciousness_probe 段，默认关零回归）
  - L8：核心不可用/异常 → 记录降级不 crash

接线：WholeBrainTrainingEngine.runtime_health_report 聚合（诊断⑦面板覆盖⑩）。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger("consciousness_probe")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


# ── 推理侧真实意识指标（诊断⑩痛点①根治） ──
# 背景：brain_train_chain/cold_start 推理侧原 eci=0.5 固定常数（粗略值不反映
# 真实状态）。此函数从真实组件输出（激活比例 + 输出强度）计算 eci，供两处推理
# 复用——意识度量客观化从"验证闭环"延伸到"推理输出真实化"。
# 语义（对齐 ConsciousnessSyncMetricsMixin 的激活度思想）：
#   eci = 0.6 * 激活比例 + 0.4 * 输出强度（均钳制 [0,1]）
#   - 激活比例：参与组件/模态中输出非零（有响应）的比例 → 意识广度
#   - 输出强度：输出绝对值均值归一化（sigmoid 式）→ 意识强度
#   L8：输入非法/空 → 返回 None（调用方回退固定值，零回归）
def compute_inference_eci(active_count: int = 0, total_count: int = 0,
                          output_strength: float = 0.0,
                          finite: bool = True) -> float:
    """从真实组件输出计算推理侧 eci（替代固定 0.5 常数）。

    Args:
        active_count: 输出非零（有响应）的组件/模态数
        total_count: 参与组件/模态总数
        output_strength: 输出绝对值均值（归一化到 [0,1]）
        finite: 输出是否有限（NaN 检查）

    Returns:
        eci ∈ [0,1]；输入非法/不有限 → 返回 0.0（L8：不硬编 0.5）
    """
    if not finite or total_count <= 0 or output_strength != output_strength:
        return 0.0
    try:
        active_ratio = min(1.0, max(0.0, active_count / total_count))
        strength = min(1.0, max(0.0, float(output_strength)))
        return round(0.6 * active_ratio + 0.4 * strength, 4)
    except Exception as e:  # noqa: BLE001 — L8 异常回退
        logger.debug("compute_inference_eci 执行失败: %s", e)
        return 0.0


class ConsciousnessCausalProbe:
    """意识→指标→输出因果链独立验证探针（单例，懒加载）。

    与 ConsciousnessSyncMetricsMixin 同层（认知引擎），复用其测量与核心 forward；
    不新建度量公式（L16 复用不重造）。
    """

    _instance: Optional["ConsciousnessCausalProbe"] = None

    @classmethod
    def get_instance(cls) -> "ConsciousnessCausalProbe":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """测试隔离：重置单例（下次 get_instance 重新加载配置）"""
        cls._instance = None

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._stats: Dict[str, Any] = {
            "calls": 0, "probes": 0, "objective": 0, "not_objective": 0,
            "degraded": 0, "last_effect": None, "last_compact_effect": None,
            "last_status": None, "last_error": None,
        }
        self._cfg: Dict[str, Any] = (config if config is not None
                                     else self._load_config())

    def _load_config(self) -> Dict[str, Any]:
        """consciousness_probe 配置段（unified_training.yaml，L8 缺失→空默认关）"""
        try:
            import yaml
            with open(os.path.join(_ROOT, "configs", "unified_training.yaml"),
                      "r", encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
            return c.get("consciousness_probe") or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("consciousness_probe 配置加载失败(默认关): %s", str(e)[:80])
            return {}

    # ── 配置访问 ──

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.get("enabled", False))

    def _scale(self) -> float:
        return max(0.0, float(self._cfg.get("perturbation_scale", 0.1)))

    def _threshold(self) -> float:
        return max(0.0, float(self._cfg.get("effect_threshold", 1e-4)))

    def _n_variants(self) -> int:
        return max(1, int(self._cfg.get("n_variants", 3)))

    def _seed(self) -> int:
        return int(self._cfg.get("seed", 42))

    # ── 核心：独立验证闭环 ──

    def probe(self, core: Any, bridge: Any = None) -> Dict[str, Any]:
        """确定性扰动核心意识态 → 观测意识预测/compact 因果响应（闭环）。

        基线：core.forward(确定性输入) → 意识预测 pred0（7 维）+ compact0。
        扰动：对核心状态施加 ±δ / 随机方向 δ（固定种子）→ 重新 forward → pred_i。
        效应量：eff = mean_i(||pred_i - pred0||)（意识指标响应）；
                compact_eff = mean_i(||compact_i - compact0||)（状态响应）。
        判定：eff > threshold → objective=True（因果链在岗）；
              否则 objective=False（如实登记未验证）。
        L8：核心不可用/forward 异常 → 记录降级返回降级结果，不 crash。
        """
        self._stats["calls"] += 1
        if not self.enabled:
            return {"ok": False, "reason": "disabled"}
        try:
            if core is None:
                raise RuntimeError("core 不可用")
            # 基线：确定性输入（零向量 → 占位输入；forward 内部有零填充）
            dev = next(core.parameters()).device
            with torch.no_grad():
                base = core.forward()
            pred0 = base.get("prediction")
            compact0 = base.get("compact")
            if pred0 is None or compact0 is None:
                raise RuntimeError("core forward 无意识预测/compact")
            pred0_v = pred0.detach().cpu().reshape(-1).float()
            compact0_v = compact0.detach().cpu().reshape(-1).float()

            # 扰动变体：确定性（固定种子）→ ±δ 方向 + 随机方向
            variants: List[torch.Tensor] = []
            scale = self._scale()
            if scale > 0:
                if core._state_param is not None:
                    variants.append(scale * torch.ones_like(core._state_param))
                    variants.append(-scale * torch.ones_like(core._state_param))
                g = DeviceAdapter.get_instance().get_generator()
                g.manual_seed(self._seed())
                for _ in range(max(0, self._n_variants() - 2)):
                    variants.append(scale * torch.randn(
                        core._state_param.shape, generator=g,
                        device=core._state_param.device))

            pred_diffs: List[float] = []
            compact_diffs: List[float] = []
            if variants:
                orig = core._state_param.detach().clone()
                with torch.no_grad():
                    for d in variants:
                        core._state_param.add_(d)
                        try:
                            r = core.forward()
                            p = r.get("prediction")
                            c = r.get("compact")
                            if p is None or c is None:
                                continue
                            pred_diffs.append(float(
                                (p.detach().cpu().reshape(-1).float()
                                 - pred0_v).pow(2).mean().sqrt().item()))
                            compact_diffs.append(float(
                                (c.detach().cpu().reshape(-1).float()
                                 - compact0_v).pow(2).mean().sqrt().item()))
                        finally:
                            core._state_param.copy_(orig)  # 恢复（状态不变原则）
            # 效应量：意识指标响应（预测差均值）+ 状态响应（compact 差均值）
            effect = float(sum(pred_diffs) / max(1, len(pred_diffs))) \
                if pred_diffs else 0.0
            compact_effect = float(sum(compact_diffs) / max(1, len(compact_diffs))) \
                if compact_diffs else 0.0
            objective = effect > self._threshold()
            self._stats["probes"] += 1
            self._stats["objective" if objective else "not_objective"] += 1
            self._stats["last_effect"] = round(effect, 6)
            self._stats["last_compact_effect"] = round(compact_effect, 6)
            self._stats["last_status"] = "objective" if objective else "not_objective"
            return {"ok": True, "objective": objective,
                    "effect": round(effect, 6),
                    "compact_effect": round(compact_effect, 6),
                    "n_variants": len(pred_diffs),
                    "pred0": [round(float(x), 4) for x in pred0_v[:7].tolist()]}
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            self._stats["degraded"] += 1
            self._stats["last_status"] = "exception"
            self._stats["last_error"] = repr(e)[:120]
            logger.debug("意识因果探针降级: %s", repr(e)[:120])
            return {"ok": False, "reason": f"exception: {repr(e)[:80]}"}

    # ── 状态 ──

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告：配置 + 统计（供健康面板/审计消费）"""
        return {
            "enabled": self.enabled,
            "config": dict(self._cfg),
            "stats": dict(self._stats),
        }
