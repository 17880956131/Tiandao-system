# -*- coding: utf-8 -*-
"""ModelSystemBridge — 模型-系统桥接器 (L4 引擎层)

职责:
  - 为 C4 系统提供唯一且规范的模型访问入口
  - 隔离模型层 (L4) 和系统层 (L5) 的直接耦合
  - 统一推理/训练/状态查询/生命周期接口

金字塔定位:
  L4_0_engines/bridge/model_system_bridge.py  ← 本文件
  用途: 引擎层桥接, 被 L5 系统层通过桥接器调用模型

设计原则:
  - 模型层 (L4): 不持有任何系统引用, 不调用系统方法
  - 系统层 (L5): 通过桥接器访问模型, 不直接操作模型内部组件
  - 桥接器: 薄适配层, 仅做接口转换和异常防护

用法:
  bridge = ModelSystemBridge()
  bridge.bind(orchestrator)      # Bootstrap 完成后调用
  result = bridge.infer("你好", sensory_context=vec)
  bridge.train_step("训练文本")
  state = bridge.get_cognitive_state()
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("ModelSystemBridge")

# [P433 U1] 思考预算 effort → 门控策略映射（三档+auto；固定语义常量）
#   force_fast: 快路径偏好（low——快速响应优先）
#   force_think: 强制慢路径全脑深度思考（high——绕过 laya 快路径）
#   auto/medium: 现状（laya should_think 自主决策；medium 为计算预算扩展占位）
_EFFORT_GATE = {
    "low": {"force_fast": True, "force_think": False},
    "auto": {"force_fast": False, "force_think": False},
    "medium": {"force_fast": False, "force_think": False},
    "high": {"force_fast": False, "force_think": True},
}

# [P433 U1] effort → 生成 token 预算（与 mtp_decoder._EFFORT_BUDGET 同值；
# 慢路径推理时 metadata 记录实际预算，供全链路生成器消费/审计）
_EFFORT_BUDGET = {
    "low": 64,
    "auto": 128,
    "medium": 128,
    "high": 256,
}


@dataclass
class BridgeMetrics:
    """桥接器调用统计"""
    infer_count: int = 0
    train_count: int = 0
    query_count: int = 0
    total_infer_ms: float = 0.0
    total_train_ms: float = 0.0
    errors: int = 0
    last_error: str = ""
    last_active: float = field(default_factory=time.time)

    def record_infer(self, elapsed_ms: float):
        self.infer_count += 1
        self.total_infer_ms += elapsed_ms
        self.last_active = time.time()

    def record_train(self, elapsed_ms: float):
        self.train_count += 1
        self.total_train_ms += elapsed_ms
        self.last_active = time.time()

    def record_error(self, msg: str):
        self.errors += 1
        self.last_error = msg


from common.L2_0_tools.inference._types import InferenceResult


class L4ModelSystemBridge(BaseModule):
    """模型-系统桥接器 — C4 系统访问全脑模型的唯一入口

    封装:
      - 推理: infer() / infer_batch()
      - 训练: train_step()
      - 状态: get_cognitive_state() / get_brain_activity() / get_memory_snapshot()
      - 生命周期: bind() / unbind() / is_ready()
    """

    _tiandao_meta = {
        "name": "model_system_bridge",
        "brain_region": "dorsolateral_pfc_integration",
        "brain_function": "背外侧前额叶整合区 — 系统间决策桥接",
        "role": "bridge",
        "trainable": False,
        "call_method": "infer",
        "description": "C4系统访问全脑模型的唯一入口，接口转换与隔离",
    }

    def __init__(self, name: str = "ModelSystemBridge"):
        super().__init__(name=name)
        self._model = None
        self._orchestrator = None
        self._matrix = None
        self._bound = False
        self._metrics = BridgeMetrics()
        # [P418 Phase 3] 动态脑区激活状态（配置化，默认关）
        self._activation_policy = None
        self._activation_stats = {
            "last_task_type": "general",
            "last_active_regions": ["language"],
            "last_skipped_modalities": [],
            "gated_infers": 0,
        }
        logger.info("ModelSystemBridge 初始化完成 (未绑定)")

    # ── 绑定/解绑 ──

    def bind(self, orchestrator=None, model=None, matrix=None):
        """绑定模型和编排器

        调用时机: Bootstrap 完成后, 系统启动时
        """
        if orchestrator is not None:
            self._orchestrator = orchestrator
            # [P494 修复] 原 `if hasattr(orchestrator,'model')` 无条件赋值，
            # 装配点用 orchestrator.model=None 的编排器 bind 会覆盖已绑定的全脑模型
            # → "绑定完成但模型不可用"（写了≠接上：有效绑定被空模型覆盖）。
            if hasattr(orchestrator, 'model') and orchestrator.model is not None:
                self._model = orchestrator.model
            if hasattr(orchestrator, 'H') and orchestrator.H is not None:
                self._matrix = orchestrator.H
        if model is not None:
            self._model = model
        if matrix is not None:
            self._matrix = matrix

        self._bound = self._model is not None
        if self._bound:
            logger.info("模型已绑定: %s", type(self._model).__name__)
        else:
            logger.warning("绑定完成但模型不可用")

    def unbind(self):
        """解绑 (系统关闭时调用)"""
        self._model = None
        self._orchestrator = None
        self._matrix = None
        self._bound = False
        logger.info("已解绑")

    # ── 监控感知闭环 (P280) ──

    def load_monitor_perception(self, cache_dir: Optional[str] = None
                                ) -> Optional[np.ndarray]:
        """[P280] 读常驻监控缓存 latest.npz 多视角帧 → MultiViewFusionEncoder
        融合特征 (1024) 作为感知上下文向量（sensory_context 供给推理）。

        真实优先：监控缓存由 scripts/monitor_wall.py 持续刷新
        （3 摄独立帧 + 音频电平）；无缓存/失败返回 None（推理不阻塞）。
        """
        import os
        try:
            import numpy as _np
            import torch as _t
            if cache_dir is None:
                _base = os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.dirname(
                        os.path.dirname(os.path.abspath(__file__))))))
                cache_dir = os.path.join(
                    _base, "data", "cache", "monitor")
            _p = os.path.join(cache_dir, "latest.npz")
            if not os.path.exists(_p):
                return None
            _d = _np.load(_p, allow_pickle=True)
            _img = _d["image"]
            if _img is None or _img.ndim != 4:
                return None
            from common.L4_1_models.sensory.vision_encoder import (
                MultiViewFusionEncoder)
            _m = MultiViewFusionEncoder(n_views=_img.shape[0])
            _m.eval()
            _x = _t.from_numpy(
                _img.astype("float32")).unsqueeze(0)  # (1,N,3,64,64)
            with _t.no_grad():
                _f = _m(_x).squeeze(0).numpy()        # (1024,)
            return _f.astype("float32")
        except Exception as _e:  # noqa: BLE001 — 感知失败不阻塞推理
            logger.debug("P280 监控感知加载失败: %s", _e)
            return None

    @property
    def is_ready(self) -> bool:
        return self._bound and self._model is not None

    # ── 推理接口 ──

    def _get_laya_bridge(self):
        """[P418] 从 orchestrator/model 里找 laya_decision_bridge 组件"""
        # 先从 orchestrator 的组件列表里找
        if self._orchestrator is not None:
            # 尝试 _trainable_components
            if hasattr(self._orchestrator, '_trainable_components'):
                comps = getattr(self._orchestrator, '_trainable_components', {})
                if isinstance(comps, dict) and 'laya_decision_bridge' in comps:
                    return comps['laya_decision_bridge']
            # 尝试 _trainable_parts
            if hasattr(self._orchestrator, '_trainable_parts'):
                for name, comp in self._orchestrator._trainable_parts:
                    if 'laya' in name.lower() and hasattr(comp, 'should_think'):
                        return comp
        # 再从 model 里找
        if self._model is not None:
            if hasattr(self._model, 'get_component'):
                try:
                    comp = self._model.get_component('laya_decision_bridge')
                    if comp is not None and hasattr(comp, 'should_think'):
                        return comp
                except Exception as e:
                    logger.warning("_get_laya_bridge 执行失败: %s", e)
        return None

    def infer(self, text: str,
              sensory_context: Optional[np.ndarray] = None,
              audio_context: Optional[np.ndarray] = None,
              return_hidden: bool = True,
              effort: str = "auto") -> InferenceResult:
        """统一推理入口

        [P418] 双系统门控：
          - 快路径 (Laya): 自信度高 → 直接返回 laya 结果，不走全脑
          - 慢路径 (全脑): 自信度低 → 走全脑深度思考

        [P433 U1] 思考预算 v1（effort 分级——二值门控升级为三档+auto）：
          - auto（默认）: 现状（laya should_think 决定快慢路径）
          - low: 偏好快路径（快速响应优先）
          - medium: 与 auto 等价（占位——未来接计算预算扩展）
          - high: 强制慢路径全脑深度思考（绕过 laya 快路径）
          真正的"计算预算"（推理轮数/max_new_tokens 深度）需 lm_forward/generate
          预算参数扩展，登记待接（v1=门控分级落地，metadata 记录 effort 可观测）。

        Args:
            text: 输入文本
            sensory_context: 感知上下文向量 [可选]
            audio_context: 音频上下文向量 [可选]
            return_hidden: 是否返回隐藏状态
            effort: 思考预算档位（auto/low/medium/high）

        Returns:
            InferenceResult
        """
        if not self.is_ready:
            return InferenceResult(text="", confidence=0.0,
                                   metadata={"error": "model_not_bound"})

        # [P433 U1] effort → 门控策略映射（三档+auto；固定语义常量，非训练超参）
        _eff = _EFFORT_GATE.get(effort or "auto", _EFFORT_GATE["auto"])

        t0 = time.perf_counter()
        try:
            # [P418] 双系统门控：先走 laya 快路径
            laya_bridge = self._get_laya_bridge()
            if laya_bridge is not None:
                try:
                    gate_result = laya_bridge.should_think(text)
                    confidence = gate_result.get("confidence", 0.0)
                    need_thinking = gate_result.get("need_thinking", True)
                    quick_answer = gate_result.get("quick_answer", 0)

                    # [P433 U1] effort 门控：
                    #   快路径条件 = (laya 不自信时除非 low 且 laya 有答案) 且非 high 强制思考
                    _fast_ok = (not need_thinking
                                or (_eff["force_fast"] and quick_answer not in (0, None)))
                    if _fast_ok and not _eff["force_think"]:
                        # 快路径：laya 直接答，不走全脑
                        # （effort=high 时即使 laya 自信也强制走全脑深度思考）
                        elapsed = (time.perf_counter() - t0) * 1000
                        self._metrics.record_infer(elapsed)
                        logger.debug("[P418] 快路径命中: conf=%.3f, answer=%s",
                                     confidence, quick_answer)
                        return InferenceResult(
                            text=f"[快路径] 决策结果: {quick_answer}",
                            confidence=confidence,
                            metadata={
                                "elapsed_ms": elapsed,
                                "path": "fast_laya",
                                "confidence": confidence,
                                "effort": effort,
                            },
                        )
                    else:
                        # 慢路径：走全脑深度思考
                        logger.debug("[P418] 慢路径触发: conf=%.3f, effort=%s",
                                     confidence, effort)
                except Exception as e:
                    logger.debug("[P418] 门控判断失败，走慢路径: %s", e)

            # [P418 Phase 3] 动态脑区激活：任务类型识别 + 输入模态门控
            policy = self._load_activation_policy()
            if policy.get("enabled", False):
                _task = self._detect_task_type(text)
                _active = self._resolve_active_regions(_task)
                sensory_context, audio_context, _skipped = self._gate_contexts(
                    _task, sensory_context, audio_context)
                self._activation_stats.update({
                    "last_task_type": _task,
                    "last_active_regions": _active,
                    "last_skipped_modalities": _skipped,
                })
                self._activation_stats["gated_infers"] += 1
                logger.debug("[P418] 激活策略: task=%s regions=%s skipped=%s",
                             _task, _active, _skipped)

            # 尝试 lm_forward
            if hasattr(self._model, 'lm_forward'):
                output = self._model.lm_forward(
                    text, sensory_context, audio_context,
                    return_hidden=return_hidden,
                )
            elif hasattr(self._model, 'forward'):
                output = self._model.forward(text)
            else:
                output = text

            elapsed = (time.perf_counter() - t0) * 1000
            self._metrics.record_infer(elapsed)

            if isinstance(output, dict):
                hidden = output.get("hidden_state")
                return InferenceResult(
                    text=output.get("text", str(output)),
                    hidden_state=(hidden.detach().cpu().numpy()
                                  if hasattr(hidden, 'detach') else hidden),
                    metadata={"elapsed_ms": elapsed, "path": "slow_brain",
                              "effort": effort,
                              "budget": _EFFORT_BUDGET.get(effort or "auto", 128)},
                )
            return InferenceResult(
                text=str(output),
                metadata={"elapsed_ms": elapsed, "path": "slow_brain",
                          "effort": effort,
                          "budget": _EFFORT_BUDGET.get(effort or "auto", 128)},
            )

        except Exception as e:
            self._metrics.record_error(str(e))
            logger.warning("推理失败: %s", e)
            return InferenceResult(text="", confidence=0.0,
                                   metadata={"error": str(e)})

    def infer_batch(self, texts: List[str],
                    sensory_batch: Optional[np.ndarray] = None,
                    **kwargs) -> List[InferenceResult]:
        """批量推理"""
        return [self.infer(t, sensory_context=sensory_batch, **kwargs)
                for t in texts]

    # ── 训练接口 ──

    def train_step(self, text: str,
                   sensory_vec: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """执行一步训练 (由系统层触发, 如 desktop_loop)"""
        if not self.is_ready:
            return {"loss": None, "error": "model_not_bound"}

        t0 = time.perf_counter()
        try:
            if self._orchestrator is not None and hasattr(
                self._orchestrator, 'train_step'
            ):
                result = self._orchestrator.train_step(text, sensory_vec)
            elif hasattr(self._model, 'train_step'):
                result = self._model.train_step(text, sensory_vec)
            else:
                result = {"loss": 0.0, "note": "train_step_not_available"}

            elapsed = (time.perf_counter() - t0) * 1000
            self._metrics.record_train(elapsed)
            result["train_ms"] = round(elapsed, 1)
            return result

        except Exception as e:
            self._metrics.record_error(str(e))
            return {"loss": None, "error": str(e)}

    # ── 状态查询 ──

    def get_cognitive_state(self) -> Dict[str, float]:
        """获取当前认知意识状态"""
        if self._matrix is not None:
            try:
                if hasattr(self._matrix, 'born_probabilities'):
                    return self._matrix.born_probabilities()
                if hasattr(self._matrix, 'state'):
                    s = self._matrix.state
                    return {
                        "updates": s.meta.get("updates", 0),
                        "wave_cycles": s.meta.get("wave_cycles", 0),
                        "coherence": s.meta.get("coherence", 0.0),
                    }
            except Exception as e:
                logger.warning("get_cognitive_state 执行失败: %s", e)
        return {"status": "unavailable"}

    # ── [P418 Phase 3] 动态脑区激活 ──

    def _load_activation_policy(self) -> Dict[str, Any]:
        """加载动态脑区激活策略（config_router，失败降级为空策略）"""
        if self._activation_policy is not None:
            return self._activation_policy
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            policy = load_yaml_config("model_brain_regions_activation_policy", required=False)
        except Exception as _e:
            logger.debug("[P418] 激活策略加载失败，降级为空策略: %s", _e)
            policy = None
        self._activation_policy = policy or {"enabled": False, "task_types": []}
        return self._activation_policy

    def _detect_task_type(self, text: str) -> str:
        """关键词打分任务识别（配置化表，命中分最高者胜）"""
        if not text:
            return str(self._activation_policy.get("default_task", "general"))
        text_l = text.lower()
        best_type, best_score = str(self._activation_policy.get("default_task", "general")), 0
        for t in self._activation_policy.get("task_types", []):
            score = sum(1 for kw in t.get("keywords", []) if kw.lower() in text_l)
            if score > best_score:
                best_type, best_score = t.get("id", best_type), score
        return best_type

    def _resolve_active_regions(self, task_type: str) -> List[str]:
        """任务类型 → 激活脑区集合"""
        for t in self._activation_policy.get("task_types", []):
            if t.get("id") == task_type:
                return list(t.get("active_regions", ["language"]))
        return list(self._activation_policy.get("default_active_regions", ["language"]))

    def _gate_contexts(self, task_type: str,
                       sensory_context: Any, audio_context: Any) -> Tuple[Any, Any, List[str]]:
        """按激活脑区门控输入模态：未激活区对应上下文置 None（省编码器前向）"""
        active = set(self._resolve_active_regions(task_type))
        gate = self._activation_policy.get("modal_gate", {})
        skipped = []
        for param, regions in gate.items():
            if not any(r in active for r in regions):
                if param == "sensory_context":
                    skipped.append("vision")
                    sensory_context = None
                elif param == "audio_context":
                    skipped.append("auditory")
                    audio_context = None
        return sensory_context, audio_context, skipped

    def get_brain_activity(self) -> Dict[str, float]:
        """获取各脑区当前激活状态"""
        if self._orchestrator is not None and hasattr(
            self._orchestrator, 'get_state_dict'
        ):
            try:
                return self._orchestrator.get_state_dict()
            except Exception as e:
                logger.warning("get_brain_activity 执行失败: %s", e)
        return {}

    def get_memory_snapshot(self, top_k: int = 10) -> List[Dict]:
        """获取工作记忆当前内容"""
        if self._model is not None and hasattr(self._model, 'get_memory'):
            try:
                return self._model.get_memory(top_k)
            except Exception as e:
                logger.warning("get_memory_snapshot 执行失败: %s", e)
        return []

    def get_component_list(self) -> Dict[str, List[str]]:
        """获取模型组件列表"""
        if self._model is not None and hasattr(self._model, 'list_components'):
            return self._model.list_components()
        if self._matrix is not None and hasattr(self._matrix, 'list_components'):
            return self._matrix.list_components()
        return {}

    # ── P1-2 新增接口：Checkpoint 管理 ──

    def save_checkpoint(self, path: str = None) -> bool:
        """保存检查点（通过 Bridge 而非直接访问 model）

        委托给 orchestrator 的 save_checkpoint 方法，
        保持系统层不直接访问模型内部。
        """
        if not self.is_ready:
            logger.warning("save_checkpoint: 模型未绑定")
            return False
        try:
            if self._orchestrator is not None and hasattr(
                self._orchestrator, 'save_checkpoint'
            ):
                result = self._orchestrator.save_checkpoint(path)
                self._metrics.query_count += 1
                return bool(result)
            logger.warning("save_checkpoint: orchestrator 无 save_checkpoint 方法")
            return False
        except Exception as e:
            self._metrics.record_error(str(e))
            logger.warning("save_checkpoint 失败: %s", e)
            return False

    def load_checkpoint(self, path: str) -> bool:
        """加载检查点

        通过 orchestrator 的 _load_checkpoint 方法恢复权重，
        保持系统层不直接操作模型参数。
        """
        if not self.is_ready:
            logger.warning("load_checkpoint: 模型未绑定")
            return False
        try:
            import torch
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            if self._orchestrator is not None:
                # 通过 orchestrator 的 _trainable_parts 恢复权重
                modules = checkpoint.get('modules', {})
                for name, obj in getattr(self._orchestrator, '_trainable_parts', []):
                    if name in modules and isinstance(obj, torch.nn.Module):
                        try:
                            obj.load_state_dict(modules[name], strict=False)
                        except Exception as e:
                            logger.error("load_checkpoint 执行失败: %s", e)
                # 恢复 Hilbert 状态
                hilbert_state = checkpoint.get('hilbert_state')
                if hilbert_state and hasattr(self._orchestrator, 'H'):
                    H = self._orchestrator.H
                    for key in ['_state_vec', '_density_mat', '_hamiltonian',
                                '_basis', '_inv_basis', '_next_auto_idx']:
                        if key in hilbert_state:
                            setattr(H, key, hilbert_state[key])
                self._metrics.query_count += 1
                logger.info("检查点已加载: %s", path)
                return True
            return False
        except Exception as e:
            self._metrics.record_error(str(e))
            logger.warning("load_checkpoint 失败: %s", e)
            return False

    # ── P1-2 新增接口：梯度与模型规格查询 ──

    def get_gradient_stats(self) -> Dict[str, Any]:
        """获取梯度统计（用于 P0-2 诊断）

        遍历所有可训练组件，统计梯度覆盖率和范数。
        """
        if not self.is_ready:
            return {"status": "model_not_bound"}
        try:
            orch = self._orchestrator
            if orch is None:
                return {"status": "orchestrator_not_available"}

            # 优先使用 orchestrator 的梯度诊断方法
            if hasattr(orch, '_compute_gradient_coverage'):
                diag = orch._compute_gradient_coverage()
                if diag is not None:
                    self._metrics.query_count += 1
                    return diag

            # 回退：手动统计
            import torch
            total_params = 0
            params_with_grad = 0
            components_with_grad = 0
            components_total = 0
            no_grad_components = []

            for name, obj in getattr(orch, '_trainable_parts', []):
                if not isinstance(obj, torch.nn.Module):
                    continue
                components_total += 1
                comp_has_grad = False
                for p in obj.parameters():
                    if p.requires_grad:
                        total_params += 1
                        if p.grad is not None and p.grad.abs().sum().item() > 0:
                            params_with_grad += 1
                            comp_has_grad = True
                if comp_has_grad:
                    components_with_grad += 1
                else:
                    no_grad_components.append(name)

            self._metrics.query_count += 1
            return {
                "coverage_pct": (params_with_grad / total_params * 100) if total_params > 0 else 0,
                "params_with_grad": params_with_grad,
                "params_total": total_params,
                "components_with_grad": components_with_grad,
                "components_total": components_total,
                "no_grad_components": no_grad_components,
            }
        except Exception as e:
            self._metrics.record_error(str(e))
            logger.warning("get_gradient_stats 失败: %s", e)
            return {"error": str(e)}

    def get_model_spec(self) -> Dict[str, Any]:
        """获取模型规格（脑区数、组件数、参数量）"""
        if not self.is_ready:
            return {"status": "model_not_bound"}
        try:
            orch = self._orchestrator
            if orch is None:
                return {"status": "orchestrator_not_available"}

            import torch
            total_params = 0
            trainable_params = 0
            component_count = 0
            component_list = []

            for name, obj in getattr(orch, '_trainable_parts', []):
                if isinstance(obj, torch.nn.Module):
                    component_count += 1
                    component_list.append(name)
                    for p in obj.parameters():
                        total_params += p.numel()
                        if p.requires_grad:
                            trainable_params += p.numel()

            self._metrics.query_count += 1
            return {
                "model_type": type(self._model).__name__ if self._model else "unknown",
                "component_count": component_count,
                "component_list": component_list,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "optimizer_type": type(orch.optimizer).__name__ if hasattr(orch, 'optimizer') and orch.optimizer else None,
                "param_groups": len(orch.optimizer.param_groups) if hasattr(orch, 'optimizer') and orch.optimizer else 0,
            }
        except Exception as e:
            self._metrics.record_error(str(e))
            logger.warning("get_model_spec 失败: %s", e)
            return {"error": str(e)}

    def get_trainable_parts(self) -> List[str]:
        """获取可训练组件名称列表"""
        if not self.is_ready:
            return []
        try:
            orch = self._orchestrator
            if orch is None:
                return []
            parts = [name for name, obj in getattr(orch, '_trainable_parts', [])
                     if isinstance(obj, __import__('torch').nn.Module)]
            self._metrics.query_count += 1
            return parts
        except Exception as e:
            logger.warning("get_trainable_parts 执行失败: %s", e)
            return []

    # ── 状态 ──

    def get_metrics(self) -> Dict[str, Any]:
        m = self._metrics
        return {
            "bound": self._bound,
            "model": type(self._model).__name__ if self._model else None,
            "infer_count": m.infer_count,
            "train_count": m.train_count,
            "query_count": m.query_count,
            "avg_infer_ms": (m.total_infer_ms / m.infer_count
                             if m.infer_count > 0 else 0),
            "avg_train_ms": (m.total_train_ms / m.train_count
                             if m.train_count > 0 else 0),
            "errors": m.errors,
            "last_error": m.last_error,
            "last_active": m.last_active,
        }


# [阶段2 修复] 兼容别名 — get_model_system_bridge() 引用 ModelSystemBridge,
# 实际类名为 L4ModelSystemBridge,添加别名保持兼容
ModelSystemBridge = L4ModelSystemBridge


# ── 全局单例 ──

_bridge_instance: Optional[ModelSystemBridge] = None
_bridge_lock = __import__('threading').Lock()


def get_model_system_bridge() -> ModelSystemBridge:
    """获取全局唯一的 ModelSystemBridge 单例

    所有 C4 系统通过此函数获取桥接器实例，
    不直接创建 ModelSystemBridge 对象。
    """
    global _bridge_instance
    if _bridge_instance is None:
        with _bridge_lock:
            if _bridge_instance is None:
                _bridge_instance = ModelSystemBridge()
    return _bridge_instance
