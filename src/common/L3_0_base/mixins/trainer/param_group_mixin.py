# -*- coding: utf-8 -*-
"""ParamGroupMixin — 参数组收集 + 反思辅助损失

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责：
- 遍历 orchestrator 收集所有 nn.Module 参数组（用于 build_optimizer）
- 反思经验附加监督（P84：语料主任务 + 失败教训辅助 CE）

依赖主类持有：_orchestrator / _trainable_components / _reflection_stats /
_reflection_loss_weight
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
from torch import nn

logger = logging.getLogger(__name__)


class ParamGroupMixin:
    """参数组收集 + 反思辅助损失 Mixin

    用法：主类继承本 Mixin，即可获得参数组收集与反思辅助损失能力。
    依赖主类持有 _orchestrator / _trainable_components 等实例属性。
    """

    def _collect_all_param_groups(self, base_lr: float, base_wd: float,
                                   components_cfg: Dict[str, Dict]) -> List[Dict]:
        """遍历 orchestrator 上所有 nn.Module，为每个构建独立参数组。"""
        bt = self._orchestrator
        # [P153 薄入口修复 2026-08-31] 移除 bt is None 提前返回，
        # 使后续兜底逻辑（E2ELanguageBridge/CognitiveMatrixCore 单例收集）生效。

        param_groups = []
        seen_ids = set()

        def _add_group(name, module, lr_scale=1.0, wd=None):
            if module is None or not isinstance(module, nn.Module):
                return
            # 只收集未在其他参数组中出现过的参数（消除跨组重复参数 warning；
            # 原 50% 阈值逻辑会把含 <50% 重复参数的整组加入，导致同一参数跨组重复）
            params = [p for p in module.parameters()
                      if p.requires_grad and isinstance(p, torch.Tensor) and id(p) not in seen_ids]
            if not params:
                return
            seen_ids.update(id(p) for p in params)
            param_groups.append({
                "params": params,
                "lr": base_lr * lr_scale,
                "weight_decay": float(wd) if wd is not None else base_wd,
                "name": name,
            })

        # [P148] 优先从 TrainableComponent 注册表收集所有自动注册的全脑组件
        if hasattr(self, '_trainable_components') and self._trainable_components:
            for comp_name, comp in self._trainable_components.items():
                if comp is not None and isinstance(comp, nn.Module):
                    comp_cfg = components_cfg.get(comp_name, {})
                    _add_group(f"trainable.{comp_name}", comp,
                               lr_scale=comp_cfg.get("lr_scale", 1.0),
                               wd=comp_cfg.get("weight_decay"))
            logger.info("[P148] 从TrainableComponent收集: %d个组件, 当前参数组数=%d",
                         len(self._trainable_components), len(param_groups))

        # 已知属性
        for attr_name in ["model", "bridge", "vision_model", "audio_model",
                           "touch_model", "H"]:
            mod = getattr(bt, attr_name, None)
            if mod is not None and isinstance(mod, nn.Module):
                comp_cfg = components_cfg.get(attr_name, {})
                _add_group(attr_name, mod,
                            lr_scale=comp_cfg.get("lr_scale", 1.0),
                            wd=comp_cfg.get("weight_decay"))

        # _extension_modules 中所有 nn.Module
        ext = getattr(bt, "_extension_modules", {})
        if isinstance(ext, dict):
            for ename, emod in ext.items():
                if isinstance(emod, nn.Module):
                    comp_cfg = components_cfg.get(ename, {})
                    _add_group(f"ext.{ename}", emod,
                                lr_scale=comp_cfg.get("lr_scale", 1.0),
                                wd=comp_cfg.get("weight_decay"))

        # [全脑优化器无参数修复 2026-08-26] 纯 mixin orchestrator（未挂
        # model/H 等平铺属性与 _extension_modules，仅经 _get_brain_soul() 提供
        # soul/assembler）时，语言组件 _whole_brain_forward 从
        # _regions['language_system'].components['self_assembling_model']（或
        # _reg._instances）取——上方遍历收集不到任何参数 → build_optimizer=False
        # → _wb_opt=None → run_unified_step L1100 每步记失败、L1214 并图条件不成立
        # → 全脑 wb_loss 永不进统一计算图。此处仅在**完全无可收集参数**时从
        # soul.assembler 兜底收集语言组件，保证全脑优化器非空；有平铺属性时
        # 走原路径零回归（_add_group 内部 seen_ids 去重，不重复并入）。
        if not param_groups:
            try:
                _soul = (bt._get_brain_soul()
                         if hasattr(bt, "_get_brain_soul") else None)
                _as_ = getattr(_soul, "assembler", None) if _soul is not None else None
                if _as_ is not None:
                    _lm = None
                    try:
                        _regions = getattr(_as_, "_regions", {})
                        _lr = (_regions.get("language_system")
                               if isinstance(_regions, dict) else None)
                        if _lr is not None:
                            _lm = getattr(_lr, "components",
                                          {}).get("self_assembling_model")
                        if _lm is None:
                            _lm = getattr(getattr(_as_, "_reg", None),
                                          "_instances", {}).get(
                                "self_assembling_model")
                    except Exception:  # noqa: BLE001 — L8
                        _lm = None
                    if _lm is not None:
                        _add_group("brain.soul.language_model", _lm)
            except Exception as e:
                logger.debug("_collect_all_param_groups 操作失败: %s", e)

        # [P153 薄入口修复 2026-08-31] orchestrator=None 时从 E2ELanguageBridge
        # 和 CognitiveMatrixCore 单例收集参数，使核心引擎在薄入口模式下也能训练。
        if not param_groups:
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
                _bridge = E2ELanguageBridge.get_instance()
                if _bridge is not None:
                    _fh = getattr(_bridge, "_four_head", None)
                    if _fh is not None:
                        _add_group("e2e.four_head", _fh)
                    _cd = getattr(_bridge, "_concept_decoder", None)
                    if _cd is not None:
                        _add_group("e2e.concept_decoder", _cd)
                    _pe = getattr(_bridge, "_percept_encoders", None) or {}
                    # [感知编码器容器化 2026-09-13] ModuleDict 非 dict 子类，原
                    # isinstance(_pe, dict) 判定恒 False → 三编码器静默丢失（白算复发）。
                    # 改真值判定；并仅取三模态键，避免 proj/auto_blocks 与下方重复入组。
                    _pkeys = getattr(_bridge, "_PERCEPT_MODAL_KEYS",
                                     ("vision", "audio", "touch"))
                    if _pe:
                        for _pk, _penc in _pe.items():
                            if _pk in _pkeys and _penc is not None:
                                _add_group(f"e2e.percept.{_pk}", _penc)
                    _pp = getattr(_bridge, "_percept_proj", None)
                    if _pp is not None:
                        _add_group("e2e.percept_proj", _pp)
                    _sc = getattr(_bridge, "_self_correction", None)
                    if _sc is not None:
                        _add_group("e2e.self_correction", _sc)
                    _li = getattr(_bridge, "_liquid_integrator", None)
                    if _li is not None:
                        _add_group("e2e.liquid_integrator", _li)
            except Exception as e:
                logger.debug("_collect_all_param_groups 操作失败: %s", e)
            try:
                from common.L4_1_models.matrix.core import CognitiveMatrixCore
                _core = CognitiveMatrixCore.get_instance()
                if _core is not None:
                    _add_group("matrix.core", _core)
            except Exception as e:
                logger.debug("_collect_all_param_groups 操作失败: %s", e)

        return param_groups

    def _attach_reflection_aux(self, base_loss: Any, batch: Any,
                               dev: Any, core: Any, _vg: Any) -> Any:
        """[P84] 反思经验附加监督：语料主任务 + 失败教训辅助 CE（小权重）

        修复反思源架空：auto 恒走语料批次后 reflection 分支被跳过，改为
        语料批次携带 reflection 字段（失败教训结构化文本），此处并入辅助
        目标——模型从失败教训中学习（目标/动作/失败类别 语言模式）。
        L8：反思不可用/计算失败 → 原 loss 不变，不阻塞主训练。
        """
        try:
            ref_text = (batch or {}).get("reflection") if isinstance(batch, dict) else None
            if not ref_text:
                return base_loss
            from common.L4_0_engines.cognitive.e2e_language_bridge import (
                E2ELanguageBridge)
            bridge = E2ELanguageBridge.get_instance()
            ref_ids = torch.tensor([_vg.tokenize(ref_text)])
            ref_seq = bridge.text_to_token_seq(ref_text, dev, core)
            ref_loss = bridge.compute_e2e_loss(core, ref_seq, ref_ids)
            if ref_loss is None:
                return base_loss
            self._reflection_stats["steps"] += 1
            self._reflection_stats["last_text"] = str(ref_text)[:120]
            # [2026-08-19 系统论诊断②] 反思监督权重 × 任务效用动态权重
            # （映射 consistency；enabled=false 恒 1.0 零回归；L8 回退 1.0）
            try:
                from common.L4_0_engines.cognitive.task_goal_weighting import (
                    TaskGoalWeighting,
                )
                _rw = TaskGoalWeighting.get_instance().weight_for("reflection")
            except Exception:  # noqa: BLE001 — L8
                _rw = 1.0
            # [2026-08-19 系统论诊断③] 反思源数值监控（只读，L8 不阻塞）
            try:
                from common.L4_0_engines.cognitive.loss_source_monitor import (
                    LossSourceMonitor,
                )
                LossSourceMonitor.get_instance().record(
                    "reflection",
                    float(ref_loss.detach().item())
                    if isinstance(ref_loss, torch.Tensor) else float(ref_loss))
            except Exception as e:
                logger.debug("_attach_reflection_aux 操作失败: %s", e)
            return base_loss + ref_loss * self._reflection_loss_weight * _rw
        except Exception as e:  # noqa: BLE001 — L8
            self._reflection_stats["degraded"] += 1
            logger.debug("反思附加监督降级(跳过): %s", str(e)[:80])
            return base_loss
