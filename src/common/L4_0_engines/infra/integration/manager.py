# -*- coding: utf-8 -*-
"""
集成管理器 — 从 UnifiedSingularTrainer 中提取的外部组件集成职责

负责: 意识桥接、三线验证、IIT系统、MoE、稀疏注意力、
     世界模型桥接、元调制器、信息几何优化器、能量模型、
     主动学习、因果发现、训练管道控制器等外部组件的注册与调度
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch

from common.L2_0_tools.exception_handler import ExceptionHandler
from common.L1_0_definitions.types.verification_types import (
    VerificationResult, VerificationScenario, VerificationLineType)

_logger = logging.getLogger("IntegrationManager")


class ModuleIntegrationMgr(BaseModule):
    """集成管理器 — 统一管理外部组件的注册与调度"""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._eh = ExceptionHandler.skip_on_error(_logger, "IntegrationManager")
        self._components: Dict[str, Any] = {}

    # ── 组件注册 ──

    def register(self, name: str, component: Any) -> None:
        """注册外部组件"""
        self._components[name] = component

    def get(self, name: str) -> Optional[Any]:
        """获取已注册的组件"""
        return self._components.get(name)

    def has(self, name: str) -> bool:
        """检查组件是否已注册"""
        return name in self._components

    def list_registered(self) -> list:
        """列出所有已注册组件名"""
        return list(self._components.keys())

    # ── 快捷注册方法（兼容旧 set_xxx 接口） ──

    def set_consciousness_bridge(self, bridge) -> None:
        self.register("consciousness_bridge", bridge)

    def set_triple_verifier(self, verifier) -> None:
        self.register("triple_verifier", verifier)

    def set_iit_system(self, iit_system) -> None:
        self.register("iit_system", iit_system)

    def set_moe(self, moe) -> None:
        self.register("moe", moe)

    def set_sparse_attention(self, sparse_attn) -> None:
        self.register("sparse_attn", sparse_attn)

    def set_visual_sensory_provider(self, provider) -> None:
        self.register("visual_sensory_provider", provider)

    def set_world_model_bridge(self, bridge) -> None:
        self.register("world_model_bridge", bridge)

    def set_meta_modulator(self, modulator) -> None:
        self.register("meta_modulator", modulator)

    def set_info_geo_optimizer(self, info_geo) -> None:
        self.register("info_geo_optimizer", info_geo)

    def set_energy_model(self, energy_model) -> None:
        self.register("energy_model", energy_model)

    def set_active_learning(self, al_system) -> None:
        self.register("active_learning", al_system)

    def set_causal_discovery(self, causal) -> None:
        self.register("causal_discovery", causal)

    def set_training_pipeline_controller(self, controller) -> None:
        self.register("training_pipeline_controller", controller)

    def set_finetune_engine(self, engine) -> None:
        self.register("finetune_engine", engine)

    # ── 意识桥接操作 ──

    def compute_hilbert_state(
        self, sensory_vec: np.ndarray
    ) -> tuple:
        """通过意识桥接计算 Hilbert 状态"""
        bridge = self.get("consciousness_bridge")
        if bridge is None:
            return 0.5, 0.5, 0.5, None

        def _compute():
            return bridge.compute_hilbert_state(sensory_vec)

        return self._eh.safe_execute(_compute, default_return=(0.5, 0.5, 0.5, None))

    def inject_into_lstm(
        self, lstm_hidden: torch.Tensor, coherence: float,
        entropy: float, purity: float
    ) -> torch.Tensor:
        """通过意识桥接注入 LSTM"""
        bridge = self.get("consciousness_bridge")
        if bridge is None:
            return lstm_hidden

        def _inject():
            return bridge.inject_into_lstm(lstm_hidden.clone(), coherence, entropy, purity)

        return self._eh.safe_execute(_inject, default_return=lstm_hidden)

    def wave_delta_loss(
        self, coherence: float, entropy: float, purity: float
    ) -> torch.Tensor:
        """计算波函数增量损失"""
        bridge = self.get("consciousness_bridge")
        if bridge is None:
            return torch.tensor(0.0, device=self.device)

        def _compute():
            return bridge.wave_delta_loss(coherence, entropy, purity).to(self.device)

        return self._eh.safe_execute(
            _compute, default_return=torch.tensor(0.0, device=self.device))

    def update_preset_from_language(
        self, pooled, coherence: float, entropy: float,
        purity: float, lr: float = 0.005
    ) -> None:
        """更新语言预置状态"""
        bridge = self.get("consciousness_bridge")
        if bridge is None:
            return
        self._eh.safe_execute(
            lambda: bridge.update_preset_from_language(
                pooled.cpu(), coherence, entropy, purity, lr=lr))

    # ── 三线验证 ──

    def run_triple_verification(
        self, sensory_vec: np.ndarray, coherence: float, entropy: float
    ) -> Optional[Any]:
        """执行三线验证"""
        verifier = self.get("triple_verifier")
        if verifier is None:
            return None

        def _verify():
            cf = sensory_vec or np.zeros(1)
            n = min(128, max(len(cf) if hasattr(cf, '__len__') else 0, 1))
            cf_vec = np.zeros(128, dtype=np.float32)
            cf_vec[:n] = cf[:n]
            cf_vec = cf_vec / (np.linalg.norm(cf_vec) + 1e-9)

            kg_vec = np.tanh(float(coherence)) * np.ones(128, dtype=np.float32)
            nc_vec = np.tanh(float(entropy)) * np.ones(128, dtype=np.float32)

            r1 = VerificationResult(VerificationLineType.COGNITIVE_FREQUENCY, cf_vec, 0.75)
            r2 = VerificationResult(VerificationLineType.KNOWLEDGE_GRAPH, kg_vec, 0.7)
            r3 = verifier.encode_circuit_result(nc_vec, confidence=0.7)
            return verifier.verify(r1, r2, r3, scenario=VerificationScenario.DEFAULT)

        return self._eh.safe_execute(_verify)

    # ── IIT 系统 ──

    def compute_iit_phi(self, lstm_hidden: torch.Tensor) -> float:
        """计算 IIT Phi 值"""
        iit = self.get("iit_system")
        if iit is None:
            return 0.5

        def _compute():
            arr = lstm_hidden.detach().cpu().numpy().mean(axis=0, keepdims=True)
            phi_result = iit.compute_phi(arr)
            return phi_result.get("phi_effective", 0.5) if isinstance(phi_result, dict) else 0.5

        return self._eh.safe_execute(_compute, default_return=0.5)

    # ── 世界模型桥接 ──

    def compute_world_model_loss(
        self, lstm_hidden: torch.Tensor, token_ids: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """计算世界模型损失"""
        bridge = self.get("world_model_bridge")
        if bridge is None:
            return None
        return self._eh.safe_execute(
            lambda: bridge(lstm_hidden, token_ids))

    # ── 元调制器 ──

    def tick_meta_modulator(
        self, lstm_hidden: torch.Tensor, current_lr: float
    ) -> tuple:
        """Tick 元调制器，返回 (new_lr, overlay_alpha)"""
        modulator = self.get("meta_modulator")
        if modulator is None:
            return current_lr, 0.3

        def _tick():
            h_flat = lstm_hidden.detach().cpu().numpy().mean(axis=(0, 1))
            features = np.pad(h_flat, (0, max(0, 512 - len(h_flat))))[:512]
            meta_state = modulator.tick(features)
            return meta_state

        result = self._eh.safe_execute(_tick)
        if result is None:
            return current_lr * 1.2, 0.3
        new_lr = min(current_lr * 1.2, getattr(result, 'learning_rate', current_lr))
        coeffs = modulator.get_overlay_coefficients() if modulator else {}
        return new_lr, coeffs.get("new_weight", 0.3)

    # ── 信息几何优化器 ──

    def step_info_geo(
        self, model, lm_loss: float, lstm_hidden: torch.Tensor
    ) -> None:
        """执行信息几何优化步骤"""
        info_geo = self.get("info_geo_optimizer")
        if info_geo is None:
            return

        def _step():
            param_vec = []
            grad_vec = []
            for p in model.parameters():
                if p.grad is not None:
                    param_vec.append(p.data.detach().cpu().numpy().flatten())
                    grad_vec.append(p.grad.detach().cpu().numpy().flatten())
            pv = np.concatenate(param_vec)[:1024]
            gv = np.concatenate(grad_vec)[:1024]
            lh = lstm_hidden.detach().cpu().numpy().mean(axis=(0, 1))
            state_v = np.pad(lh, (0, max(0, 256 - len(lh))))[:256]

            result = info_geo.step_adaptive(pv, gv, float(lm_loss), state_v)
            refined = result["params"]
            offset = 0
            for p in model.parameters():
                if p.grad is not None:
                    n_flat = p.data.numel()
                    if offset + n_flat <= len(refined):
                        r = refined[offset:offset + n_flat].reshape(p.data.shape)
                        p.data.copy_(torch.from_numpy(r.astype(np.float32)).to(p.device))
                    offset += n_flat

        self._eh.safe_execute(_step)

    def detect_cognitive_stagnation(self) -> tuple:
        """检测认知停滞"""
        info_geo = self.get("info_geo_optimizer")
        if info_geo is None:
            return False, 0.0
        result = self._eh.safe_execute(
            lambda: info_geo.detect_cognitive_stagnation(),
            default_return=(False, 0.0))
        return result if result else (False, 0.0)
