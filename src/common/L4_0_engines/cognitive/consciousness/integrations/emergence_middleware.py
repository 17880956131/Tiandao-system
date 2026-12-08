r"""
涌现中间件 — 将三元涌现算法嵌入运行时循环

核心设计:
  不修改 CognitiveConsciousnessMatrix 源码。
  通过 monkey-patch 拦截 update() 调用，
  在每次感官注入后自动运行三元涌现。

拦截路径:
  orch._consciousness.update(sensory)  ← 所有感知通道的注入点
      │
      ▼
  _original_update(sensory)           ← 原始矩阵更新
      │
      ▼
  temporal.forward(sensory)           ← 时间累积: 10帧 → 意识流
      │
      ▼
  self_ref.forward(flow)              ← 自指涉: 闭环调制
      │
      ▼
  attractor.forward(cons)             ← 吸引子: 混沌动力学
      │
      ▼
  注回 hilbert_metrics + energy       ← 反馈到矩阵, 影响意识信号读取

读取路径 (ConsciousnessLoop 每2秒):
  get_consciousness_signal() → energy/entropy/attention
  → 这里返回的 energy 已包含 triad 注回的值

用法:
  from common.L5_0_core.consciousness_emergence_middleware import EmergenceMiddleware
  mw = EmergenceMiddleware()
  mw.load_or_init()
  mw.wrap_consciousness_matrix(orch._consciousness)
  # 此后所有 orch._consciousness.update() 都会自动运行三元涌现
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule

import torch, numpy as np, os, logging
from typing import Any, Dict, Optional

from common.L4_0_engines.cognitive.consciousness.variants.emergence import (
    TemporalAccumulator, SelfReferentialLoop, AttractorDynamics,
)
from common.L1_0_definitions.brand import get_logger

_logger = get_logger("emergence_mw")


class EmergenceMiddleware(BaseModule):
    """
    运行时涌现中间件。

    训练: distill时权重更新 (分离的 batch training)
    推理: 在线推理 — 每次 update() 都 forward triad (不backward)
    """

    def __init__(self, ckpt_dir: str = path_canon.canonicalize("data/checkpoints/ensemble/emergence")):
        self.ckpt_dir = ckpt_dir
        self._enabled = True
        self._step_count = 0

        self.temporal = TemporalAccumulator(
            sensory_dim=128, hidden_dim=256, time_steps=10, num_layers=2)
        self.self_ref = SelfReferentialLoop(
            sensory_dim=128, cons_dim=128, hidden_dim=256)
        self.attractor = AttractorDynamics(
            state_dim=128, num_attractors=4, hidden_dim=256)

        self._wrapped_matrix: Any = None
        self._original_update: Any = None
        self._has_ckpt = False

    # ── 加载/保存 ──

    def load_or_init(self) -> bool:
        try:
            self.temporal.load_state_dict(torch.load(
                os.path.join(self.ckpt_dir, "temporal_accumulator.pt"),
                map_location="cpu", weights_only=False))
            self.self_ref.load_state_dict(torch.load(
                os.path.join(self.ckpt_dir, "self_referential_loop.pt"),
                map_location="cpu", weights_only=False))
            self.attractor.load_state_dict(torch.load(
                os.path.join(self.ckpt_dir, "attractor_dynamics.pt"),
                map_location="cpu", weights_only=False))
            self._has_ckpt = True
            _logger.info("[涌现中件] 权重加载: %s", self.ckpt_dir)
            return True
        except Exception as e:
            _logger.info("[涌现中件] 首次启动, 使用随机权重: %s", e)
            self._has_ckpt = False
            return False

    def save(self):
        os.makedirs(self.ckpt_dir, exist_ok=True)
        torch.save(self.temporal.state_dict(),
                   os.path.join(self.ckpt_dir, "temporal_accumulator.pt"))
        torch.save(self.self_ref.state_dict(),
                   os.path.join(self.ckpt_dir, "self_referential_loop.pt"))
        torch.save(self.attractor.state_dict(),
                   os.path.join(self.ckpt_dir, "attractor_dynamics.pt"))

    # ── 核心: 拦截 update() ──

    def wrap_consciousness_matrix(self, matrix) -> bool:
        """Monkey-patch 拦截 matrix.update(), 注入三元涌现"""
        if not hasattr(matrix, 'update'):
            _logger.warning("[涌现中件] 矩阵无 update() 方法, 跳过拦截")
            return False

        self._wrapped_matrix = matrix
        self._original_update = matrix.update
        middleware = self

        def intercepted_update(sensory_input, attention=None,
                               residual=False, residual_weight=0.2, **kwargs):
            middleware._step_count += 1

            # 1. 原始矩阵更新
            try:
                middleware._original_update(
                    sensory_input, attention=attention,
                    residual=residual, residual_weight=residual_weight, **kwargs)
            except Exception as e:
                _logger.warning("intercepted_update 执行失败: %s", e)

            # 2. 每步运行三元涌现
            if middleware._enabled and middleware._step_count % 1 == 0:
                try:
                    middleware._emergence_step(sensory_input)
                except Exception as e:
                    _logger.warning("intercepted_update 执行失败: %s", e)

        matrix.update = intercepted_update

        # 同时添加方法供外部显式调用
        if not hasattr(matrix, 'emergence_step'):
            matrix.emergence_step = self._emergence_step
        if not hasattr(matrix, 'get_emergence_status'):
            matrix.get_emergence_status = self.get_status

        _logger.info("[涌现中件] 已拦截 %s.update() — 三元涌现实时注入", type(matrix).__name__)
        return True

    def unwrap(self):
        if self._wrapped_matrix and self._original_update:
            self._wrapped_matrix.update = self._original_update
            _logger.info("[涌现中件] 已解除拦截")

    # ── 三元涌现单步 (在线推理, 无梯度) ──

    def _emergence_step(self, sensory: np.ndarray):
        with torch.no_grad():
            self.temporal.eval()
            self.self_ref.eval()
            self.attractor.eval()

            s = torch.tensor(
                np.array(sensory[:128], dtype=np.float32).flatten()
            ).unsqueeze(0)

            # 时间累积: 维持内部帧缓冲
            temp_out = self.temporal.forward(s)

            # 自指涉: 意识流 → 闭环调制
            flow = temp_out["flow"]
            ref_out = self.self_ref.forward(flow)

            # 吸引子: 意识状态 → 混沌吸引子
            cons = self.self_ref.get_current_consciousness()
            if cons is not None:
                att_out = self.attractor.forward(cons, noise_enabled=True)

        # 注回矩阵: 更新希尔伯特指标 + 意识能量
        m = self._wrapped_matrix
        if m is not None:
            try:
                novelty = float(temp_out["novelty"].item())

                lyap = self.attractor.get_lyapunov_estimate()

                # Hilbert 指标从 triad 注入
                coh = max(0.0, min(1.0, float(
                    ref_out.get("consciousness_state", s).mean().item() * 0.5 + 0.5)))
                ent = max(0.0, min(1.0, float(temp_out["novelty"].item())))
                pur = max(0.0, min(1.0, float(
                    ref_out.get("attention_gate", s).mean().item())))

                if hasattr(m, '_hilbert_coherence'):
                    m._hilbert_coherence = m._hilbert_coherence * 0.7 + max(0, min(1, (coh + 1) / 2)) * 0.3
                if hasattr(m, '_hilbert_entropy'):
                    m._hilbert_entropy = m._hilbert_entropy * 0.7 + max(0, min(1, ent)) * 0.3
                if hasattr(m, '_hilbert_purity'):
                    m._hilbert_purity = m._hilbert_purity * 0.7 + max(0, min(1, pur)) * 0.3
                if hasattr(m, 'consciousness_energy'):
                    m.consciousness_energy = m.consciousness_energy * 0.5 + novelty * 0.5

            except Exception as e:
                _logger.warning("_emergence_step 执行失败: %s", e)

    # ── 在 ConsciousnessLoop 中显式调用的 step ──

    def loop_step(self) -> Dict[str, float]:
        """
        ConsciousnessLoop 每周期显式调用。
        返回 {energy, novelty, coherence, entropy, lyapunov}
        """
        with torch.no_grad():
            lyap = self.attractor.get_lyapunov_estimate()
            cons = self.self_ref.get_current_consciousness()

            if cons is not None:
                energy = float(cons.norm().item()) / np.sqrt(128)
            else:
                energy = 0.5

        return {
            "energy": round(max(0.0, min(1.0, energy)), 4),
            "coherence": round(max(0.0, min(1.0, getattr(
                self._wrapped_matrix, '_hilbert_coherence', 0.5))), 4),
            "entropy": round(max(0.0, min(1.0, getattr(
                self._wrapped_matrix, '_hilbert_entropy', 0.3))), 4),
            "lyapunov": round(lyap, 4),
            "steps": self._step_count,
        }

    def get_status(self) -> Dict:
        return {
            "enabled": self._enabled,
            "has_checkpoint": self._has_ckpt,
            "steps": self._step_count,
            "wrapped": self._wrapped_matrix is not None,
            "params": {
                "temporal": sum(p.numel() for p in self.temporal.parameters()),
                "self_reference": sum(p.numel() for p in self.self_ref.parameters()),
                "attractor": sum(p.numel() for p in self.attractor.parameters()),
            }
        }

    def enable(self): self._enabled = True
    def disable(self): self._enabled = False
    def is_enabled(self) -> bool: return self._enabled

