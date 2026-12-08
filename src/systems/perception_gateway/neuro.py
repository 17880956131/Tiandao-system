"""NeuroPerception — NeuroVAE 嵌入感知网关视觉管道

将 NeuroFlow 的 NeuroVAE 变分神经编码器无缝接入感知网关 (Vision) 组件。
实现从视觉感知到神经活动表征的概率性编码，为认知矩阵提供
符合生物实际的、结构化的、能应对神经变异性的潜在表征。

管线:
  感知网关视觉输入 (image/video)
    → VisionEncoder.encode() 或 UnifiedVisionSystem.forward()
    → NeuroVAE.encode() [概率映射: μ, logσ² → zₙ]
    → 注入 认知矩阵/意识桥/希尔伯特空间
    → 激活 三线验证 (COGNITIVE_FREQUENCY 线)

哲学对齐: NeuroFlow §3.2 "概率建模神经变异性" + 认知意识矩阵
"""
import logging
import time
import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass, field
from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.base.bind.bind import BindMixin
from common.L3_0_base import track


@dataclass
class NeuroVisualState:
    mu: np.ndarray
    logvar: np.ndarray
    z_neuro: np.ndarray
    visual_embedding: Optional[np.ndarray] = None
    coherence: float = 0.5
    entropy: float = 0.5
    purity: float = 0.5
    phi_value: float = 0.0
    timestamp: float = field(default_factory=time.time)


class NeuroPerception(BaseModule, BindMixin):

    _arch_meta = {
        "name": "neuro_perception",
        "brain_region": "v2_v3_neuro",
        "brain_function": "V2/V3神经视觉层 — NeuroVAE变分神经编码",
        "role": "encoder",
        "modality": "vision",
        "trainable": False,
        "call_method": "encode_visual",
        "description": "将视觉感知映射为神经活动表征，注入认知矩阵",
    }

    def __init__(self):
        super().__init__(name="neuro_perception")
        self._vision_encoder = None
        self._unified_vision = None
        self._visual_bridge = None
        self._neuro_vae = None
        self._hilbert_bridge = None
        self._cognitive_matrix = None
        self._iit = None
        self._triple_verify = None
        self._bindings = {
            "vision_encoder": None, "unified_vision": None,
            "visual_bridge": None, "neuro_vae": None,
            "hilbert_bridge": None, "cognitive_matrix": None,
            "iit": None, "triple_verify": None,
        }
        self._last_state: Optional[NeuroVisualState] = None
        self._encoding_cache: Dict[int, NeuroVisualState] = {}
        self._cache_max = 50

    def bind_vision(self, vision_encoder=None, unified_vision=None,
                    visual_bridge=None):
        if vision_encoder is not None:
            self._vision_encoder = vision_encoder
        if unified_vision is not None:
            self._unified_vision = unified_vision
        if visual_bridge is not None:
            self._visual_bridge = visual_bridge

    def bind_neuro(self, neuro_vae):
        self._neuro_vae = neuro_vae

    def bind_cognitive(self, hilbert_bridge=None, cognitive_matrix=None, iit=None):
        if hilbert_bridge is not None:
            self._hilbert_bridge = hilbert_bridge
        if cognitive_matrix is not None:
            self._cognitive_matrix = cognitive_matrix
        if iit is not None:
            self._iit = iit

    def bind_verify(self, triple_verify):
        self._triple_verify = triple_verify

    def _track(self, method: str, e: Exception):
        track(module='NeuroPerception', method=method, e=e, heal_hint='auto_fix')

    def perceive(self, image: np.ndarray, modality: str = "rgb",
                 inject_cognitive: bool = True) -> NeuroVisualState:
        visual_emb = None

        if self._unified_vision is not None:
            vision_out = self._unified_vision.forward(image, modality=modality)
            visual_emb = vision_out.get("encoded", None)
        elif self._vision_encoder is not None:
            visual_emb = self._vision_encoder.encode(image)
        else:
            visual_emb = image.astype(np.float32).flatten()
            if visual_emb.size > 2048:
                visual_emb = visual_emb[:2048]

        visual_emb = np.asarray(visual_emb, dtype=np.float32).flatten()

        mu, logvar, z_neuro = None, None, None
        if self._neuro_vae is not None:
            try:
                import torch
                x = torch.tensor(visual_emb, dtype=torch.float32).unsqueeze(0)
                self._neuro_vae.eval()
                with torch.no_grad():
                    mu, logvar, _ = self._neuro_vae.encode(x)
                    z = self._neuro_vae.reparameterize(mu, logvar)
                mu = mu.numpy().squeeze(0)
                logvar = logvar.numpy().squeeze(0)
                z_neuro = z.numpy().squeeze(0)
            except Exception as e:
                if self._neuro_vae is not None:
                    try:
                        z_neuro = self._neuro_vae._encode_numpy(
                            visual_emb.reshape(1, -1))
                        z_neuro = z_neuro.squeeze(0)
                    except Exception:
                        z_neuro = visual_emb
                else:
                    z_neuro = visual_emb
        else:
            z_neuro = visual_emb

        coherence, entropy, purity = 0.5, 0.5, 0.5
        if self._hilbert_bridge is not None and inject_cognitive:
            try:
                hilbert_state = self._hilbert_bridge.to_cognitive_matrix()
                coherence = float(hilbert_state.get("coherence", 0.5))
                entropy = float(hilbert_state.get("entropy", 0.5))
                purity = float(hilbert_state.get("purity", 0.5))
            except Exception as e:

                self._track('get_hilbert', e)


        phi_value = 0.0
        if self._iit is not None and z_neuro is not None:
            try:
                state_matrix = z_neuro.reshape(-1, 1)
                phi_result = self._iit.compute_phi(explicit_state=state_matrix)
                phi_value = phi_result.get("phi_max", 0.0)
            except Exception as e:

                self._track('compute_phi', e)


        state = NeuroVisualState(
            mu=mu if mu is not None else np.zeros_like(z_neuro),
            logvar=logvar if logvar is not None else np.zeros_like(z_neuro),
            z_neuro=z_neuro,
            visual_embedding=visual_emb,
            coherence=coherence,
            entropy=entropy,
            purity=purity,
            phi_value=phi_value,
        )

        if self._cognitive_matrix is not None and inject_cognitive and z_neuro is not None:
            try:
                # [P444修复] 原 update_from_agent_state 调用：全库仅 IITIntegration 有该方法，
                # 且传入键 {coherence,entropy,purity} 与实现读取键 {energy,curiosity,...} 错位，
                # 数据从不落矩阵。现统一走 receive_external_feedback（矩阵已补该接口）。
                if hasattr(self._cognitive_matrix, 'receive_external_feedback'):
                    self._cognitive_matrix.receive_external_feedback(
                        "perception_gateway",
                        {"coherence": coherence, "entropy": entropy,
                         "purity": purity, "phi_value": phi_value})
                else:
                    self._track('cog_matrix_update',
                                "认知矩阵无 receive_external_feedback，感知统计未注入")
            except Exception as e:

                self._track('cog_matrix_update', e)


        if self._triple_verify is not None and z_neuro is not None:
            try:
                from common.L1_0_definitions.types.verification_types import (
                    VerificationLineType, create_verification_result, VerificationScenario)
                result = create_verification_result(
                    VerificationLineType.COGNITIVE_FREQUENCY,
                    z_neuro[:128] if len(z_neuro) > 128 else z_neuro,
                    confidence=float(np.clip(purity * coherence, 0.1, 1.0)))
                self._triple_verify.verify(
                    result, scenario=VerificationScenario.DEFAULT)
            except Exception as e:

                self._track('triple_verify', e)


        self._last_state = state
        if z_neuro is not None and hasattr(z_neuro, "detach"):
            z_neuro = z_neuro.detach().cpu().numpy()  # torch.Tensor→numpy（P687）
        cache_key = hash(z_neuro.tobytes()[:32]) if z_neuro is not None else 0
        if len(self._encoding_cache) >= self._cache_max:
            oldest = min(self._encoding_cache.keys(),
                        key=lambda k: self._encoding_cache[k].timestamp,
                        default=None)
            if oldest is not None:
                del self._encoding_cache[oldest]
        self._encoding_cache[cache_key] = state

        return state

    def perceive_batch(self, images: List[np.ndarray], modality: str = "rgb",
                       inject_cognitive: bool = False) -> List[NeuroVisualState]:
        states = []
        for img in images:
            state = self.perceive(img, modality=modality,
                                 inject_cognitive=inject_cognitive and len(states) == 0)
            states.append(state)
        return states

    @property
    def last_state(self) -> Optional[NeuroVisualState]:
        return self._last_state

    def get_state_dict(self) -> Dict[str, Any]:
        if self._last_state is None:
            return {"status": "no_perception"}
        s = self._last_state
        return {
            "z_neuro_shape": list(s.z_neuro.shape),
            "z_neuro_norm": float(np.linalg.norm(s.z_neuro)),
            "coherence": s.coherence,
            "entropy": s.entropy,
            "purity": s.purity,
            "phi_value": s.phi_value,
            "cache_size": len(self._encoding_cache),
        }


NeuroTianwang = NeuroPerception
__all__ = ["NeuroVisualState", "NeuroPerception", "NeuroTianwang"]
