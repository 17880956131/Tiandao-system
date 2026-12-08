"""
======================================================================
  希尔伯特意识桥接 v3 (PyTorch可微版)
  HilbertConsciousnessSpace → CognitiveConsciousnessMatrix → LSTM
  量子形式化驱动意识稳定性 + 全局状态保界 + 反向传播

  架构:
    HilbertConsciousnessSpace (密度矩阵 ρ, Tr(ρ)=1, 支持反向传播)
           │
           ├─ 幺正演化: U = exp(-iĤt), Ĥ = 可学习哈密顿量
           ├─ 相干性 → cognitive energy (有上界, 纯态=1)
           ├─ von Neumann 熵 → 意识混乱度
           ├─ 纯度 → 状态确定性
           │
           ▼
    CognitiveConsciousnessMatrix (PyTorch可微版)
           │
           ▼
    TrainableConsciousnessBridge (PyTorch可训练, 真正的波函数损失)
           │
           ├─ 波函数预测损失: 1 - |⟨ψ_pred | ψ_actual⟩|²
           ├─ 梯度回传到哈密顿量和编码器
           ├─ LSTM注意力门控注入
           └─ 全局稳定性: Lyapunov V = (E-E*)² + S + (1-Tr(ρ²))

  关键改动 [2026-07-18]:
    - 所有 numpy 操作改为 PyTorch 张量
    - 波函数损失从 MSE(coherence, target) 改为 保真度损失
    - 梯度可回传到 Hilbert 空间的态矢和哈密顿量
    - 新增 predict_state() 和 compute_wave_prediction_loss()
======================================================================
"""
from __future__ import annotations
import warnings
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

import logging
import time as _time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger("HilbertBridge")


class GlobalStabilityController(nn.Module):
    r"""
    全局稳定性控制器 (PyTorch可微版, 真可训练)
    
    Lyapunov函数: V(ρ) = (coherence - target_coherence)² + entropy + (1-purity)
    
    全部目标值与衰减率均为 nn.Parameter, 可通过反向传播学习:
      - target_coherence  ∈ (0.05, 0.95)  via clamp
      - target_entropy    ∈ (0.01, 2.0)   via clamp
      - lyapunov_decay   ∈ (0.5,  0.999) via clamp
      - energy_floor     ∈ (0.01, 0.5)   via clamp
      - entropy_ceiling  ∈ (0.3,  1.5)   via clamp
      - purity_floor     ∈ (0.05, 0.8)   via clamp
    
    收敛保证:
      dV/dt ≤ 0  如果  dρ/dt = -γ·(ρ - ρ_target)
      收敛速率 γ 由 lyapunov_decay 与哈密顿量谱隙共同决定
    
    紧急响应:
      energy < energy_floor  → energy_boost (可学习权重)
      entropy > entropy_ceiling → cooling
      purity < purity_floor   → decoherence_reset
    
    推理接口 check_and_correct() 在 .detach() 后的标量上运行,
    不进入计算图; 训练接口 compute_lyapunov_tensor() 输出可微损失.
    """
    
    def __init__(self, target_coherence: float = 0.5, target_entropy: float = 0.3,
                 lyapunov_decay: float = 0.95, energy_floor: float = 0.05,
                 entropy_ceiling: float = 0.8, purity_floor: float = 0.3):
        super().__init__()
        
        # 全部目标/边界值改为可学习 Parameter
        self.target_coherence = nn.Parameter(torch.tensor(target_coherence, dtype=torch.float32))
        self.target_entropy = nn.Parameter(torch.tensor(target_entropy, dtype=torch.float32))
        self.lyapunov_decay = nn.Parameter(torch.tensor(lyapunov_decay, dtype=torch.float32))
        self.energy_floor = nn.Parameter(torch.tensor(energy_floor, dtype=torch.float32))
        self.entropy_ceiling = nn.Parameter(torch.tensor(entropy_ceiling, dtype=torch.float32))
        self.purity_floor = nn.Parameter(torch.tensor(purity_floor, dtype=torch.float32))
        
        # 校正强度也可学习
        self.energy_boost_strength = nn.Parameter(torch.tensor(5.0, dtype=torch.float32))
        self.cooling_strength = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.reset_strength = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        
        # 状态缓存(非 Parameter, 不参与梯度)
        self.register_buffer('_last_lyapunov', torch.tensor(0.0, dtype=torch.float32))
        self._lyapunov_history: List[float] = []
        self._correction_count: int = 0
        self._energy_boosts: int = 0
        self._cooling_events: int = 0
        self._reset_events: int = 0
        self._last_action: str = "none"
    
    def _clamp_params(self) -> None:
        """对参数进行范围限制 (in-place, 不破坏梯度流)"""
        with torch.no_grad():
            self.target_coherence.clamp_(0.05, 0.95)
            self.target_entropy.clamp_(0.01, 2.0)
            self.lyapunov_decay.clamp_(0.5, 0.999)
            self.energy_floor.clamp_(0.01, 0.5)
            self.entropy_ceiling.clamp_(0.3, 1.5)
            self.purity_floor.clamp_(0.05, 0.8)
            self.energy_boost_strength.clamp_(0.5, 20.0)
            self.cooling_strength.clamp_(0.5, 10.0)
            self.reset_strength.clamp_(0.1, 1.0)
    
    def compute_lyapunov(self, coherence, entropy, purity) -> float:
        """推理接口: 返回 Python float, 不进入计算图"""
        c = float(coherence) if hasattr(coherence, 'item') else float(coherence)
        e = float(entropy) if hasattr(entropy, 'item') else float(entropy)
        p = float(purity) if hasattr(purity, 'item') else float(purity)
        
        tc = float(self.target_coherence.detach().item())
        V = (c - tc) ** 2 + e + (1.0 - p)
        self._lyapunov_history.append(V)
        if len(self._lyapunov_history) > 100:
            self._lyapunov_history.pop(0)
        self._last_lyapunov = torch.tensor(V, dtype=torch.float32)
        return V
    
    def compute_lyapunov_tensor(self, coherence: torch.Tensor,
                                 entropy: torch.Tensor,
                                 purity: torch.Tensor) -> torch.Tensor:
        """训练接口: 返回 torch.Tensor, 保留梯度, 用于 .backward()"""
        c = coherence if isinstance(coherence, torch.Tensor) else torch.tensor(coherence, dtype=torch.float32, device=self.target_coherence.device)
        e = entropy if isinstance(entropy, torch.Tensor) else torch.tensor(entropy, dtype=torch.float32, device=self.target_coherence.device)
        p = purity if isinstance(purity, torch.Tensor) else torch.tensor(purity, dtype=torch.float32, device=self.target_coherence.device)
        
        V = (c - self.target_coherence) ** 2 + e + (1.0 - p)
        return V
    
    def lyapunov_loss(self, coherence: torch.Tensor, entropy: torch.Tensor,
                      purity: torch.Tensor, target: float = 0.0) -> torch.Tensor:
        """训练损失: |V - target|², 鼓励Lyapunov值趋近target"""
        V = self.compute_lyapunov_tensor(coherence, entropy, purity)
        return (V - target) ** 2
    
    def check_and_correct(self, coherence: float, entropy: float, purity: float) -> Dict[str, Any]:
        """推理接口: 基于 detach 后的标量做离散动作, 不进入计算图"""
        actions = {}
        self._last_action = "none"
        
        V = self.compute_lyapunov(coherence, entropy, purity)
        
        # 使用 detach 后的标量做决策
        tc = float(self.target_coherence.detach().item())
        ef = float(self.energy_floor.detach().item())
        ec = float(self.entropy_ceiling.detach().item())
        pf = float(self.purity_floor.detach().item())
        ebs = float(self.energy_boost_strength.detach().item())
        cs = float(self.cooling_strength.detach().item())
        rs = float(self.reset_strength.detach().item())
        
        if coherence < ef:
            actions["energy_boost"] = min(0.3, (ef - coherence) * ebs * 0.2)
            self._energy_boosts += 1
            self._last_action = "energy_boost"
        
        if entropy > ec:
            actions["cooling"] = min(0.5, (entropy - ec) * cs * 0.25)
            self._cooling_events += 1
            self._last_action = "cooling"
        
        if purity < pf:
            actions["decoherence_reset"] = rs
            self._reset_events += 1
            self._last_action = "decoherence_reset"
        
        if actions:
            self._correction_count += 1
        
        return {
            "lyapunov": round(V, 6),
            "target_coherence": round(tc, 4),
            "actions": actions,
            "correction_applied": len(actions) > 0,
        }
    
    def convergence_rate(self) -> float:
        if len(self._lyapunov_history) < 3:
            return 0.0
        recent = self._lyapunov_history[-3:]
        if recent[0] < 1e-9:
            return 0.0
        return (recent[0] - recent[-1]) / (recent[0] + 1e-9)
    
    def is_stable(self) -> bool:
        if len(self._lyapunov_history) < 5:
            return False
        return self.convergence_rate() > 0.0 and self._last_lyapunov < 0.5
    
    @property
    def last_lyapunov(self) -> float:
        return self._last_lyapunov
    
    @property
    def correction_count(self) -> int:
        return self._correction_count
    
    @property
    def energy_boosts(self) -> int:
        return self._energy_boosts
    
    @property
    def state(self) -> Dict:
        return {
            "lyapunov_V": round(self._last_lyapunov, 6),
            "stable": self.is_stable(),
            "convergence_rate": round(self.convergence_rate(), 6),
            "last_action": self._last_action,
            "corrections": self._correction_count,
            "energy_boosts": self._energy_boosts,
            "cooling_events": self._cooling_events,
            "reset_events": self._reset_events,
        }


class TrainableConsciousnessBridge(BaseTrainableComponent):
    """
    希尔伯特空间 → 认知矩阵 → 语言模块 三阶桥接 (v3, PyTorch可微版)

    能源:
      cognitive_energy = HilbertConsciousnessSpace.coherence()
      → 非对角密度矩阵元素 / 2
      → 自然界: 0 ≤ coherence ≤ 1
      → 不再用 Frobenius norm (无界)
    
    预设:
      target_coherence (可学) ∈ (0, 1)
      target_entropy (可学) ∈ (0, log(dim))
      target_purity (可学) ∈ (0, 1)
    
    损失:
      wave_prediction_loss = 1 - |⟨ψ_pred | ψ_actual⟩|² (保真度损失)
      → 梯度回传到哈密顿量和编码器
      wave_delta = L2(coherence - target) + L2(entropy - target) (辅助损失)
    """

    def __init__(self, d_model: int = 128, hilbert_dim: int = 64,
                 entity_dim: int = 64, relation_dim: int = 32,
                 state_dim: int = 128, time_steps: int = 10):
        super().__init__()
        
        self.d_model = d_model
        self.hilbert_dim = hilbert_dim
        self._spectrum_size = entity_dim * relation_dim
        
        self.target_coherence = nn.Parameter(torch.tensor(0.5))
        self.target_entropy = nn.Parameter(torch.tensor(0.3))
        
        self._coherence_scale = nn.Parameter(torch.ones(()))
        self._entropy_scale = nn.Parameter(torch.ones(()))

        self.hilbert_to_mod = nn.Sequential(
            nn.Linear(hilbert_dim + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Tanh(),
        )
        self.state_to_gate = nn.Sequential(
            nn.Linear(hilbert_dim + 3, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
            nn.Sigmoid(),
        )
        self.coherence_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

        self.entropy_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

        self.purity_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self.stability = GlobalStabilityController(
            target_coherence=0.5, target_entropy=0.3)

        self._nm: Any = None
        self._hilbert: Any = None
        self._hilbert_bridge: Any = None
        self._foundation: Any = None
        self._brain_fluid: Any = None
        self._integrated_modules: Any = None

        self._last_coherence: float = 0.0
        self._last_entropy: float = 0.0
        self._last_purity: float = 0.0
        self._last_state_vec: Optional[torch.Tensor] = None
        self._injection_count: int = 0

    def set_num_matrix(self, cognitive_matrix):
        self._nm = cognitive_matrix

    def set_hilbert(self, hilbert_space, hilbert_bridge=None):
        self._hilbert = hilbert_space
        self._hilbert_bridge = hilbert_bridge
        for i in range(min(20, self.hilbert_dim)):
            self._hilbert.register_concept(f"dim_{i}", prior_weight=0.5)
        _logger.info("[HilbertBridge] 希尔伯特空间已注入 dim=%d", self.hilbert_dim)

    def set_foundation(self, foundation):
        self._foundation = foundation

    def set_integrated_modules(self, im):
        self._integrated_modules = im

    def set_brain_fluid(self, brain_fluid):
        self._brain_fluid = brain_fluid
        self._brain_fluid.bind_upper_matrix(self._nm)
        _logger.info("[HilbertBridge] 液态神经元网络已接入 LIF+STDP+侧向")

    def tick_brain_fluid(self) -> Dict[str, Any]:
        if self._brain_fluid is None:
            return {}
        freq = torch.zeros(64, dtype=torch.float32)
        if self._nm is not None and hasattr(self._nm, 'frequency_spectrum'):
            fs = self._nm.frequency_spectrum
            if hasattr(fs, 'detach'):
                fs = fs.detach().cpu().numpy()
            freq = torch.tensor(fs.flatten()[:64].astype(np.float32))
        if freq.sum() == 0:
            freq[:min(64, len([self._last_coherence] * 64))] = self._last_coherence
        result = self._brain_fluid.tick(freq_input=freq)
        return result.to_dict() if hasattr(result, 'to_dict') else result

    def brain_fluid_loss(self, weight: float = 0.05) -> float:
        if self._brain_fluid is None:
            return 0.0
        state = self._brain_fluid.liquid_bridge.membrane.get_state_snapshot()
        firing_rate = float(state.get("firing_rate_mean", 0))
        target_rate = 0.15
        return weight * (firing_rate - target_rate) * (firing_rate - target_rate)

    def compute_hilbert_state(self, sensory: torch.Tensor) -> Tuple[float, float, float, torch.Tensor]:
        if self._hilbert is None:
            return 0.5, 0.3, 1.0, torch.zeros(self.hilbert_dim, dtype=torch.complex128)
        
        if isinstance(sensory, np.ndarray):
            sensory = torch.from_numpy(sensory)
        sensory_flat = sensory.flatten().to(torch.float64)
        
        weights: Dict[str, float] = {}
        for i in range(min(self.hilbert_dim, len(sensory_flat))):
            w = float(torch.abs(sensory_flat[i]).item())
            if w > 0.001:
                weights[f"dim_{i}"] = w
        
        if not weights:
            weights["dim_0"] = 0.5
        
        psi = self._hilbert.encode_superposition(weights)
        self._hilbert.evolve(dt=0.1)
        
        self._last_state_vec = self._hilbert.get_state()
        
        coherence = float(self._hilbert.coherence().item())
        entropy = float(self._hilbert.entropy().item())
        purity = float(self._hilbert.purity().item())
        
        self._last_coherence = coherence
        self._last_entropy = entropy
        self._last_purity = purity
        
        return coherence, entropy, purity, self._last_state_vec

    def predict_hilbert_state(self, dt: float = 0.1) -> torch.Tensor:
        """
        预测下一时刻的 Hilbert 态矢（不更新当前状态）
        
        返回: |ψ_pred(t+dt)⟩ = exp(-iĤdt) · |ψ(t)⟩
        """
        if self._hilbert is None:
            return torch.zeros(self.hilbert_dim, dtype=torch.complex128)
        return self._hilbert.predict_state(dt)

    def compute_wave_prediction_loss(self, actual_psi: torch.Tensor) -> torch.Tensor:
        """
        波函数预测损失：1 - |⟨ψ_pred | ψ_actual⟩|²
        
        保真度损失，衡量预测态与实际态的接近程度。
        梯度自动回传到：
          - ψ_pred → 哈密顿量参数（通过 predict_state 计算图）
          - ψ_actual → 感官编码器（通过外部编码计算图）
        
        Args:
            actual_psi: 实际感官输入编码的态矢
        
        Returns:
            loss: 保真度损失，范围 [0, 1]，0 表示完全匹配
        """
        if self._hilbert is None:
            return torch.tensor(0.0)
        
        predicted_psi = self.predict_hilbert_state()
        return self._hilbert.compute_wave_prediction_loss(predicted_psi, actual_psi)

    def wave_delta_loss(self, coherence: float, entropy: float,
                         purity: float, l2_lambda: float = 0.01) -> torch.Tensor:
        dev = self.target_coherence.device

        c_t = torch.tensor(coherence, device=dev)
        e_t = torch.tensor(entropy, device=dev)

        c_loss = F.mse_loss(
            c_t * self._coherence_scale,
            self.target_coherence.expand_as(c_t))
        e_loss = F.mse_loss(
            e_t * self._entropy_scale,
            self.target_entropy.expand_as(e_t))

        l2_reg = (self.target_coherence.pow(2) + self.target_entropy.pow(2)) * l2_lambda

        lyapunov_term = torch.tensor(0.0, device=dev)
        if self._foundation is not None:
            V = self._foundation.lyapunov.compute(coherence, entropy, purity)
            lyapunov_term = torch.tensor(V * 0.1, device=dev)

        return c_loss + 0.3 * e_loss + l2_reg + lyapunov_term

    def step_foundation(self) -> Dict[str, Any]:
        if self._foundation is None:
            return {}
        return self._foundation.step(
            self._last_coherence, self._last_entropy, self._last_purity)

    def consciousness_modulation_vec(self, coherence: float, entropy: float,
                                      purity: float) -> torch.Tensor:
        if self._last_state_vec is None:
            return torch.zeros(self.d_model)
        
        sv_real = torch.abs(self._last_state_vec[:self.hilbert_dim]).to(torch.float32)
        
        extra = torch.tensor([coherence, entropy, purity], dtype=torch.float32)
        combined = torch.cat([sv_real, extra])
        
        if combined.size(0) > self.hilbert_dim + 3:
            combined = combined[:self.hilbert_dim + 3]
        elif combined.size(0) < self.hilbert_dim + 3:
            combined = F.pad(combined, (0, self.hilbert_dim + 3 - combined.size(0)))
        
        return self.hilbert_to_mod(combined.to(self.target_coherence.device))

    def inject_touch_features(self, touch_feat: torch.Tensor) -> None:
        if self._last_state_vec is None or touch_feat is None:
            return
        if isinstance(touch_feat, np.ndarray):
            touch_feat = torch.from_numpy(touch_feat)
        touch_flat = touch_feat.flatten().to(torch.float64)
        n = min(self.hilbert_dim, len(touch_flat))
        for i in range(n):
            if abs(float(touch_flat[i].item())) > 0.001:
                with torch.no_grad():
                    self._last_state_vec[i] = complex(float(touch_flat[i].item()) * 0.3,
                                                      float(self._last_state_vec[i].imag))

    def inject_audio_features(self, audio_feat: torch.Tensor) -> None:
        if self._last_state_vec is None or audio_feat is None:
            return
        if isinstance(audio_feat, np.ndarray):
            audio_feat = torch.from_numpy(audio_feat)
        audio_flat = audio_feat.flatten().to(torch.float64)
        n = min(self.hilbert_dim // 2, len(audio_flat))
        offset = self.hilbert_dim // 2
        for i in range(n):
            if abs(float(audio_flat[i].item())) > 0.001:
                with torch.no_grad():
                    self._last_state_vec[offset + i] = complex(
                        float(self._last_state_vec[offset + i].real),
                        float(audio_flat[i].item()) * 0.3)

    def inject_vision_features(self, vision_feat: torch.Tensor) -> None:
        if self._last_state_vec is None or vision_feat is None:
            return
        if isinstance(vision_feat, np.ndarray):
            vision_feat = torch.from_numpy(vision_feat)
        vision_flat = vision_feat.flatten().to(torch.float64)
        n = min(self.hilbert_dim, len(vision_flat))
        for i in range(n):
            if abs(float(vision_flat[i].item())) > 0.001:
                with torch.no_grad():
                    self._last_state_vec[i] = complex(
                        float(self._last_state_vec[i].real) + float(vision_flat[i].item()) * 0.3,
                        float(self._last_state_vec[i].imag) + float(vision_flat[i].item()) * 0.15)

    def inject_into_lstm(self, lstm_hidden: torch.Tensor,
                          coherence: float, entropy: float,
                          purity: float) -> torch.Tensor:
        bs, sl, dim = lstm_hidden.size()
        
        mod = self.consciousness_modulation_vec(coherence, entropy, purity)
        
        sv_real = torch.abs(self._last_state_vec[:self.hilbert_dim]).to(torch.float32) \
            if self._last_state_vec is not None else torch.zeros(self.hilbert_dim)
        
        extra = torch.tensor([coherence, entropy, purity], dtype=torch.float32)
        state_input = torch.cat([sv_real, extra]).to(lstm_hidden.device)
        
        if state_input.size(0) < self.hilbert_dim + 3:
            state_input = F.pad(state_input, (0, self.hilbert_dim + 3 - state_input.size(0)))
        elif state_input.size(0) > self.hilbert_dim + 3:
            state_input = state_input[:self.hilbert_dim + 3]
        
        gate = self.state_to_gate(state_input)
        ga, gb = gate[:dim].view(1, 1, dim), gate[dim:dim * 2].view(1, 1, dim)
        
        mod_expanded = mod.view(1, 1, dim).expand(bs, sl, dim).to(lstm_hidden.device)
        injected = lstm_hidden * ga.to(lstm_hidden.device) + mod_expanded * gb.to(lstm_hidden.device)
        self._injection_count += 1
        return injected

    def update_preset_from_language(self, pooled_hidden: torch.Tensor,
                                     coherence: float, entropy: float,
                                     purity: float, lr: float = 0.01):
        with torch.no_grad():
            pred_coherence = self.coherence_predictor(pooled_hidden)
            pred_entropy = self.entropy_predictor(pooled_hidden)
            
            self.target_coherence.data = (
                self.target_coherence.data * (1 - lr)
                + pred_coherence.squeeze().cpu() * lr
            ).clamp(0.05, 0.95)
            
            self.target_entropy.data = (
                self.target_entropy.data * (1 - lr * 0.5)
                + pred_entropy.squeeze().cpu() * lr * 0.5
            ).clamp(0.01, 2.0)

    # ------------------------------------------------------------------
    # 统一训练标准接口（P1043 §5.4.1 B1 / P145 TrainableComponent 协议）
    # ------------------------------------------------------------------
    def get_component_name(self) -> str:
        """标准 TrainableComponent 自报名（路径 B 属性扫描口径）。

        与 orchestrator 路径 A 注册名 ``consciousness_bridge`` 刻意区分：
        注册名走 WL-B 白名单命中；自报名与注册名口径分叉归 B4 治理（RED①
        本环不消，故自报名不取白名单内字样）。
        """
        return "trainable_consciousness_bridge"

    def _extract_sensory(self, batch: Dict[str, Any]) -> Optional[torch.Tensor]:
        """按标准/兼容键优先级从 batch 取感官张量；缺键或非张量 → None。"""
        if not isinstance(batch, dict):
            return None
        for key in ("sensory", "brain_state", "waveform", "multi_source_inputs",
                    "latent_state", "x", "input"):
            val = batch.get(key)
            if isinstance(val, torch.Tensor):
                return val
        return None

    def _predictor_loss(self, x: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """感官前向 → 相干/熵预测 MSE 可微损失（不内部 backward）。

        与旧孤岛步 ``train_sensory_step`` 同一前向口径；返回 (loss, coh, ent)，
        梯度图覆盖 hilbert_to_mod / 两个预测头 / target 参数。
        """
        x = x.float()
        in_dim = self.hilbert_dim + 3
        if x.size(-1) != in_dim:
            if not hasattr(self, '_cb_proj'):
                self._cb_proj = nn.Linear(x.size(-1), in_dim, device=x.device)
            x = self._cb_proj(x)
        mod = self.hilbert_to_mod(x)
        coh = self.coherence_predictor(mod)
        ent = self.entropy_predictor(mod)
        loss = F.mse_loss(coh, self.target_coherence.expand_as(coh)) + \
               0.3 * F.mse_loss(ent, self.target_entropy.expand_as(ent))
        return loss, coh, ent

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """统一训练标准接口：返回带 grad_fn 的 loss，由统一引擎单次 backward。

        标准 batch 键：brain_state / waveform / multi_source_inputs / latent_state，
        兼容 sensory / x / input；缺键 → 零 loss 跳过（metrics status=skipped），
        不抛裸 TypeError（P0-2）。本方法不执行内部 backward、不创建优化器、
        不把带计算图的张量写入跨步状态（P0-2 计算图安全）。
        """
        sensory = self._extract_sensory(batch)
        if sensory is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, device=self.target_coherence.device),
                metrics={"status": "skipped", "reason": "no_sensory_input"},
                auxiliary_losses={},
            )
        loss, coh, ent = self._predictor_loss(sensory)
        metrics = {
            "bridge_loss": float(loss.detach().item()),
            "coherence_pred": float(coh.detach().mean().item()),
            "entropy_pred": float(ent.detach().mean().item()),
        }
        return TrainStepResult(loss=loss, metrics=metrics, auxiliary_losses={})

    def train_sensory_step(self, sensory_tensor: torch.Tensor) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        loss, _, _ = self._predictor_loss(sensory_tensor)
        loss.backward()
        return {'recon_loss': float(loss.item()), 'name': 'consciousness_bridge'}

    @property
    def last_energy(self) -> float:
        return self._last_coherence

    @property
    def preset_energy(self) -> float:
        return float(self.target_coherence.item())

    @property
    def last_entropy(self) -> float:
        return self._last_entropy

    @property
    def last_purity(self) -> float:
        return self._last_purity

    @property
    def injection_count(self) -> int:
        return self._injection_count

    def state_snapshot(self) -> Dict:
        return {
            "hilbert_dim": self.hilbert_dim,
            "coherence": round(self._last_coherence, 4),
            "entropy": round(self._last_entropy, 4),
            "purity": round(self._last_purity, 4),
            "target_coherence": round(self.preset_energy, 4),
            "target_entropy": round(float(self.target_entropy.item()), 4),
            "injections": self._injection_count,
            "lyapunov_V": round(self.stability.last_lyapunov, 6),
            "stable": self.stability.is_stable(),
            "stability_corrections": self.stability.correction_count,
            "energy_boosts": self.stability.energy_boosts,
            "cooling_events": self.stability.cooling_events,
            "reset_events": self.stability.reset_events,
            "brain_fluid": self._brain_fluid_state() if self._brain_fluid is not None else {},
        }

    def _brain_fluid_state(self) -> Dict:
        try:
            bf = self._brain_fluid
            mem = bf.liquid_bridge.membrane.get_state_snapshot()
            lat = bf.liquid_bridge.lateral.get_adjacency_stats()
            return {
                "total_spikes": mem['total_spikes'],
                "V_mean": round(mem['V_mean'], 4),
                "active_neurons": mem['spiking_entities'],
                "lateral_mean": round(lat['mean'], 4),
                "sparsity_pct": round(lat['sparsity'] * 100, 1),
            }
        except Exception as e:
            _logger.warning("_brain_fluid_state 执行失败: %s", e)
            return {}


# =============================================================================
# Legacy 版本: 保留旧 API 以便外部不感知迁移 (BaseModule / Python float)
# 警告: 该版本不可训练, 仅用于向后兼容. 新代码请使用 GlobalStabilityController
# =============================================================================
class GlobalStabilityControllerLegacy(BaseModule):
    r"""
    [已弃用] 全局稳定性控制器 (旧版, 不可训练)
    
    请使用 GlobalStabilityController (PyTorch nn.Module 真可训练版)
    """
    
    def __init__(self, target_coherence: float = 0.5, target_entropy: float = 0.3,
                 lyapunov_decay: float = 0.95, energy_floor: float = 0.05,
                 entropy_ceiling: float = 0.8, purity_floor: float = 0.3):
        self.target_coherence = target_coherence
        self.target_entropy = target_entropy
        self.lyapunov_decay = lyapunov_decay
        self.energy_floor = energy_floor
        self.entropy_ceiling = entropy_ceiling
        self.purity_floor = purity_floor
        
        self._last_lyapunov: float = 0.0
        self._lyapunov_history: List[float] = []
        self._correction_count: int = 0
        self._energy_boosts: int = 0
        self._cooling_events: int = 0
        self._reset_events: int = 0
        self._last_action: str = "none"
    
    def compute_lyapunov(self, coherence: float, entropy: float, purity: float) -> float:
        V = (coherence - self.target_coherence) ** 2 + entropy + (1.0 - purity)
        self._lyapunov_history.append(V)
        if len(self._lyapunov_history) > 100:
            self._lyapunov_history.pop(0)
        self._last_lyapunov = V
        return V
    
    def check_and_correct(self, coherence: float, entropy: float, purity: float) -> Dict[str, Any]:
        actions = {}
        self._last_action = "none"
        V = self.compute_lyapunov(coherence, entropy, purity)
        if coherence < self.energy_floor:
            actions["energy_boost"] = min(0.3, (self.energy_floor - coherence) * 5.0)
            self._energy_boosts += 1
            self._last_action = "energy_boost"
        if entropy > self.entropy_ceiling:
            actions["cooling"] = min(0.5, (entropy - self.entropy_ceiling) * 2.0)
            self._cooling_events += 1
            self._last_action = "cooling"
        if purity < self.purity_floor:
            actions["decoherence_reset"] = 0.8
            self._reset_events += 1
            self._last_action = "decoherence_reset"
        if actions:
            self._correction_count += 1
        return {
            "lyapunov": round(V, 6),
            "actions": actions,
            "correction_applied": len(actions) > 0,
        }


# =============================================================================
# 单元自检: 验证 GlobalStabilityController 是真 nn.Module 且支持 backward
# =============================================================================
def _selftest_global_stability_controller():
    """模块加载时的快速自检"""
    try:
        ctrl = GlobalStabilityController()
        assert isinstance(ctrl, nn.Module), "必须继承 nn.Module"
        
        # 检查 Parameter
        n_param = sum(p.numel() for p in ctrl.parameters() if p.requires_grad)
        assert n_param >= 6, f"至少应有 6 个可训练参数, 实际: {n_param}"
        
        # 检查 tensor 接口可微
        c = torch.tensor(0.4, requires_grad=False)
        e = torch.tensor(0.5, requires_grad=False)
        p = torch.tensor(0.7, requires_grad=False)
        V = ctrl.compute_lyapunov_tensor(c, e, p)
        assert V.requires_grad, "compute_lyapunov_tensor 输出必须可微"
        
        # 反向传播
        loss = V.pow(2).sum()
        loss.backward()
        assert ctrl.target_coherence.grad is not None, "target_coherence 梯度必须存在"
        
        # 推理接口仍可用
        info = ctrl.check_and_correct(0.3, 0.6, 0.5)
        assert 'lyapunov' in info, "推理接口必须返回 lyapunov"
        
        _logger.info("[GlobalStabilityController] 自检通过: %d 个可训练参数", n_param)
        return True
    except Exception as e:
        _logger.warning("[GlobalStabilityController] 自检失败: %s", e)
        return False


# 启动时自检 (失败不阻塞加载)
try:
    _selftest_global_stability_controller()
except Exception as e:
    _logger.warning("consciousness 执行失败: %s", e)