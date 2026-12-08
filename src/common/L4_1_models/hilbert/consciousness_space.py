# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
r"""
希尔伯特意识空间 — 量子认知的干净室实现（PyTorch 可微版）

核心形式化:
  希尔伯特空间 H = ℂ^N (复向量空间, 带标准内积)
  态矢 |ψ⟩ = Σ α_i |e_i⟩    α_i ∈ ℂ, 归一化 ⟨ψ|ψ⟩ = 1
  密度矩阵 ρ = Σ p_i |ψ_i⟩⟨ψ_i|  混合态描述, Tr(ρ)=1, ρ≽0
  可观测 Ô = 厄米特矩阵, 本征值 ∈ ℝ
  测量(Born规则): P(c_i) = |⟨c_i|ψ⟩|² = ⟨c_i|ρ|c_i⟩
  纠缠熵: S(ρ_A) = -Tr(ρ_A log ρ_A)  where ρ_A = Tr_B(ρ_AB)

概念映射:
  |e_i⟩          → 认知基概念 (kg entities)
  |ψ⟩            → 当前认知态 (superposition of concepts)
  ρ(t)           → 密度矩阵演化 (混合态, 认知不確定性)
  ⟨ψ|φ⟩          → 概念相似度 (Hilbert内积)
  Ô_color        → 颜色可观测 (本征值={红,绿,蓝})
  |ψ₁⟩⊗|ψ₂⟩     → 概念组合 (张量积)
  纠缠            → 概念耦合 (一个概念的状态依赖于另一个)

与认知矩阵接口:
  ρ的实部 → 认知矩阵的"信念分布"层
  |⟨c_i|ψ⟩|² → entity activation probability → SNN 群体编码速率
  S(ρ) → 认知熵 → coherence metric
  ∂ρ/∂t → 学习信号 → EMA注入强度

关键改动 [2026-07-18]:
  - 所有 numpy 操作改为 PyTorch 复数张量
  - _state_vec 从 np.ndarray 改为 torch.nn.Parameter (complex128)
  - 幺正演化用 torch.linalg.eigh + 矩阵指数实现，支持 autograd
  - Born 规则、相干性、熵等全部支持反向传播
  - 新增波函数预测损失接口: predict_state() / compute_wave_prediction_loss()
"""
from __future__ import annotations

import logging
import threading
from typing import Dict, Optional, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from common.L3_0_base import BaseModule, HilbertStabilityController
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L4_1_models.hilbert.grow_mixin import HilbertGrowthMixin
from common.L4_1_models.hilbert.consciousness_geometry_mixin import ConsciousnessGeometryMixin

logger = logging.getLogger("HilbertSpace")


# ═══ 工具函数（PyTorch 版本）═══

def _ensure_normalized(v: torch.Tensor) -> torch.Tensor:
    nrm = torch.norm(v)
    if nrm < 1e-12:
        return v
    return v / nrm


def _von_neumann_entropy(rho: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    # [P560] eigvalsh(complex128) XPU→CPU fallback 卡死：dim>256 对角近似熵（阈值走
    # 配置 entropy_approx_dim 缺省 256）；异常降级不阻塞装配。
    # [P560续 2026-10-10] XPU 硬崩：eigvalsh 无原生→自动 fallback 触碰驱动
    # （XPUFallback.cpp:66，服务路径混合体硬崩 -1073741819）。显式搬 CPU 算、结果回原设备。
    _src_dev = rho.device
    rho = rho.to("cpu") if _src_dev.type != "cpu" else rho
    _approx_dim = 256
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _cfg = load_yaml_config("hilbert_space", required=False)
        if isinstance(_cfg, dict):
            _approx_dim = int(_cfg.get("entropy_approx_dim", 256))
    except Exception as e:  # noqa: BLE001 — L8 配置缺失用默认
        logger.warning("_von_neumann_entropy 执行失败: %s", e)
        _approx_dim = 256
    try:
        n = rho.shape[0] if rho.dim() >= 2 else 0
        if n > _approx_dim:
            diag = torch.real(torch.diag(rho))
            tr = diag.sum()
            if tr <= 0:
                return torch.tensor(0.0, dtype=rho.dtype, device=_src_dev)
            p = torch.clamp(diag / tr, min=eps)
            return -torch.sum(p * torch.log(p)).to(_src_dev)
        eigvals = torch.linalg.eigvalsh(rho)
        eigvals = torch.clamp(eigvals, min=eps)
        eigvals = eigvals / eigvals.sum()
        return (-torch.sum(eigvals * torch.log(eigvals + eps))).to(_src_dev)
    except Exception as _e:  # noqa: BLE001 — L8 特征分解失败 → 对角近似，不阻塞调用方
        logger.warning("[P560] eigvalsh 降级对角近似: %s", str(_e)[:80])
        diag = torch.real(torch.diag(rho))
        tr = diag.sum()
        if tr <= 0:
            return torch.tensor(0.0, dtype=rho.dtype, device=_src_dev)
        p = torch.clamp(diag / tr, min=eps)
        return -torch.sum(p * torch.log(p)).to(_src_dev)


def _partial_trace(rho: torch.Tensor, dim_a: int, dim_b: int, keep: str = "a") -> torch.Tensor:
    if keep == "a":
        rho_re = rho.reshape(dim_a, dim_b, dim_a, dim_b)
        return torch.einsum('ijik', rho_re).reshape(dim_a, dim_a)
    else:
        rho_re = rho.reshape(dim_a, dim_b, dim_a, dim_b)
        return torch.einsum('jijk', rho_re).reshape(dim_b, dim_b)


# ═══ 1. HilbertConsciousnessSpace（PyTorch 可微版）═══

class HilbertConsciousnessSpace(ConsciousnessGeometryMixin, BaseTrainableComponent, HilbertGrowthMixin, BaseModule):
    r"""
    希尔伯特意识空间 — 认知态的量子力学表示（支持反向传播）

    形式:
      H = span{|c₁⟩, |c₂⟩, ..., |c_N⟩}  (N维复向量空间)
      dim = 2^k  基数量 = 2×(概念数+属性数)

    动态:
      1. 编码: 视觉/语言输入 → 态矢 |ψ_in⟩
      2. 演化: |ψ(t)⟩ = exp(-i Ĥ t) |ψ(0)⟩    Ĥ = 认知哈密顿量
      3. 混合: 多个纯态的统计混合 → ρ = Σ p_i |ψ_i⟩⟨ψ_i|
      4. 测量: Born规则 → 概念概率分布
      5. 退相干: ρ → diag(ρ)  经典化过程

    哈密顿量 Ĥ:
      自由项(对角): 每个概念有基态能量(prior weight)
      相互作用: 概念间通过KG关系耦合 (is_a, has_color, ...)
      Ĥ = Σ E_i |i⟩⟨i| + Σ J_ij |i⟩⟨j|
      其中 J_ij = f(KG关系权重) × cos_sim(embed_i, embed_j)

    关键设计:
      - _state_vec: torch.nn.Parameter(complex128) — 态矢支持反向传播
      - _hamiltonian_param: torch.nn.Parameter(float) — 哈密顿量支持反向传播
      - 所有操作都在计算图中，梯度可回传到态矢和哈密顿量
    """

    _tiandao_meta = {
        "name": "hilbert_consciousness_space",
        "brain_region": "matrix_processors",
        "brain_function": "皮层表面 — 量子希尔伯特意识空间（态矢演化+Born测量）",
        "capabilities": ["quantum_cognition", "state_evolution", "born_measurement",
                         "density_matrix", "entanglement_entropy", "decoherence"],
        "call_site": "cognitive_post",
        "call_method": "forward",
        "call_interval": 1,
        "priority": 40,
        "pyramid_direction": "up",
        "target_system": "consciousness_system",
        "trainable": True,
        "train_method": "forward",
        "train_interval": 10,
        "auto_wire": ["receive_from:cognitive_matrix_core",
                      "feed_to:consciousness_layer"],
    }

    def __init__(self, dim: int = 64, layer_config: Optional[List[Dict[str, Any]]] = None):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name='HilbertConsciousnessSpace')
        self.dim = dim
        self._basis: Dict[str, int] = {}
        self._inv_basis: Dict[int, str] = {}
        self._embeddings: Dict[str, torch.Tensor] = {}

        self._state_vec_param = nn.Parameter(
            torch.zeros(dim, dtype=torch.complex128), requires_grad=True
        )

        hamiltonian_init = torch.eye(dim, dtype=torch.float64) * 0.01
        self._hamiltonian_param = nn.Parameter(hamiltonian_init, requires_grad=True)

        # 初始化密度矩阵为最大混态 I/dim（Tr(ρ)=1）
        self._density_mat = torch.eye(dim, dtype=torch.complex128) / dim

        if layer_config is not None:
            from common.L3_0_base.models_neural.module_builder import ModuleBuilder
            ModuleBuilder.build_layers(
                self,
                layer_config,
                context={'dim': dim}
            )

        self._observables: Dict[str, torch.Tensor] = {}
        self._history: List[Dict[str, Any]] = []
        self._next_auto_idx: int = dim

        self._stability = HilbertStabilityController(dim=dim)
        self._last_stability_report: Optional[Any] = None

        # === 可微输入投影层（让实数特征注入复数希尔伯特空间）===
        self._input_proj = nn.Linear(dim, dim)
        # 意识解码投影：从希尔伯特空间态矢提取实值预测
        self._consciousness_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),  # 实部+虚部拼接
            nn.GELU(),
            nn.Linear(dim, 7),  # eci, phi, gwt, activation, coherence, valence, arousal
        )

        # [P216/P217-SIOF] 结构参数版本号（grow 后自增，供 SIOF 外部检测）
        self._param_version = 0

        # [并发崩溃修复] 共享 Hilbert 实例被多条意识线程（pipeline / awakening）并发
        # 调用 evolve/forward/predict_state，同一 complex128 参数进入原生 LAPACK
        # solve 出现 access violation（0xc06d007f）。RLock 串行化本实例的原生
        # 演化临界区；可重入避免 forward→_unitary_evolution 等同线程再入死锁。
        self._native_lock = threading.RLock()

    def forward(self,
                input_vec: Optional[torch.Tensor] = None,
                dt: float = 0.1) -> Dict[str, torch.Tensor]:
        # [并发崩溃修复] 与 evolve/predict_state 共用实例级原生演化锁，串行化并发前向。
        with self._native_lock:
            return self._forward_impl(input_vec, dt)

    def _forward_impl(self,
                input_vec: Optional[torch.Tensor] = None,
                dt: float = 0.1) -> Dict[str, torch.Tensor]:
        """可微前向传播：输入 → 态矢融合 → 幺正演化 → 测量预测

        整个过程在计算图中，loss.backward() 后梯度流回态矢和哈密顿量。

        Args:
            input_vec: 实值输入向量 (D,)，将投影到希尔伯特空间
            dt: 演化时间步长

        Returns:
            dict with keys:
                - state: 演化后的态矢 (complex128,)
                - prediction: 意识指标预测 (7,)
                - energy: 能量期望值
                - rho: 演化后的密度矩阵
        """
        current_state = self._state_vec_param

        # 1. 输入投影并构造复数态
        if input_vec is not None:
            # [P494 三十九轮] 设备对齐：input_vec 可能在 cpu，而投影矩阵/态矢在 xpu
            # → L208 mat1 cpu vs xpu 崩溃（感知→意识注入链路 device 不匹配）。
            # forward 入口统一对齐到本模型参数设备，调用方无需关心。
            try:
                _proj_dev = self._input_proj.weight.device
                if input_vec.device != _proj_dev:
                    input_vec = input_vec.to(_proj_dev)
            except Exception as e:  # noqa: BLE001
                logger.warning("forward 执行失败: %s", e)
            # [P207] 修复：支持 batch 输入 — 如果是 2D，取第一行（1D 期望）
            if input_vec.dim() > 1:
                input_vec = input_vec[0] if input_vec.size(0) > 0 else input_vec.squeeze(0)
            # [P207] 修复：维度适配 — 如果 input_vec 维度 != dim，pad/trunc
            _dim = self._input_proj.in_features
            if input_vec.size(-1) != _dim:
                if input_vec.size(-1) < _dim:
                    _pad = torch.zeros(_dim - input_vec.size(-1),
                                       dtype=input_vec.dtype, device=input_vec.device)
                    input_vec = torch.cat([input_vec, _pad], dim=-1)
                else:
                    input_vec = input_vec[..., :_dim]
            projected = self._input_proj(input_vec.to(torch.float32))
            # 将实值投影转为复数态矢（实部为投影值，虚部为0）
            input_complex = torch.complex(
                projected.to(torch.float64),
                torch.zeros_like(projected.to(torch.float64)))
            # 门控融合（可微）：new = gate * current + (1-gate) * input
            gate = torch.sigmoid(torch.real(torch.dot(input_complex, current_state.conj())))
            mixed = gate * current_state + (1.0 - gate) * input_complex
            state_before_evolution = _ensure_normalized(mixed)
        else:
            state_before_evolution = current_state

        # 2. 幺正演化（可微）
        U = self._unitary_evolution(dt)
        evolved_state = _ensure_normalized(U @ state_before_evolution)

        # 3. 计算密度矩阵（可微）
        rho = torch.outer(evolved_state, evolved_state.conj())

        # 4. 计算能量（可微）
        H = self._hamiltonian
        energy = torch.real(evolved_state.conj() @ H @ evolved_state)

        # 5. 意识预测（从态矢实部+虚部提取）
        features = torch.cat([evolved_state.real.float(), evolved_state.imag.float()], dim=0)
        prediction = self._consciousness_proj(features)

        return {
            'state': evolved_state,
            'prediction': prediction,
            'energy': energy.float(),
            'rho': rho,
        }

    def get_component_name(self) -> str:
        """[P372] 标准组件名"""
        return "hilbert_consciousness"

    def train_step(self, batch: dict, global_step: int):
        """[P372] 标准 train_step 适配器
        
        从 batch 提取输入，返回 TrainStepResult（不做反向传播，由统一引擎处理）
        """
        from common.L1_0_definitions.trainer_types import TrainStepResult
        
        # 从 batch 提取输入
        input_vec = batch.get("visual_features", batch.get("latent_state", None))
        target = batch.get("labels", None)
        
        if input_vec is None:
            # 没有输入，返回零损失
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"loss": 0.0},
                auxiliary_losses={},
            )
        
        # 前向传播
        output = self.forward(input_vec=input_vec, dt=0.1)
        
        # 计算损失
        total_loss = torch.tensor(0.0, device=input_vec.device)
        
        # 预测损失
        if target is not None and output['prediction'].shape == target.shape:
            pred_loss = F.mse_loss(output['prediction'], target)
            total_loss = total_loss + pred_loss
        
        # 能量最小化
        energy_loss = F.mse_loss(output['energy'], torch.tensor(0.0, device=input_vec.device))
        total_loss = total_loss + 0.01 * energy_loss
        
        return TrainStepResult(
            loss=total_loss,
            metrics={"loss": total_loss.item()},
            auxiliary_losses={},
        )

    def train_step_legacy(self,
                   input_vec: Optional[torch.Tensor] = None,
                   target: Optional[torch.Tensor] = None,
                   dt: float = 0.1,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """完整训练步：输入 → 融合 → 演化 → 预测 → 损失 → 反向传播

        让希尔伯特空间"活"起来的核心：
        1. 输入通过可微门控与态矢融合
        2. 态矢通过幺正演化（可微）
        3. 从演化后的态矢预测意识指标
        4. 计算损失并反向传播（梯度流经整个管道）

        Args:
            input_vec: 实值输入向量
            target: 目标意识指标 (7,)
            dt: 演化时间步长
            optimizer: 优化器实例

        Returns:
            dict with keys:
                - loss: 总损失
                - prediction: 预测输出
                - energy: 能量
        """
        # 1. 前向传播
        output = self.forward(input_vec=input_vec, dt=dt)

        # 2. 计算损失
        total_loss = torch.tensor(0.0)

        # 2a. 预测损失
        if target is not None:
            pred_loss = F.mse_loss(output['prediction'], target)
            total_loss = total_loss + pred_loss

        # 2b. 能量最小化（基态能量正则化）
        ground_state = torch.tensor(0.0, dtype=torch.float32)
        energy_loss = F.mse_loss(output['energy'], ground_state)
        total_loss = total_loss + 0.01 * energy_loss

        # 2c. 纯度正则化（鼓励纯态）
        purity = torch.real(torch.trace(output['rho'] @ output['rho'])).float()
        purity_loss = (1.0 - purity) ** 2
        total_loss = total_loss + 0.001 * purity_loss

        # 3. 反向传播
        if optimizer is not None:
            optimizer.zero_grad()
        total_loss.backward(retain_graph=True)

        # 4. 优化器步进
        if optimizer is not None:
            optimizer.step()

        return {
            'loss': float(total_loss.item()),
            'prediction': output['prediction'].detach(),
            'energy': float(output['energy'].item()),
            'purity': float(purity.item()),
        }

    @property
    def _hamiltonian(self) -> torch.Tensor:
        H_real = self._hamiltonian_param
        return H_real + 0.0j

    @property
    def _state_vec(self) -> torch.Tensor:
        """兼容属性：旧代码通过 _state_vec 访问态矢（detach以支持numpy操作）

        注意: 此属性 detach 切断梯度, 仅供 numpy 组件使用
        可训练组件应使用 _state_vec_grad 获取保留梯度的态矢
        """
        return self._state_vec_param.detach()

    @property
    def _state_vec_grad(self) -> torch.Tensor:
        """[P214] 保留梯度的态矢访问 — 可训练组件用此属性

        与 _state_vec 不同, 不 detach, 梯度可回传到 _state_vec_param
        """
        return self._state_vec_param

    @property
    def state_vec_np(self) -> np.ndarray:
        """numpy 观测视图（detach + cpu + numpy）——供非训练的观测/叙事逻辑使用。

        区别 _state_vec（返回 detach 的 torch tensor，xpu 上 np.abs 会崩溃）：
        本视图显式搬到 cpu 再转 numpy，观测逻辑可安全读取 Born 概率/度量。
        """
        return self._state_vec_param.detach().cpu().numpy()

    @property
    def _hamiltonian_grad(self) -> torch.Tensor:
        """[P214] 保留梯度的哈密顿量访问 — 可训练组件用此属性

        与 _hamiltonian 不同, 不转复数, 直接返回原始 float 参数
        """
        return self._hamiltonian_param

    @_state_vec.setter
    def _state_vec(self, value: torch.Tensor) -> None:
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        if value.dtype != torch.complex128:
            value = value.to(torch.complex128)
        with torch.no_grad():
            self._state_vec_param.data.copy_(value)

    @property
    def psi(self) -> torch.Tensor:
        return self._state_vec_param

    @psi.setter
    def psi(self, value: torch.Tensor) -> None:
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        if value.dtype != torch.complex128:
            value = value.to(torch.complex128)
        with torch.no_grad():
            self._state_vec_param.data.copy_(value)

    # ------------------------------------------------------------------

    # ── 基矢管理 ──

    def register_concept(self, name: str, embedding: Optional[torch.Tensor] = None,
                         prior_weight: float = 1.0) -> int:
        if name in self._basis:
            return self._basis[name]
        idx = len(self._basis)
        if idx >= self.dim:
            self._extend_space(idx + 1)
            self._next_auto_idx = self.dim
        self._basis[name] = idx
        self._inv_basis[idx] = name
        if embedding is not None:
            if isinstance(embedding, np.ndarray):
                embedding = torch.from_numpy(embedding)
            self._embeddings[name] = embedding.to(torch.float64)
        with torch.no_grad():
            self._hamiltonian_param[idx, idx] = max(0.005, prior_weight * 0.1)
        return idx

    def register_attribute(self, entity: str, attr: str, value: str,
                           coupling_strength: float = 0.3) -> None:
        e_idx = self.register_concept(entity)
        v_idx = self.register_concept(f"{attr}::{value}")

        J = coupling_strength * 0.5
        with torch.no_grad():
            self._hamiltonian_param[e_idx, v_idx] += J
            self._hamiltonian_param[v_idx, e_idx] += J

    def _extend_space(self, new_dim: int) -> None:
        new_dim = max(new_dim, self.dim * 2)
        logger.info("扩展Hilbert空间: %d → %d", self.dim, new_dim)

        old_dim = self.dim

        new_ham = torch.eye(new_dim, dtype=torch.float64) * 0.01
        new_ham[:old_dim, :old_dim] = self._hamiltonian_param
        self._hamiltonian_param = nn.Parameter(new_ham, requires_grad=True)

        new_sv = torch.zeros(new_dim, dtype=torch.complex128)
        new_sv[:old_dim] = self._state_vec_param.detach()
        self._state_vec_param = nn.Parameter(new_sv, requires_grad=True)

        new_dm = torch.zeros((new_dim, new_dim), dtype=torch.complex128)
        new_dm[:old_dim, :old_dim] = self._density_mat
        self._density_mat = new_dm
        self.dim = new_dim

    def get_basis_indices(self, names: List[str]) -> torch.Tensor:
        indices = [self._basis.get(n, -1) for n in names]
        return torch.tensor(indices, dtype=torch.int64)

    def basis_vector(self, name: str) -> torch.Tensor:
        idx = self._basis.get(name)
        if idx is None:
            return torch.zeros(self.dim, dtype=torch.complex128)
        v = torch.zeros(self.dim, dtype=torch.complex128)
        v[idx] = 1.0 + 0.0j
        return v

    # ── 内积与度量 ──

    def inner_product(self, psi: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        if isinstance(psi, np.ndarray):
            psi = torch.from_numpy(psi)
        if isinstance(phi, np.ndarray):
            phi = torch.from_numpy(phi)
        return torch.vdot(psi, phi)

    def norm(self, psi: torch.Tensor) -> torch.Tensor:
        if isinstance(psi, np.ndarray):
            psi = torch.from_numpy(psi)
        return torch.norm(psi)

    def fidelity(self, rho1: torch.Tensor, rho2: torch.Tensor) -> torch.Tensor:
        sqrt_rho1 = self._matrix_sqrt(rho1)
        # [DeviceRole-B2] 矩阵乘法设备路由：按算子大小分流（operator.matmul_large → GPU）
        prod = self._route_op("matmul",
                              lambda a, b, c: a @ b @ c,
                              sqrt_rho1, rho2, sqrt_rho1)
        # [P560续] eigvalsh XPU 无原生→fallback 硬崩：显式 CPU 算
        _src_dev = prod.device
        prod = prod.to("cpu") if _src_dev.type != "cpu" else prod
        eigvals = torch.linalg.eigvalsh(prod)
        return (torch.sum(torch.sqrt(torch.clamp(eigvals, min=0))) ** 2).to(_src_dev)

    def _route_op(self, op_name: str, fn: Any, *args: torch.Tensor) -> torch.Tensor:
        """[DeviceRole-B2] 算子级阈值分流：按算子大小选择计算设备（配置驱动）。

        复用 DeviceRoleResolver.op_route（operator.matmul_large 等阈值分流角色）。
        目标设备 ≠ 当前 → 输入搬移到目标设备计算、结果搬回原设备；
        解析/搬移/计算异常 → 原设备计算（L8 零回归）。
        """
        try:
            from common.L2_0_tools.hardware.device_role import (
                DeviceRoleResolver, same_device)
            t = args[0]
            target = torch.device(
                DeviceRoleResolver.get_instance().op_route(op_name, t))
            cur = t.device
            if not same_device(target, cur):
                moved = [a.to(target) for a in args]
                out = fn(*moved)
                return out.to(cur)
        except Exception as e:  # noqa: BLE001 — L8 回退原设备
            logger.warning("[DeviceRole-B2] 算子 %s 设备路由失败(回退原设备): %s",
                           op_name, str(e)[:100])
        return fn(*args)

    def _matrix_sqrt(self, M: torch.Tensor) -> torch.Tensor:
        """矩阵平方根：sqrt(M) ≈ matrix_exp(0.5*logm(M))，避免 eigh 反向传播问题"""
        # [P560续] matrix_exp XPU 无原生→fallback 硬崩：显式 CPU 算
        _src_dev = M.device
        M = M.to("cpu") if _src_dev.type != "cpu" else M
        inner = 0.5 * torch.log(M + torch.eye(M.shape[0], dtype=M.dtype,
                                              device=M.device) * 1e-10)
        result = torch.linalg.matrix_exp(inner)
        return result.to(_src_dev)

    # ── 态编码 ──

    def encode_concept(self, name: str, amplitude: float = 1.0) -> torch.Tensor:
        psi = self.basis_vector(name)
        return _ensure_normalized(psi * amplitude)

    def encode_superposition(self, weights: Dict[str, float]) -> torch.Tensor:
        old_next = self._next_auto_idx
        for name, w in weights.items():
            if name not in self._basis and self._next_auto_idx >= self.dim:
                self._extend_space(self._next_auto_idx + 1)
                break

        psi = torch.zeros(self.dim, dtype=torch.complex128)
        w_sum_sq = 0.0
        for name, w in weights.items():
            idx = self._basis.get(name)
            if idx is None:
                if self._next_auto_idx < self.dim:
                    idx = self._next_auto_idx
                    self._basis[name] = idx
                    self._inv_basis[idx] = name
                    self._next_auto_idx += 1
                else:
                    continue
            if w > 0:
                psi[idx] = torch.sqrt(torch.tensor(w, dtype=torch.float64))
                w_sum_sq += w
        if w_sum_sq > 0:
            psi = psi / torch.sqrt(torch.tensor(w_sum_sq, dtype=torch.float64))

        alpha = 0.7
        current_sv = self._state_vec_param
        if torch.norm(current_sv) > 1e-10:
            mixed = alpha * psi + (1 - alpha) * current_sv
            normalized = _ensure_normalized(mixed)
            with torch.no_grad():
                self._state_vec_param.data.copy_(normalized)
            self._update_density_from_pure()
        else:
            with torch.no_grad():
                self._state_vec_param.data.copy_(psi)
            # 无先验态时，直接设置为纯态密度矩阵（而非滑动平均）
            with torch.no_grad():
                rho_pure = torch.outer(psi.detach(), psi.detach().conj())
                self._density_mat = rho_pure / torch.trace(rho_pure).real

        return psi

    def encode_detection(self, label: str, confidence: float,
                         attributes: Optional[Dict[str, str]] = None) -> torch.Tensor:
        weights: Dict[str, float] = {label: max(confidence, 0.01)}
        if attributes:
            for attr_key, attr_val in attributes.items():
                attr_name = f"{attr_key}::{attr_val}"
                weights[attr_name] = confidence * 0.5
        return self.encode_superposition(weights)

    # ── 态演化（支持反向传播）──

    def evolve(self, dt: float = 0.1) -> torch.Tensor:
        # [并发崩溃修复] 串行化共享实例的原生演化临界区（含 solve 与参数写回）。
        with self._native_lock:
            with torch.no_grad():
                U = self._unitary_evolution(dt)
                new_state = U @ self._state_vec_param
                normalized = _ensure_normalized(new_state)
                self._state_vec_param.data.copy_(normalized)
                self._update_density_from_pure()
            H = self._hamiltonian
            energy = torch.real(normalized.conj() @ H @ normalized)
            return energy.float()

    def get_consciousness_state(self) -> Dict[str, float]:
        """[P770] 返回意识态指标字典（energy/entropy/coherence）。

        供 SystemOrchestrator._consciousness.get_consciousness_state() 直接调用
        （camera_eye fallback 路径：orch._consciousness.get_consciousness_state()）。
        """
        with torch.no_grad():
            psi = self._state_vec_param
            H = self._hamiltonian_param.to(torch.complex128)
            energy = float(torch.real(psi.conj() @ H @ psi).item())
            rho = self._density_mat
            entropy = float(_von_neumann_entropy(rho).item())
            purity = float(torch.real(torch.trace(rho @ rho)).item())
        return {"energy": energy, "entropy": entropy, "coherence": purity}

    def _unitary_evolution(self, dt: float) -> torch.Tensor:
        """幺正演化: U = exp(-i·H·dt)，使用矩阵指数避免特征值分解的梯度问题

        [XPU 评估 2026-08-16] 显式搬移 cpu 计算 vs PyTorch 自动 fallback 实测：
        数值一致（diff=0）+ 梯度可回传 + CPU 零回归，但性能相当甚至略慢
        （显式搬移 2.8ms vs 自动 fallback 2.3ms，128×128 complex128）。
        自动 fallback 内部已做设备搬移且无额外收益 → 保持原状（见
        xpu_matrix_exp_report.json）。
        """
        H = self._hamiltonian_param.to(torch.complex128)
        # 使用 matrix_exp 替代 eigh 分解，支持复数矩阵的反向传播
        # [P141-修复] XPU不支持matrix_exp，用Padé近似避免XPU→CPU回退
        # Padé(3,3)近似：exp(A) ≈ (I + A/2 + A²/10 + A³/120) / (I - A/2 + A²/10 - A³/120)
        # 对厄米矩阵H，-iHdt是反厄米的，exp(-iHdt)是酉矩阵，Padé近似保持数值稳定
        try:
            A = -1.0j * H * dt
            I = torch.eye(H.size(0), device=H.device, dtype=H.dtype)
            A2 = A @ A
            A3 = A2 @ A
            numerator = I + 0.5 * A + 0.1 * A2 + (1.0/120.0) * A3
            denominator = I - 0.5 * A + 0.1 * A2 - (1.0/120.0) * A3
            return torch.linalg.solve(denominator, numerator)
        except Exception as e:
            logger.warning("_unitary_evolution 执行失败: %s", e)
            return torch.linalg.matrix_exp(-1.0j * H * dt)

    def predict_state(self, dt: float = 0.1) -> torch.Tensor:
        """
        预测下一时刻的态矢（不更新当前状态）

        返回: |ψ_pred(t+dt)⟩ = exp(-iĤdt) · |ψ(t)⟩
        """
        with self._native_lock:
            U = self._unitary_evolution(dt)
            return U @ self._state_vec_param

    def _update_density_from_pure(self) -> None:
        """更新密度矩阵（簿记操作，不在计算图中）

        物理约束：Tr(ρ) = 1 必须始终成立，每次更新后归一化。
        """
        with torch.no_grad():
            sv = self._state_vec_param.detach()
            rho_new = torch.outer(sv, sv.conj())
            # [设备对齐 2026-08-19] _density_mat 是普通属性不随 .to() 迁移，
            # 状态参数迁 xpu 后需对齐（防 cpu/xpu 混合运算）
            if self._density_mat.device != sv.device:
                self._density_mat = self._density_mat.to(sv.device)
            self._density_mat = 0.9 * self._density_mat + 0.1 * rho_new
            # 归一化：确保 Tr(ρ) = 1（量子力学硬约束）
            tr = torch.trace(self._density_mat).real
            if tr > 1e-10:
                self._density_mat = self._density_mat / tr

    def set_mixed_state(self, pure_states: List[torch.Tensor],
                        probabilities: List[float]) -> None:
        with torch.no_grad():
            rho = torch.zeros((self.dim, self.dim), dtype=torch.complex128)
            for psi, p in zip(pure_states, probabilities):
                if isinstance(psi, np.ndarray):
                    psi = torch.from_numpy(psi)
                if psi.dtype != torch.complex128:
                    psi = psi.to(torch.complex128)
                psi_d = psi.detach()
                rho += p * torch.outer(psi_d, psi_d.conj())
            self._density_mat = rho

            # [P560续] eigh XPU 无原生→fallback 硬崩：显式 CPU 算，向量回参数设备再 copy_
            _src_dev = rho.device
            rho_cpu = rho.to("cpu") if _src_dev.type != "cpu" else rho
            eigvals, eigvecs = torch.linalg.eigh(rho_cpu)
            max_idx = torch.argmax(eigvals)
            _target_dev = self._state_vec_param.device
            self._state_vec_param.data.copy_(eigvecs[:, max_idx].to(_target_dev))

    # ── 可观测与测量 ──

    def define_observable(self, name: str, basis_states: List[str],
                          eigenvalues: Optional[List[float]] = None) -> torch.Tensor:
        indices = [self._basis.get(s) for s in basis_states]
        indices = [i for i in indices if i is not None]
        if not indices:
            return torch.eye(self.dim, dtype=torch.complex128)

        if eigenvalues is None:
            eigenvalues = list(range(len(indices)))

        O = torch.zeros((self.dim, self.dim), dtype=torch.complex128)
        for i, idx in enumerate(indices):
            if i < len(eigenvalues):
                O[idx, idx] = eigenvalues[i] + 0.0j

        self._observables[name] = O
        return O

    def expectation_value(self, observable: torch.Tensor,
                          state: Optional[torch.Tensor] = None) -> torch.Tensor:
        if isinstance(observable, np.ndarray):
            observable = torch.from_numpy(observable)
        if state is None:
            rho = self._density_mat.detach()
            return torch.trace(rho @ observable.detach()).real
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)
        return (state.conj() @ observable @ state).real

    def measure(self, observable_name: str,
                state: Optional[torch.Tensor] = None) -> Dict[str, float]:
        O = self._observables.get(observable_name)
        if O is None:
            return {"unknown": 1.0}

        # [P560续] eigh XPU 无原生→fallback 硬崩：显式 CPU 算
        _src_dev = O.device
        O_cpu = O.to("cpu") if _src_dev.type != "cpu" else O
        eigvals, eigvecs = torch.linalg.eigh(O_cpu)
        if state is None:
            rho = self._density_mat.detach()
        else:
            if isinstance(state, np.ndarray):
                state = torch.from_numpy(state)
            rho = torch.outer(state.detach(), state.detach().conj())

        probabilities: Dict[str, float] = {}
        for i, eigval in enumerate(eigvals):
            proj = torch.outer(eigvecs[:, i], eigvecs[:, i].conj())
            if proj.device != rho.device:
                proj = proj.to(rho.device)
            prob = float(torch.trace(rho @ proj).real)
            if prob > 0.01:
                key = f"eigval_{eigval.item():.2f}"
                probabilities[key] = prob

        normalized = {}
        total = sum(probabilities.values())
        if total > 0:
            for k, v in probabilities.items():
                normalized[k] = v / total
        return normalized

    def born_probabilities(self, state: Optional[torch.Tensor] = None) -> Dict[str, float]:
        psi = state if state is not None else self._state_vec_param.detach()
        if isinstance(psi, np.ndarray):
            psi = torch.from_numpy(psi)

        probs = {}
        psi_len = int(psi.shape[0]) if psi is not None and psi.numel() > 0 else 0
        for name, idx in self._basis.items():
            # L8 防御：概念 idx 超出当前态向量维度时跳过（叠加态未随空间扩展同步扩容）
            if idx < 0 or idx >= psi_len:
                continue
            prob = float(torch.abs(psi[idx]) ** 2)
            if prob > 1e-4:
                probs[name] = prob

        if not probs and self._basis:
            for name, idx in self._basis.items():
                if idx < self.dim:
                    e = float(self._hamiltonian_param[idx, idx].item())
                    if e > 0:
                        probs[name] = e
            total = sum(probs.values())
            if total > 0:
                probs = {k: v / total for k, v in probs.items()}
        return dict(sorted(probs.items(), key=lambda x: -x[1]))

    # ── 纠缠度量 ──

    def compute_entanglement(self, subsystem_a: int) -> torch.Tensor:
        dim_a = subsystem_a
        dim_b = self.dim // subsystem_a if subsystem_a > 0 else self.dim
        if dim_a * dim_b != self.dim:
            return torch.tensor(0.0)

        rho_a = _partial_trace(self._density_mat.detach(), dim_a, dim_b, keep="a")
        return _von_neumann_entropy(rho_a)

    def coherence(self) -> torch.Tensor:
        rho = self._density_mat.detach()
        diag = torch.diag(torch.diag(rho))
        tr = torch.trace(rho).real
        if tr < 1e-9:
            return torch.tensor(0.0)
        return torch.sum(torch.abs(rho - diag)) / (2.0 * max(tr, torch.tensor(1e-9)))

    def entropy(self) -> torch.Tensor:
        return _von_neumann_entropy(self._density_mat.detach())

    def purity(self) -> torch.Tensor:
        rho = self._density_mat.detach()
        return torch.trace(rho @ rho).real

    # ── 波函数预测损失（核心：支持反向传播训练意识空间）──

    def compute_wave_prediction_loss(self, predicted_psi: torch.Tensor,
                                     actual_psi: torch.Tensor) -> torch.Tensor:
        """
        波函数预测损失：1 - |⟨ψ_pred | ψ_actual⟩|²

        保真度损失，衡量预测态与实际态的接近程度。
        梯度自动回传到：
          - predicted_psi → 哈密顿量参数（通过 predict_state 计算图）
          - actual_psi → 感官编码器（通过外部编码计算图）

        Args:
            predicted_psi: 哈密顿量演化预测的态矢
            actual_psi: 实际感官输入编码的态矢

        Returns:
            loss: 保真度损失，范围 [0, 1]，0 表示完全匹配
        """
        if isinstance(predicted_psi, np.ndarray):
            predicted_psi = torch.from_numpy(predicted_psi)
        if isinstance(actual_psi, np.ndarray):
            actual_psi = torch.from_numpy(actual_psi)

        min_dim = min(predicted_psi.size(0), actual_psi.size(0))
        predicted_psi = predicted_psi[:min_dim]
        actual_psi = actual_psi[:min_dim]

        fidelity = torch.abs(torch.vdot(predicted_psi, actual_psi)) ** 2
        return 1.0 - fidelity

    # ── 状态快照 ──

    @property
    def _concept_weights(self) -> torch.Tensor:
        if not self._basis:
            return torch.zeros(self.dim, dtype=torch.float64)
        weights = torch.zeros(self.dim, dtype=torch.float64)
        for name, idx in self._basis.items():
            if idx < self.dim:
                weights[idx] = torch.abs(self._state_vec_param[idx]) ** 2
        return weights

    def fuse_concepts(self, external_vector: torch.Tensor) -> None:
        if isinstance(external_vector, np.ndarray):
            external_vector = torch.from_numpy(external_vector)
        vec = external_vector.to(torch.float64)
        # [设备对齐 2026-08-19] 方法内统一对齐到状态参数设备——调用方设备
        # （投影 push 侧按 gs._concept_weights 对齐）可能与 _state_vec_param
        # 分裂（全局空间内部字段设备不一致），最内层兜底防 cpu/xpu 混合运算
        dev = self._state_vec_param.device
        if vec.device != dev:
            vec = vec.to(dev)
        dim = min(len(vec), self.dim)
        alpha = 0.4

        current = torch.abs(self._state_vec_param[:dim]) ** 2
        fused = alpha * vec[:dim] + (1 - alpha) * current
        fused = fused / (torch.sum(fused) + 1e-10)
        fused = torch.clamp(fused, 0.0, 1.0)

        # [设备对齐 2026-08-19] new_psi 跟随状态参数设备（修复 XPU 混合分工下
        # "copy_: Expected all tensors to be on the same device, xpu:0 and cpu"）
        new_psi = torch.zeros(self.dim, dtype=torch.complex128, device=dev)
        new_psi[:dim] = torch.sqrt(fused)
        with torch.no_grad():
            self._state_vec_param.data.copy_(_ensure_normalized(new_psi))
        self._update_density_from_pure()

    def get_state(self) -> torch.Tensor:
        return self._state_vec_param.detach().clone()

    def get_state_snapshot(self) -> Dict[str, Any]:
        probs = self.born_probabilities()
        snapshot = {
            "dim": self.dim,
            "basis_size": len(self._basis),
            "coherence": round(float(self.coherence().item()), 4),
            "entropy": round(float(self.entropy().item()), 4),
            "purity": round(float(self.purity().item()), 4),
            "top_concepts": list(probs.keys())[:5],
            "top_probabilities": [round(v, 4) for v in list(probs.values())[:5]],
        }
        # [P493] 矩阵信息量健康指标：PR/占用维度/占用率（探测矩阵"假活"）
        _p = torch.abs(self._state_vec_param.detach()) ** 2
        _p = _p / _p.sum() if _p.sum() > 0 else _p
        _occ = int((_p > 1e-10).sum().item()); _sq = float((_p ** 2).sum().item())
        snapshot.update({"participation_ratio": round(1.0 / _sq, 4) if _sq > 0 else 0.0,
                         "occupied_dims": _occ,
                         "occupancy_rate": round(_occ / self.dim, 4)})
        if self._last_stability_report is not None:
            rep = self._last_stability_report
            snapshot["stability"] = {
                "is_stable": rep.is_stable,
                "lyapunov_indicator": round(rep.lyapunov_indicator, 6),
                "energy_deviation": round(rep.energy_deviation, 6),
                "norm_deviation": round(rep.norm_deviation, 6),
                "steady_state_confidence": round(rep.steady_state_confidence, 4),
                "warnings": rep.warnings,
            }
        return snapshot

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[Dict[str, Any]] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：训练哈密顿量演化和态矢预测。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        dim = self.dim

        real_part = torch.randn(B, dim, dtype=torch.float64, device=device) * 0.3
        imag_part = torch.randn(B, dim, dtype=torch.float64, device=device) * 0.1
        initial_psi = torch.complex(real_part, imag_part)

        norms = torch.norm(initial_psi, dim=-1, keepdim=True)
        initial_psi = initial_psi / (norms + 1e-10)

        predicted_psi = torch.zeros_like(initial_psi)
        for i in range(B):
            with torch.no_grad():
                self._state_vec_param.data.copy_(initial_psi[i])
            predicted_psi[i] = self.predict_state(dt=0.1)

        actual_psi = initial_psi.detach()

        fidelity_loss = torch.tensor(0.0, dtype=torch.float64, device=device)
        for i in range(B):
            pred = predicted_psi[i]
            actual = actual_psi[i]
            fidelity_loss = fidelity_loss + (1.0 - torch.abs(torch.vdot(pred, actual)) ** 2)
        fidelity_loss = fidelity_loss / B * 0.1

        entropy_target = torch.tensor(0.5, dtype=torch.float64, device=device)
        current_entropy = self.entropy().to(device)
        entropy_loss = torch.abs(current_entropy - entropy_target) * 0.01

        total_loss = fidelity_loss + entropy_loss
        total_loss.backward()

        metrics = {
            "fidelity_loss": float(fidelity_loss.item()),
            "entropy_loss": float(entropy_loss.item()),
            "pipeline": "hilbert_consciousness_space",
        }
        return metrics

# ── [P168-2026-09-10] 桥接组件拆至 bridges.py，re-export 保持导入兼容 ──
from common.L4_1_models.hilbert.bridges import (  # noqa: E402,F401
    QuantumConceptSuperposition,
    CognitiveHilbertBridge,
    create_hilbert_consciousness,
    demo_apple_superposition,
)

__all__ = [
    "HilbertConsciousnessSpace", "QuantumConceptSuperposition",
    "CognitiveHilbertBridge", "create_hilbert_consciousness",
    "demo_apple_superposition",
]
