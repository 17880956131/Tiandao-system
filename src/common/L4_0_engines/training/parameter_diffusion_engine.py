# -*- coding: utf-8 -*-
"""参数扩散机制 — 将语言区域权重扩散到全脑模型其他脑区

功能：
1. 语言区域权重 → 认知意识矩阵（意图注入）
2. 语言区域权重 → 多模态对齐层（语义扩散）
3. 语言区域权重 → 世界模型（概念扩散）
4. 语言区域权重 → 视觉/听觉皮层（跨模态扩散）
5. 通过统一计算图的梯度流动实现

扩散策略：
- 语义向量扩散：提取语言模型的语义向量，注入到目标脑区
- 梯度扩散：通过统一计算图的反向传播，让语言区域梯度影响其他脑区
- 知识蒸馏：用语言模型的输出作为软标签，训练目标脑区

日期: 2026-09-15
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger("ParameterDiffusion")


class EMAGateTracker:
    """[P846] 多语义流门控 EMA 追踪 —— 复用 era_moe_gate.py P511 认知监控机制。

    复用（不自创新阈值，P363 配置化优先 / P826 已探针验证）：
      - EMA 平滑：smoothed = alpha*raw + (1-alpha)*prev，alpha=0.3
        （对齐 era_moe_gate.update_cognition L698-699 的 current_loss EMA）
      - underperforming：smoothed_gate < dominant_gate/factor 且 samples>=min_samples
        （对齐 era_moe_gate.evaluate_generations L724-735，factor=1.15 / min_samples=20）
    方向反转（诚实标注，P826 验证①）：
      - P511 原测 loss（越低越好），dominant=min(loss)；
      - 门控是活跃度（越高越活跃），故 dominant=max(smoothed_gate)，
        underperforming = smoothed < dominant/factor。
    保守：只标记 underperforming，不自动下线权重（交生产决策，同 P511）。
    """

    def __init__(
        self,
        stream_names,
        ema_alpha: float = 0.3,
        underperform_factor: float = 1.15,
        min_samples: int = 20,
    ):
        self.ema_alpha = float(ema_alpha)
        self.underperform_factor = float(underperform_factor)
        self.min_samples = int(min_samples)
        self.smoothed = {str(s): None for s in stream_names}
        self.samples = {str(s): 0 for s in stream_names}

    def update(self, raw_gates: Dict[str, float]) -> Dict[str, float]:
        """raw_gates: {stream: raw_sigmoid_gate}。返回 {stream: smoothed_gate}。"""
        out: Dict[str, float] = {}
        for s, g in raw_gates.items():
            s = str(s)
            prev = self.smoothed.get(s)
            cur = (float(g) if prev is None
                   else self.ema_alpha * float(g) + (1 - self.ema_alpha) * prev)
            self.smoothed[s] = cur
            self.samples[s] = self.samples.get(s, 0) + 1
            out[s] = cur
        return out

    def evaluate(self) -> Dict[str, Dict[str, Any]]:
        """逐流状态：{stream: {smoothed, samples, dominant, underperforming}}。"""
        valid = {s: v for s, v in self.smoothed.items() if v is not None}
        if not valid:
            return {
                s: {"smoothed": None, "samples": self.samples.get(s, 0),
                    "dominant": False, "underperforming": False}
                for s in self.smoothed
            }
        dominant = max(valid, key=lambda s: valid[s])
        dom_val = valid[dominant]
        result: Dict[str, Dict[str, Any]] = {}
        for s, v in valid.items():
            under = False
            if s != dominant and self.samples.get(s, 0) >= self.min_samples:
                under = v < dom_val / self.underperform_factor
            result[s] = {
                "smoothed": v, "samples": self.samples.get(s, 0),
                "dominant": (s == dominant), "underperforming": under,
            }
        return result

    def monopoly_share(self) -> float:
        """dominant 流门控占总门控份额（≈1.0 = 单流垄断；多流均衡时 ≈1/N）。"""
        valid = {s: v for s, v in self.smoothed.items() if v is not None}
        total = sum(valid.values())
        if total <= 0:
            return 1.0 if valid else 0.0
        return max(valid.values()) / total


class ParameterDiffusionEngine:
    """参数扩散引擎 — 将语言区域权重扩散到全脑模型"""

    def __init__(
        self,
        source_dim: int = 1024,
        target_dims: Optional[Dict[str, int]] = None,
        diffusion_strength: float = 0.1,
        diffusion_interval: int = 100,
        source_streams: Optional[Dict[str, Dict[str, Any]]] = None,
        ema_alpha: float = 0.3,
        underperform_factor: float = 1.15,
        min_samples: int = 20,
    ):
        """初始化参数扩散引擎

        Args:
            source_dim: 源模型（语言区域）hidden_dim（单语义流路径，向后兼容）
            target_dims: 目标脑区维度字典 {region_name: dim}
            diffusion_strength: 扩散强度（0-1）
            diffusion_interval: 扩散间隔（步数）
            source_streams: [P846] 多语义流配置 {stream_name: {dim, family,
                allowed_regions, weight}}。空/None = 单源路径（当前生产行为，
                kill switch 默认关）。非空时构建 per-(stream,region) 独立投影+门控。
            ema_alpha: EMA 平滑系数（复用 era_moe_gate P511，默认 0.3）
            underperform_factor: 落后 dominant 比例阈值（默认 1.15=15%）
            min_samples: underperforming 判定最少采样数（默认 20）
        """
        self.source_dim = source_dim
        self.target_dims = target_dims or {}
        self.diffusion_strength = diffusion_strength
        self.diffusion_interval = diffusion_interval

        # 扩散投影层（源维度 → 目标维度）
        self.diffusion_projections: Dict[str, nn.Linear] = {}
        for region_name, target_dim in self.target_dims.items():
            if target_dim != source_dim:
                self.diffusion_projections[region_name] = nn.Linear(source_dim, target_dim, bias=False)
                # Kaiming初始化
                nn.init.kaiming_uniform_(self.diffusion_projections[region_name].weight, a=5 ** 0.5)

        # 扩散门控（控制每个脑区的扩散强度）
        self.diffusion_gates: Dict[str, nn.Parameter] = {}
        for region_name in self.target_dims:
            self.diffusion_gates[region_name] = nn.Parameter(
                torch.tensor(diffusion_strength)
            )

        # [P846] 多语义流状态（默认空 = 单源路径，生产行为不变 = kill switch）
        self.source_streams: Dict[str, Dict[str, Any]] = dict(source_streams or {})
        self.multi_projections: Dict[Tuple[str, str], nn.Linear] = {}
        self.multi_gates: Dict[Tuple[str, str], nn.Parameter] = {}
        self.ema_tracker: Optional[EMAGateTracker] = None
        self.last_multi_diagnostics: Dict[str, Any] = {}
        if self.source_streams:
            self._build_multi_stream(ema_alpha, underperform_factor, min_samples)

        # 统计
        self.stats = {
            "total_diffusions": 0,
            "region_diffusions": {region: 0 for region in self.target_dims},
            "total_diffusion_loss": 0.0,
        }

    # ── [P846] 多语义流构建 ──────────────────────────────────────────────
    def _build_multi_stream(
        self,
        ema_alpha: float = 0.3,
        underperform_factor: float = 1.15,
        min_samples: int = 20,
    ) -> None:
        """构建 per-(stream, region) 独立投影 + 门控。

        族隔离（跨族污染隔离≈0 的机制）：每流通过 allowed_regions 声明自己
        可投影的脑区族；不在 allowed_regions 内的脑区不建投影键——物理上
        无法跨族投影，从构造上隔离（对齐 P821 D 任务向量按族叠加语义）。
        """
        for stream_name, scfg in self.source_streams.items():
            stream_dim = int(scfg["dim"])
            allowed = scfg.get("allowed_regions") or list(self.target_dims.keys())
            for region_name in allowed:
                if region_name not in self.target_dims:
                    continue
                target_dim = self.target_dims[region_name]
                key = (stream_name, region_name)
                self.multi_projections[key] = nn.Linear(stream_dim, target_dim, bias=False)
                nn.init.kaiming_uniform_(
                    self.multi_projections[key].weight, a=5 ** 0.5)
                self.multi_gates[key] = nn.Parameter(
                    torch.tensor(float(scfg.get("weight", self.diffusion_strength)))
                )
        self.ema_tracker = EMAGateTracker(
            list(self.source_streams.keys()),
            ema_alpha=ema_alpha,
            underperform_factor=underperform_factor,
            min_samples=min_samples,
        )
        _logger.info(
            "[P846] 多语义流扩散已装配: %d 流, %d 个 (stream,region) 投影/门控对",
            len(self.source_streams), len(self.multi_projections))

    def apply_multi_stream_config(
        self, stream_cfg: Dict[str, Dict[str, Any]]
    ) -> bool:
        """[P846] 配置化激活多语义流（kill switch 友好）。

        由配置 parameter_diffusion.multi_stream.streams 驱动。enabled=False 时
        调用方不应调用本方法（保持单源路径）。返回是否成功装配。
        """
        if not stream_cfg:
            return False
        self.source_streams = dict(stream_cfg)
        self.multi_projections = {}
        self.multi_gates = {}
        self._build_multi_stream()
        return True

    def extract_semantic_vectors(
        self,
        language_model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """从语言模型提取语义向量

        Args:
            language_model: 语言模型
            input_ids: 输入token IDs
            attention_mask: 注意力掩码

        Returns:
            语义向量 [batch, seq_len, hidden_dim]
        """
        with torch.no_grad():
            # 获取语言模型的隐藏状态
            if hasattr(language_model, "layers"):
                # FourHeadLanguageModel
                x = language_model.embedding(input_ids)
                for layer in language_model.layers:
                    x = layer(x, language_model.freq_cis.to(x.device), attention_mask)
                return x
            else:
                # 通用模型
                outputs = language_model(input_ids, attention_mask=attention_mask)
                if hasattr(outputs, "last_hidden_state"):
                    return outputs.last_hidden_state
                elif isinstance(outputs, tuple):
                    return outputs[0]
                return outputs

    def diffuse_to_cognitive_matrix(
        self,
        semantic_vectors: torch.Tensor,
        cognitive_matrix: nn.Module,
        region_name: str = "cognitive_matrix",
    ) -> torch.Tensor:
        """扩散到认知意识矩阵（意图注入）

        Args:
            semantic_vectors: 语义向量
            cognitive_matrix: 认知意识矩阵
            region_name: 区域名称

        Returns:
            扩散损失
        """
        target_dim = self.target_dims.get(region_name, semantic_vectors.shape[-1])

        # 投影到目标维度
        if region_name in self.diffusion_projections:
            projected = self.diffusion_projections[region_name](semantic_vectors)
        else:
            projected = semantic_vectors

        # 门控
        gate = torch.sigmoid(self.diffusion_gates.get(region_name, torch.tensor(0.1)))

        # 注入到认知矩阵
        if hasattr(cognitive_matrix, "inject_intent"):
            cognitive_matrix.inject_intent(projected * gate)
        elif hasattr(cognitive_matrix, "_state_param"):
            # 直接更新状态参数
            state = cognitive_matrix._state_param
            if state.shape[-1] == projected.shape[-1]:
                # 取均值注入
                mean_projected = projected.mean(dim=1)  # [batch, dim]
                state_mean = state.mean(dim=(0, 1, 2))  # [dim]
                if state_mean.shape[0] == mean_projected.shape[-1]:
                    updated_state = state + gate * mean_projected.mean(dim=0).unsqueeze(0).unsqueeze(0).unsqueeze(0)
                    cognitive_matrix._state_param = nn.Parameter(updated_state)

        # 扩散损失（让认知矩阵状态接近语义向量）
        diffusion_loss = F.mse_loss(
            projected.mean(dim=(0, 1)),
            torch.zeros(target_dim, device=projected.device),
        ) * gate

        self.stats["region_diffusions"][region_name] = self.stats["region_diffusions"].get(region_name, 0) + 1
        return diffusion_loss

    def diffuse_to_multimodal_alignment(
        self,
        semantic_vectors: torch.Tensor,
        alignment_layer: nn.Module,
        region_name: str = "multimodal_alignment",
    ) -> torch.Tensor:
        """扩散到多模态对齐层（语义扩散）

        Args:
            semantic_vectors: 语义向量
            alignment_layer: 多模态对齐层
            region_name: 区域名称

        Returns:
            扩散损失
        """
        target_dim = self.target_dims.get(region_name, semantic_vectors.shape[-1])

        if region_name in self.diffusion_projections:
            projected = self.diffusion_projections[region_name](semantic_vectors)
        else:
            projected = semantic_vectors

        gate = torch.sigmoid(self.diffusion_gates.get(region_name, torch.tensor(0.1)))

        # 注入到对齐层
        if hasattr(alignment_layer, "inject_semantic"):
            alignment_layer.inject_semantic(projected * gate)

        diffusion_loss = F.mse_loss(
            projected.mean(dim=(0, 1)),
            torch.zeros(target_dim, device=projected.device),
        ) * gate

        self.stats["region_diffusions"][region_name] = self.stats["region_diffusions"].get(region_name, 0) + 1
        return diffusion_loss

    def diffuse_to_world_model(
        self,
        semantic_vectors: torch.Tensor,
        world_model: nn.Module,
        region_name: str = "world_model",
    ) -> torch.Tensor:
        """扩散到世界模型（概念扩散）

        Args:
            semantic_vectors: 语义向量
            world_model: 世界模型
            region_name: 区域名称

        Returns:
            扩散损失
        """
        target_dim = self.target_dims.get(region_name, semantic_vectors.shape[-1])

        if region_name in self.diffusion_projections:
            projected = self.diffusion_projections[region_name](semantic_vectors)
        else:
            projected = semantic_vectors

        gate = torch.sigmoid(self.diffusion_gates.get(region_name, torch.tensor(0.1)))

        # 注入到世界模型
        if hasattr(world_model, "inject_concept"):
            world_model.inject_concept(projected * gate)

        diffusion_loss = F.mse_loss(
            projected.mean(dim=(0, 1)),
            torch.zeros(target_dim, device=projected.device),
        ) * gate

        self.stats["region_diffusions"][region_name] = self.stats["region_diffusions"].get(region_name, 0) + 1
        return diffusion_loss

    def diffuse_to_sensory_cortex(
        self,
        semantic_vectors: torch.Tensor,
        sensory_cortex: nn.Module,
        region_name: str = "visual_cortex",
    ) -> torch.Tensor:
        """扩散到感觉皮层（跨模态扩散）

        Args:
            semantic_vectors: 语义向量
            sensory_cortex: 感觉皮层（视觉/听觉）
            region_name: 区域名称

        Returns:
            扩散损失
        """
        target_dim = self.target_dims.get(region_name, semantic_vectors.shape[-1])

        if region_name in self.diffusion_projections:
            projected = self.diffusion_projections[region_name](semantic_vectors)
        else:
            projected = semantic_vectors

        gate = torch.sigmoid(self.diffusion_gates.get(region_name, torch.tensor(0.05)))  # 感觉皮层扩散强度较低

        # 注入到感觉皮层
        if hasattr(sensory_cortex, "inject_semantic"):
            sensory_cortex.inject_semantic(projected * gate)

        diffusion_loss = F.mse_loss(
            projected.mean(dim=(0, 1)),
            torch.zeros(target_dim, device=projected.device),
        ) * gate

        self.stats["region_diffusions"][region_name] = self.stats["region_diffusions"].get(region_name, 0) + 1
        return diffusion_loss

    def diffuse_all(
        self,
        semantic_vectors: torch.Tensor,
        brain_regions: Dict[str, nn.Module],
        step: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """执行全脑参数扩散

        Args:
            semantic_vectors: 语义向量
            brain_regions: 脑区字典 {region_name: module}
            step: 当前训练步数

        Returns:
            各脑区扩散损失字典
        """
        # 检查是否到达扩散间隔
        if step % self.diffusion_interval != 0 and step > 0:
            return {}

        diffusion_losses = {}

        for region_name, region_module in brain_regions.items():
            if region_name not in self.target_dims:
                continue

            if region_name == "cognitive_matrix":
                loss = self.diffuse_to_cognitive_matrix(semantic_vectors, region_module, region_name)
            elif region_name == "multimodal_alignment":
                loss = self.diffuse_to_multimodal_alignment(semantic_vectors, region_module, region_name)
            elif region_name == "world_model":
                loss = self.diffuse_to_world_model(semantic_vectors, region_module, region_name)
            elif region_name in ["visual_cortex", "auditory_cortex"]:
                loss = self.diffuse_to_sensory_cortex(semantic_vectors, region_module, region_name)
            else:
                # 通用扩散
                target_dim = self.target_dims[region_name]
                if region_name in self.diffusion_projections:
                    projected = self.diffusion_projections[region_name](semantic_vectors)
                else:
                    projected = semantic_vectors
                gate = torch.sigmoid(self.diffusion_gates.get(region_name, torch.tensor(0.1)))
                loss = F.mse_loss(
                    projected.mean(dim=(0, 1)),
                    torch.zeros(target_dim, device=projected.device),
                ) * gate
                self.stats["region_diffusions"][region_name] = self.stats["region_diffusions"].get(region_name, 0) + 1

            diffusion_losses[region_name] = loss

        self.stats["total_diffusions"] += 1
        self.stats["total_diffusion_loss"] += sum(loss.item() for loss in diffusion_losses.values())

        return diffusion_losses

    # ── [P846] 多语义流扩散 ────────────────────────────────────────────────
    def diffuse_multi_stream(
        self,
        semantic_streams: Dict[str, torch.Tensor],
        brain_regions: Dict[str, nn.Module],
        step: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """[P846] 多语义流扩散：每流独立投影 + 门控，逐 (stream,region) 算损失。

        对齐 P821 B 探针 MultiStreamDiffusionEngine：把单源
        (batch["standard_hidden_states"]) 扩为多源进链——DeepSeek 系 + Qwen 系
        各自投影进 diffused 流。跨族污染隔离由 allowed_regions 构造保证
        （某流不在另一流族的脑区建投影键，物理无法跨族投影）。

        Args:
            semantic_streams: {stream_name: [batch, seq, stream_dim] 语义张量}
            brain_regions: 脑区字典 {region_name: module}
            step: 当前训练步数

        Returns:
            {"{stream}::{region}": loss}；同时更新 self.last_multi_diagnostics
            （EMA 门控 / underperforming / monopoly_share）。
        """
        if not self.multi_projections:
            return {}
        if step % self.diffusion_interval != 0 and step > 0:
            return {}

        losses: Dict[str, torch.Tensor] = {}
        raw_gates: Dict[str, List[float]] = {s: [] for s in self.source_streams}

        for stream_name, sem in semantic_streams.items():
            if stream_name not in self.source_streams:
                continue
            # [P849] RMS 归一标定前置（P848 B 方案——根因级修法，从探针侧写回引擎 forward）
            # 真实 GGUF embedding 范数远大于 randn（qwen mean-vector 248.07 / deepseek 75.26
            # vs randn ~11.3），MSE-to-zero 损失对输入范数平方敏感——P847 step0=21.89 来源。
            # 按整张量 RMS 归一到 ~1，对齐 P846 randn 尺度（step0 21.89→0.588，↓37×）。
            # 归一因子 detach（不参与反传），梯度直接流回 sem；族隔离/门控逻辑不变。
            sem = sem / (sem.detach().pow(2).mean().sqrt() + 1e-8)
            for region_name, region_module in brain_regions.items():
                key = (stream_name, region_name)
                if key not in self.multi_projections:
                    # 跨族脑区：无投影键 → 该流不投影此脑区（族隔离机制）
                    continue
                target_dim = self.target_dims[region_name]
                projected = self.multi_projections[key](sem)
                gate = torch.sigmoid(self.multi_gates[key])

                # best-effort 注入（与单源路径同语义，无 inject 方法则只算损失）
                if hasattr(region_module, "inject_semantic"):
                    region_module.inject_semantic(projected * gate)
                elif hasattr(region_module, "inject_intent"):
                    region_module.inject_intent(projected * gate)
                elif hasattr(region_module, "inject_concept"):
                    region_module.inject_concept(projected * gate)

                loss = F.mse_loss(
                    projected.mean(dim=(0, 1)),
                    torch.zeros(target_dim, device=projected.device),
                ) * gate
                losses[f"{stream_name}::{region_name}"] = loss
                raw_gates[stream_name].append(float(gate.item()))

        # EMA 门控追踪（复用 era_moe_gate P511 机制）
        if self.ema_tracker is not None and any(raw_gates.values()):
            mean_gates = {s: (sum(v) / len(v) if v else 0.0)
                          for s, v in raw_gates.items()}
            smoothed = self.ema_tracker.update(mean_gates)
            self.last_multi_diagnostics = {
                "raw_gate_mean": mean_gates,
                "smoothed_gate": smoothed,
                "evaluate": self.ema_tracker.evaluate(),
                "monopoly_share": self.ema_tracker.monopoly_share(),
            }

        self.stats["total_diffusions"] += 1
        if losses:
            self.stats["total_diffusion_loss"] += sum(
                l.item() for l in losses.values())
        return losses

    def get_multi_stream_param_count(self) -> int:
        """[P846] 多语义流新增可训练参数量（投影+门控，用于显存增量估算）。"""
        n = 0
        for proj in self.multi_projections.values():
            n += sum(p.numel() for p in proj.parameters())
        for g in self.multi_gates.values():
            n += g.numel()
        return n

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数（投影层和门控，含 [P846] 多语义流）"""
        params = []
        for proj in self.diffusion_projections.values():
            params.extend(proj.parameters())
        for gate in self.diffusion_gates.values():
            params.append(gate)
        for proj in self.multi_projections.values():
            params.extend(proj.parameters())
        for gate in self.multi_gates.values():
            params.append(gate)
        return params

    def get_stats(self) -> Dict[str, Any]:
        """获取扩散统计"""
        return {
            "total_diffusions": self.stats["total_diffusions"],
            "region_diffusions": self.stats["region_diffusions"].copy(),
            "total_diffusion_loss": self.stats["total_diffusion_loss"],
            "avg_diffusion_loss": (
                self.stats["total_diffusion_loss"] / max(self.stats["total_diffusions"], 1)
            ),
        }

    def summary(self) -> str:
        """获取扩散引擎摘要"""
        lines = ["=== 参数扩散引擎摘要 ==="]
        lines.append(f"源维度: {self.source_dim}")
        lines.append(f"目标脑区: {list(self.target_dims.keys())}")
        lines.append(f"扩散强度: {self.diffusion_strength}")
        lines.append(f"扩散间隔: {self.diffusion_interval}步")
        lines.append(f"总扩散次数: {self.stats['total_diffusions']}")
        lines.append(f"总扩散损失: {self.stats['total_diffusion_loss']:.4f}")
        for region, count in self.stats["region_diffusions"].items():
            lines.append(f"  {region}: {count}次")
        if self.source_streams:
            lines.append(
                f"[P846] 多语义流: {len(self.source_streams)} 流 "
                f"{list(self.source_streams.keys())}, "
                f"{len(self.multi_projections)} 个 (stream,region) 投影对, "
                f"新增参数={self.get_multi_stream_param_count()}")
        return "\n".join(lines)
