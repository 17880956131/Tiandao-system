# -*- coding: utf-8 -*-
"""跨架构投影层 — 源架构 hidden_dim → 天道目标 hidden_dim 的自适应投影

当预训练权重的 hidden_dim 与 SelfAssemblingModel 的 d_model 不匹配时，
通过 nn.Linear 投影层进行维度适配。投影层参数注册为可训练（硬约束 L13），
参与后续统一训练的梯度流动，不是冻结的。

典型场景：
  - Qwen-1.5B  hidden_dim=896  → 天道 d_model=1024 → proj(896, 1024)
  - Llama-7B   hidden_dim=4096 → 天道 d_model=1024 → proj(4096, 1024)
  - Mistral-7B hidden_dim=4096 → 天道 d_model=1024 → proj(4096, 1024)
  - GPT-2-small hidden_dim=768 → 天道 d_model=1024 → proj(768, 1024)
  - Gemma-2B   hidden_dim=2048 → 天道 d_model=1024 → proj(2048, 1024)

投影策略：
  1. 权重矩阵 [source_dim, target_dim_in] → [target_dim, target_dim_in]
     通过 Linear(source_dim, target_dim, bias=False) 左乘投影
  2. 维度一致时返回近似恒等映射（eye_ 初始化）
  3. 维度不一致时 Kaiming 均匀初始化

硬约束合规：
  - L13: 投影层不冻结，注册到 _auto_trainables 参与梯度流
  - L22: W_I 不注入外部权重 — 投影层只处理外部权重矩阵，不触碰 W_I
  - L36: n_layers 不受投影层影响（上游已裁剪）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

_logger = logging.getLogger("CrossArchProj")

# 天道默认目标维度（当 model 未提供时用此兜底）
_DEFAULT_TARGET_DIM = 1024


class CrossArchitectureProjection:
    """跨架构投影层管理器 — 按 (source_dim → target_dim) 对创建和管理投影层。

    设计要点：
      1. 延迟创建：首次遇到 shape 不匹配时才创建投影层
      2. 缓存复用：同一 (source_dim, target_dim) 对只创建一个投影层
      3. 可训练：投影层参数注册到 _auto_trainables，参与梯度流
      4. 不依赖 torch 导入时可用（torch 在需要时才导入）
    """

    def __init__(self, target_dim: int = _DEFAULT_TARGET_DIM):
        """初始化投影层管理器。

        Args:
            target_dim: 天道目标 hidden_dim（通常 = SelfAssemblingModel.d_model）
        """
        self.target_dim = int(target_dim)
        # _projections: {(source_dim, target_dim, param_suffix): nn.Linear}
        self._projections: Dict[Tuple[int, int, str], Any] = {}
        # _auto_trainables 引用（由外部 set 后用于注册）
        self._auto_trainables: Optional[Dict[str, Any]] = None
        # 统计
        self.stats = {
            "projections_created": 0,
            "projections_reused": 0,
            "tensors_projected": 0,
            "tensors_skipped_same_dim": 0,
            "tensors_truncated_padded": 0,
        }

    def set_auto_trainables(self, auto_trainables: Dict[str, Any]) -> None:
        """绑定 _auto_trainables 字典，投影层创建后自动注册到此。"""
        self._auto_trainables = auto_trainables

    def needs_projection(self, source_shape: tuple, target_shape: tuple) -> bool:
        """判断给定权重是否需要投影。

        投影条件：权重的行数（dim 0）≠ 目标行数，且列数一致或可广播。
        典型情况：
          - source [896, 896] → target [1024, 1024]：需投影 dim 0
          - source [896, 896] → target [896, 896]：不需投影
          - source [151646, 896] → target [50000, 1024]：vocab+dim 都不同，
            vocab 适配由上游处理，这里只看 hidden_dim

        Args:
            source_shape: 源权重 shape
            target_shape: 目标参数 shape

        Returns:
            True if projection needed
        """
        if len(source_shape) < 1 or len(target_shape) < 1:
            return False
        # 主要看 dim 0（hidden_dim 方向）
        source_dim = int(source_shape[0])
        target_dim = int(target_shape[0])
        return source_dim != target_dim

    def project_weight(
        self,
        weight: Any,
        target_shape: tuple,
        param_name: str = "",
        source_arch: str = "unknown",
        param_suffix: str = "",
    ) -> Any:
        """对单个权重张量执行投影。

        如果 source_dim == target_dim，直接返回原权重（不投影）。
        否则创建/复用投影层并执行投影。

        Args:
            weight: 源权重（numpy array 或 torch.Tensor）
            target_shape: 目标参数 shape
            param_name: 参数名（用于日志和注册 key）
            source_arch: 源架构族名（用于注册 key 的可读性）
            param_suffix: 参数后缀（直接指定，优先于从param_name提取）

        Returns:
            投影后的权重（与输入同类型：numpy → numpy, torch → torch）
        """
        if not self.needs_projection(weight.shape, target_shape):
            self.stats["tensors_skipped_same_dim"] += 1
            return weight

        source_dim = int(weight.shape[0])
        target_dim = int(target_shape[0])

        # [P315-修复] 大维度参数（如词表embedding）使用截断/填充，避免全连接投影导致内存溢出
        MAX_PROJ_DIM = 4096
        if source_dim > MAX_PROJ_DIM or target_dim > MAX_PROJ_DIM:
            self.stats["tensors_truncated_padded"] += 1
            _logger.info(
                "[CrossArchProj] 大维度参数使用截断/填充: %s(%d→%d)",
                param_name, source_dim, target_dim,
            )
            return self._truncate_or_pad(weight, target_shape)

        # 参数后缀：用于区分不同参数的投影层
        # 例如 q_proj / k_proj / v_proj / o_proj / gate_proj / up_proj / down_proj
        if param_suffix:
            suffix = param_suffix
        else:
            suffix = self._extract_param_suffix(param_name)

        proj_key = (source_dim, target_dim, suffix)
        proj_layer = self._projections.get(proj_key)

        if proj_layer is None:
            proj_layer = self._create_projection(
                source_dim, target_dim, suffix, source_arch,
            )
            self._projections[proj_key] = proj_layer
            self.stats["projections_created"] += 1
            _logger.info(
                "[CrossArchProj] 创建投影层: %s(%d→%d) suffix=%s arch=%s",
                param_name, source_dim, target_dim, suffix, source_arch,
            )
        else:
            self.stats["projections_reused"] += 1

        # 执行投影
        result = self._apply_projection(proj_layer, weight, source_dim, target_dim)
        self.stats["tensors_projected"] += 1
        return result

    def _extract_param_suffix(self, param_name: str) -> str:
        """从参数名中提取后缀，用于区分不同参数的投影层。

        例如：
          transformer.layers.0.self_attn.q_proj.weight → q_proj
          transformer.layers.0.mlp.gate_proj.weight → gate_proj
          embedding.weight → embedding
          transformer.norm.weight → norm
        """
        if not param_name:
            return "default"
        # 去掉 .weight / .bias 后缀
        clean = param_name.replace(".weight", "").replace(".bias", "")
        parts = clean.split(".")
        # 取最后一个有意义的部分
        for part in reversed(parts):
            if part not in ("weight", "bias", "0", "1", "2", "3", "4", "5"):
                return part
        return "default"

    def _create_projection(
        self,
        source_dim: int,
        target_dim: int,
        suffix: str,
        source_arch: str,
    ) -> Any:
        """创建单个投影层 (nn.Linear)。

        初始化策略：
          - source_dim == target_dim: 近似恒等映射（eye_）
          - source_dim < target_dim:  零填充 + Kaiming 补充维度
          - source_dim > target_dim:  Kaiming 均匀初始化（降维）
        """
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            _logger.warning("[CrossArchProj] torch 不可用，投影层降级为 numpy 占位")
            return None

        # 验证 nn.Linear 是否真正可用（防止 stub 环境）
        try:
            proj = nn.Linear(source_dim, target_dim, bias=False)
            # 触发一次真实调用验证不是 stub
            _test_w = proj.weight
            if not hasattr(_test_w, "shape") or not callable(getattr(_test_w, "size", None)):
                raise TypeError("nn.Linear 返回值不像是真实张量（可能 torch.nn 为 stub）")
        except TypeError:
            _logger.warning("[CrossArchProj] torch.nn.Linear 不可用（stub 环境），降级为 numpy 投影")
            return None

        try:
            if source_dim == target_dim:
                torch.nn.init.eye_(proj.weight)
            elif source_dim < target_dim:
                with torch.no_grad():
                    w = torch.zeros(target_dim, source_dim)
                    w[:source_dim, :source_dim] = torch.eye(source_dim)
                    if target_dim > source_dim:
                        extra = torch.empty(target_dim - source_dim, source_dim)
                        torch.nn.init.kaiming_uniform_(extra, a=5 ** 0.5)
                        w[source_dim:, :] = extra
                    proj.weight.data = w
            else:
                torch.nn.init.kaiming_uniform_(proj.weight, a=5 ** 0.5)
        except Exception:
            _logger.warning("[CrossArchProj] 投影层初始化失败，使用默认随机初始化", exc_info=True)

        # 注册到 _auto_trainables（硬约束 L13：投影层不冻结）
        if self._auto_trainables is not None:
            reg_key = f"proj_{source_arch}_{source_dim}_to_{target_dim}_{suffix}"
            self._auto_trainables[reg_key] = proj
            _logger.info(
                "[CrossArchProj] 投影层注册为可训练参数: %s (shape=%s)",
                reg_key, tuple(proj.weight.shape),
            )

        return proj

    def _apply_projection(
        self,
        proj_layer: Any,
        weight: Any,
        source_dim: int,
        target_dim: int,
    ) -> Any:
        """执行投影：weight @ proj.weight^T 或 proj(weight)。

        对于 2D 权重 [source_dim, inner_dim]：
          投影后 = proj.weight @ weight  → [target_dim, inner_dim]

        对于 1D 权重 [source_dim]（如 bias / norm）：
          投影后 = proj.weight @ weight  → [target_dim]
        """
        if proj_layer is None:
            # torch 不可用或 nn.Linear 为 stub → numpy 降级投影
            return self._numpy_fallback_project(weight, source_dim, target_dim)

        # 判断输入类型
        is_numpy = not hasattr(weight, "device")  # numpy array 没有 .device

        if is_numpy:
            try:
                import torch
                weight_t = torch.from_numpy(np.asarray(weight, dtype=np.float32))
                # 验证 from_numpy 返回的是真实张量（不是 stub）
                if not hasattr(weight_t, "dim") or not callable(weight_t.dim):
                    raise TypeError("torch.from_numpy 返回值不是真实张量")
                with torch.no_grad():
                    if weight_t.dim() == 2:
                        projected = proj_layer(weight_t.t()).t()
                    elif weight_t.dim() == 1:
                        projected = proj_layer(weight_t)
                    else:
                        original_shape = weight_t.shape
                        flat = weight_t.reshape(-1, source_dim)
                        projected = proj_layer(flat)
                        projected = projected.reshape(target_dim, *original_shape[1:])
                return projected.numpy()
            except (TypeError, AttributeError, RuntimeError):
                # torch 不可用或 stub 环境 → numpy 降级
                return self._numpy_fallback_project(weight, source_dim, target_dim)
        else:
            # torch.Tensor 直接投影
            try:
                import torch
                with torch.no_grad():
                    # [P314-修复] 确保权重和投影层在同一设备
                    weight_device = weight.device
                    proj_device = next(proj_layer.parameters()).device
                    if weight_device != proj_device:
                        weight = weight.to(proj_device)
                    if weight.dim() == 2:
                        projected = proj_layer(weight.t()).t()
                    elif weight.dim() == 1:
                        projected = proj_layer(weight)
                    else:
                        original_shape = weight.shape
                        flat = weight.reshape(-1, source_dim)
                        projected = proj_layer(flat)
                        projected = projected.reshape(target_dim, *original_shape[1:])
                return projected
            except (AttributeError, RuntimeError):
                return self._numpy_fallback_project(
                    weight.cpu().numpy() if hasattr(weight, "cpu") else np.asarray(weight),
                    source_dim, target_dim,
                )

    def _numpy_fallback_project(
        self, weight: Any, source_dim: int, target_dim: int,
    ) -> Any:
        """torch 不可用时的 numpy 降级投影（简单截断/零填充）。"""
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim == 2:
            result = np.zeros((target_dim, w.shape[1]), dtype=np.float32)
            copy_dim = min(source_dim, target_dim)
            result[:copy_dim, :] = w[:copy_dim, :]
            return result
        elif w.ndim == 1:
            result = np.zeros(target_dim, dtype=np.float32)
            copy_dim = min(source_dim, target_dim)
            result[:copy_dim] = w[:copy_dim]
            return result
        return w

    def project_state_dict(
        self,
        state_dict: Dict[str, Any],
        target_state_dict: Dict[str, Any],
        source_arch: str = "unknown",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """对整个 state_dict 执行投影适配。

        遍历 state_dict 中的每个权重，如果目标模型中有对应 key 且 shape 不匹配，
        则通过投影层适配。投影后的权重替换原值。

        Args:
            state_dict: 源权重字典（GGUF 提取 + 映射后）
            target_state_dict: 目标模型的 state_dict（用于获取目标 shape）
            source_arch: 源架构族名

        Returns:
            (projected_state_dict, projection_report)
        """
        projected_sd: Dict[str, Any] = {}
        report = {
            "total": 0,
            "matched": 0,
            "projected": 0,
            "skipped_no_target": 0,
            "skipped_same_shape": 0,
            "projection_keys": [],
        }

        for key, tensor in state_dict.items():
            if key.startswith("_"):
                continue
            report["total"] += 1

            if key not in target_state_dict:
                report["skipped_no_target"] += 1
                continue

            target_tensor = target_state_dict[key]
            target_shape = tuple(target_tensor.shape) if hasattr(target_tensor, "shape") else None
            if target_shape is None:
                report["skipped_no_target"] += 1
                continue

            source_shape = tuple(tensor.shape) if hasattr(tensor, "shape") else None
            if source_shape is None:
                continue

            if source_shape == target_shape:
                projected_sd[key] = tensor
                report["matched"] += 1
                continue

            # 检查是否需要投影（只处理 dim 0 不匹配的情况）
            if self.needs_projection(source_shape, target_shape):
                projected = self.project_weight(
                    tensor, target_shape, param_name=key, source_arch=source_arch,
                )
                projected_sd[key] = projected
                report["projected"] += 1
                report["projection_keys"].append(key)
            else:
                # dim 0 匹配但其他维度不匹配 — 不投影，交给 load_state_dict(strict=False) 处理
                projected_sd[key] = tensor
                report["matched"] += 1

        _logger.info(
            "[CrossArchProj] state_dict 投影完成: total=%d matched=%d projected=%d "
            "skipped_no_target=%d projections_created=%d reused=%d",
            report["total"], report["matched"], report["projected"],
            report["skipped_no_target"],
            self.stats["projections_created"], self.stats["projections_reused"],
        )

        return projected_sd, report

    def get_all_projections(self) -> Dict[str, Any]:
        """返回所有已创建的投影层（用于外部检查或保存）。"""
        result = {}
        for (src, tgt, suffix), layer in self._projections.items():
            key = f"proj_{src}_to_{tgt}_{suffix}"
            result[key] = layer
        return result

    def get_stats(self) -> Dict[str, Any]:
        """返回投影统计信息。"""
        return {
            **self.stats,
            "active_projections": len(self._projections),
        }

    def _truncate_or_pad(self, weight: Any, target_shape: tuple) -> Any:
        """[P315] 大维度参数使用截断/填充，避免全连接投影导致内存溢出

        适用于词表embedding等大维度参数：
        - source_dim > target_dim: 截断前target_dim行
        - source_dim < target_dim: 零填充到target_dim行

        Args:
            weight: 源权重
            target_shape: 目标shape

        Returns:
            截断/填充后的权重
        """
        import numpy as np

        source_dim = int(weight.shape[0])
        target_dim = int(target_shape[0])

        # 判断输入类型
        is_torch = hasattr(weight, "device")

        if is_torch:
            import torch
            if source_dim > target_dim:
                # 截断
                result = weight[:target_dim]
            else:
                # 零填充
                pad_shape = (target_dim - source_dim,) + weight.shape[1:]
                pad = torch.zeros(pad_shape, dtype=weight.dtype, device=weight.device)
                result = torch.cat([weight, pad], dim=0)
        else:
            # numpy
            if source_dim > target_dim:
                result = weight[:target_dim]
            else:
                pad_shape = (target_dim - source_dim,) + weight.shape[1:]
                pad = np.zeros(pad_shape, dtype=weight.dtype)
                result = np.concatenate([weight, pad], axis=0)

        return result
