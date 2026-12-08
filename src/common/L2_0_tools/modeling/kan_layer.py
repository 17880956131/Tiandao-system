# -*- coding: utf-8 -*-
"""
KAN 最小样条层（共享下沉原语）— Phase 10-补丁24-KAN（金字塔共享层下沉）

KANLayer 原为脑干专项（brainstem.py）内部实现，被落点1/落点2/落点4 三个 L4 业务
模块复用——按金字塔沉积架构"通用原语共享下沉"规则（PYRAMID_DEPOSITION_ARCHITECTURE：
L2 工具层=工具函数共享下沉；纯算法/零外部依赖/数学核心优先下沉），下沉至 L2 工具层
modeling/ 下，消除 L4→L4 同层依赖（改为 L4→L2 合法向下依赖）。

KAN = Kolmogorov-Arnold Network 的最小样条实现：
  - 边上为可学习单变量三角样条基（B-spline），节点只求和——与 MLP"固定激活+可学习
    线性权重"相反
  - 每输入维一条样条曲线 = 可读增益/贡献曲线（可解释性）
  - 纯 numpy 零 torch 依赖（torch 张量场景由调用方转换），供小维度（≤8 维）
    调节/预测函数使用；大词表/大图场景不适用（明确不做）

API：
  - __init__(in_dim, n_grid, seed)：in_dim 输入维数 / n_grid 样条控制点数
  - predict(x)：样条输出 Σ_i Σ_k coef[i,k]·b_ik(x_i)
  - fit(x, y, lr, iters)：轻量梯度下降拟合（无需 autograd）
  - explain()：每输入维的样条控制点曲线（可读增益曲线）

KANTorchLayer（治理收尾 v1.2.0 追加，用户指令"KANLayer torch 化进 e2e 梯度"）：
  - torch.nn.Module 版，coef 为 nn.Parameter，forward 可微分进 autograd
  - 与 KANLayer 同一样条结构（三角基 + 控制点加权），numpy 版为离线拟合/可解释
    （预测/调节场景），torch 版为端到端训练内联（e2e 梯度场景）——分工不重复
  - 可选 out_dim 输出投影（标量映射 out_dim=1；语义→嵌入映射 out_dim=D）
"""
from __future__ import annotations

from typing import Any, Dict

import torch


class KANLayer:
    """最小样条层：x∈[0,1]^d → 每输入维三角样条基展开 → 控制点系数加权求和

    - 纯 numpy 无 torch 依赖，供小维度调节函数使用；每维一条样条曲线=可读增益曲线
    - fit(x, y, lr, iters)：轻量梯度下降拟合（无需 autograd）
    """

    def __init__(self, in_dim: int = 1, n_grid: int = 8, seed: int = 42):
        import numpy as np
        self.in_dim = max(1, int(in_dim))
        self.n_grid = max(3, int(n_grid))
        self._rng = np.random.default_rng(seed)
        self.grid = np.linspace(0.0, 1.0, self.n_grid)
        self.coef = self._rng.normal(0.0, 0.1, (self.in_dim, self.n_grid))

    def _basis(self, x: Any) -> Any:
        """三角样条基：b_ik(x) = max(0, 1 - |x_i - g_k| / spacing)"""
        import numpy as np
        x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
        spacing = float(self.grid[1] - self.grid[0])
        diff = np.abs(x[..., :, None] - self.grid[None, :])
        return np.clip(1.0 - diff / spacing, 0.0, 1.0)

    def predict(self, x: Any) -> Any:
        """样条输出：Σ_i Σ_k coef[i,k]·b_ik(x_i) → (...,)"""
        import numpy as np
        b = self._basis(x)  # (..., in_dim, grid)
        return np.sum(b * self.coef, axis=(-1, -2))

    def fit(self, x: Any, y: Any, lr: float = 0.05, iters: int = 200) -> Dict[str, float]:
        """轻量拟合：最小化 (y - Σcoef·b)² 对控制点系数的梯度下降"""
        import numpy as np
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        b = self._basis(x)  # (N, in_dim, grid)
        loss_first = float(np.mean((self.predict(x) - y) ** 2))
        for _ in range(int(iters)):
            pred = np.sum(b * self.coef, axis=(-1, -2))  # (N,)
            grad = 2.0 * np.tensordot((pred - y), b, axes=(0, 0)) / max(len(x), 1)
            self.coef -= lr * grad
        return {"loss_first": loss_first,
                "loss_last": float(np.mean((self.predict(x) - y) ** 2))}

    def explain(self) -> Dict[str, Any]:
        """可解释输出：每输入维的样条控制点（增益曲线采样点）"""
        import numpy as np
        xs = list(self.grid)
        curves = []
        for i in range(self.in_dim):
            xi = np.full((1, self.in_dim), 0.5)
            col = []
            for v in xs:
                xi[0, i] = v
                col.append(float(self.predict(xi)[0]))
            curves.append(col)
        return {"grid": xs, "curves": curves, "in_dim": self.in_dim,
                "n_grid": self.n_grid}


class KANTorchLayer(torch.nn.Module):
    """torch 化 KAN 样条层 — 进 e2e autograd（治理收尾 v1.2.0，用户指令）

    与 numpy KANLayer 同一样条结构（三角基 + 控制点系数），但：
      - coef 为 nn.Parameter → forward 可微分，参与 e2e loss 反向传播
      - 可选 out_dim：标量映射（out_dim=1）/ 语义→嵌入映射（out_dim=D）
      - explain() 保持 numpy 兼容（detach → numpy 采样）

    e2e 用法（e2e_language_bridge）：
      kan = KANTorchLayer(in_dim=d_model, out_dim=d_model)
      pred = kan(sem_vec)                    # (B,D) 可解释映射
      loss += w * MSE(pred, target_embed)     # KAN 参数收梯度
    """

    def __init__(self, in_dim: int = 1, n_grid: int = 8,
                 out_dim: int = 1, seed: int = 42):
        super().__init__()
        self.in_dim = max(1, int(in_dim))
        self.n_grid = max(3, int(n_grid))
        self.out_dim = max(1, int(out_dim))
        # [P404] 从DeviceAdapter读generator！不要自己创建！
        from common.L2_0_tools.device.device_adapter import DeviceAdapter
        gen = DeviceAdapter.get_instance().get_generator(seed=int(seed))
        self.register_buffer("grid", torch.linspace(0.0, 1.0, self.n_grid))
        self.coef = torch.nn.Parameter(
            (torch.randn(self.in_dim, self.n_grid, self.out_dim,
                         generator=gen) * 0.1))
        self._last_explain: Dict[str, Any] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (..., in_dim) → (..., out_dim)：三角基展开 → 控制点加权求和"""
        xc = x.clamp(0.0, 1.0)
        spacing = self.grid[1] - self.grid[0]
        diff = torch.abs(xc.unsqueeze(-1) - self.grid)  # (..., in_dim, grid)
        basis = torch.clamp(1.0 - diff / spacing, 0.0, 1.0)
        return torch.einsum("...ik,iko->...o", basis, self.coef)

    def compute_loss(self, x: torch.Tensor,
                     target: torch.Tensor) -> torch.Tensor:
        """e2e 辅助损失：MSE(KAN(x), target) — 可反向传播"""
        return torch.nn.functional.mse_loss(self.forward(x), target)

    def explain(self) -> Dict[str, Any]:
        """可解释输出（numpy 兼容）：每输入维样条控制点曲线"""
        import numpy as np
        with torch.no_grad():
            grid = self.grid.cpu().numpy()
            coef = self.coef.detach().cpu().numpy()
        curves = []
        for i in range(self.in_dim):
            # 该维扫描 grid，其余维取中值 → 输出曲线（out_dim>1 取首输出通道）
            cols = []
            for v in grid:
                one_hot = np.full((self.in_dim,), 0.5)
                one_hot[i] = v
                xs = np.clip(one_hot, 0.0, 1.0)
                spacing = grid[1] - grid[0]
                b = np.clip(1.0 - np.abs(xs[:, None] - grid[None, :])
                            / spacing, 0.0, 1.0)
                cols.append(float(np.sum(b * coef[:, :, 0])))
            curves.append(cols)
        return {"grid": list(grid), "curves": curves,
                "in_dim": self.in_dim, "n_grid": self.n_grid}


__all__ = ["KANLayer", "KANTorchLayer"]
