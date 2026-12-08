"""PyTorch 数学后端实现（P714 数学内核解耦专项）。

本文件允许 import torch / torch.nn.functional。
所有数值统一使用 float32，便于和 Numpy 后端对齐到 1e-5。

作者：徐源泽（17880） + AI 辅助
创建日期：2026-10-15
"""

from typing import Any, Optional

import torch
import torch.nn.functional as F

from common.L5_0_core.math.backend_base import MathBackend


_DTYPE_MAP = {
    "float32": torch.float32,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
}


class PyTorchBackend(MathBackend):
    """基于 PyTorch 的数学后端。"""

    def __init__(self) -> None:
        # autograd / 优化器状态（P714 第十二步补充）
        self._params = []           # 所有 make_parameter 创建的参数（扁平）
        self._param_groups = []      # [(params_list, lr), ...]
        self._optimizer = None       # torch.optim.SGD 实例

    # ------------------------------------------------------------------
    # autograd
    # ------------------------------------------------------------------
    def make_parameter(self, data: Any, requires_grad: bool = True) -> Any:
        t = torch.as_tensor(data, dtype=torch.float32)
        t.requires_grad_(requires_grad)
        return t

    def backward(self, loss: Any, loss_fn: Optional[callable] = None) -> None:
        # loss_fn 仅 NumPy 后端使用，PyTorch 直接用 autograd
        loss.backward()

    def zero_grad(self) -> None:
        for p in self._params:
            p.grad = None

    # ------------------------------------------------------------------
    # 优化器
    # ------------------------------------------------------------------
    def add_param_group(self, params: list, lr: float) -> None:
        params = list(params)
        self._params.extend(params)
        self._param_groups.append((params, float(lr)))
        # 用所有 group 重建 SGD（支持多组不同 lr）
        param_groups = [{"params": ps, "lr": lr_} for (ps, lr_) in self._param_groups]
        self._optimizer = torch.optim.SGD(param_groups)

    def step(self) -> None:
        if self._optimizer is None:
            raise RuntimeError("PyTorchBackend.step() called before add_param_group()")
        self._optimizer.step()

    # ------------------------------------------------------------------
    # 设备
    # ------------------------------------------------------------------
    def to_device(self, tensor: Any, device: str) -> Any:
        return tensor.to(device)

    def get_device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # 矩阵
    # ------------------------------------------------------------------
    def matmul(self, a: Any, b: Any) -> Any:
        return torch.matmul(a, b)

    def add(self, a: Any, b: Any) -> Any:
        return torch.add(a, b)

    def mul(self, a: Any, b: Any) -> Any:
        return torch.mul(a, b)

    def transpose(self, a: Any, dim0: int = -1, dim1: int = -2) -> Any:
        return torch.transpose(a, dim0, dim1)

    def reshape(self, a: Any, shape: tuple) -> Any:
        return torch.reshape(a, shape)

    # ------------------------------------------------------------------
    # 激活
    # ------------------------------------------------------------------
    def relu(self, x: Any) -> Any:
        return F.relu(x)

    def sigmoid(self, x: Any) -> Any:
        return torch.sigmoid(x)

    def softmax(self, x: Any, axis: int = -1) -> Any:
        return F.softmax(x, dim=axis)

    def tanh(self, x: Any) -> Any:
        return torch.tanh(x)

    # ------------------------------------------------------------------
    # 损失
    # ------------------------------------------------------------------
    def cross_entropy(self, pred: Any, target: Any) -> Any:
        """交叉熵：log_softmax + nll_loss，与 numpy 后端口径一致。

        pred: (batch, classes) logits
        target: (batch,) class indices (torch.long)
        """
        log_prob = F.log_softmax(pred, dim=-1)
        # nll_loss 期望 target 为 long
        return F.nll_loss(log_prob, target.long())

    def mse(self, pred: Any, target: Any) -> Any:
        return torch.mean((pred - target) ** 2)

    def l1(self, pred: Any, target: Any) -> Any:
        return torch.mean(torch.abs(pred - target))

    # ------------------------------------------------------------------
    # 张量转换
    # ------------------------------------------------------------------
    def to_tensor(self, x: Any, dtype: Optional[str] = "float32") -> Any:
        torch_dtype = _DTYPE_MAP.get(dtype, torch.float32)
        return torch.as_tensor(x, dtype=torch_dtype)

    def from_tensor(self, x: Any) -> Any:
        return x.detach().cpu().numpy()

    def get_backend_name(self) -> str:
        return "pytorch"
