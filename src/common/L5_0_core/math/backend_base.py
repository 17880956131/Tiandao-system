"""数学后端抽象基类（P714 数学内核解耦专项）。

本模块是纯抽象接口层，**绝对禁止 import torch / numpy**。
所有张量类型标注使用 typing.Any，具体类型由后端实现决定。

设计目标：
    算法层只面向 MathBackend 编程，不直接依赖 PyTorch / NumPy。
    未来切换后端（CPU 无 GPU 跑 NumPy，或其他硬件加速库）只需新增一个
    MathBackend 的子类并通过工厂 get_math_backend 选择。

作者：徐源泽（17880） + AI 辅助
创建日期：2026-10-15
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class MathBackend(ABC):
    """数学后端统一抽象基类。

    所有方法只声明签名与 docstring，不写实现。
    张量类型统一用 Any，避免在接口层引入具体计算库依赖。
    """

    # ------------------------------------------------------------------
    # 矩阵运算
    # ------------------------------------------------------------------
    @abstractmethod
    def matmul(self, a: Any, b: Any) -> Any:
        """矩阵乘法 a @ b。"""

    @abstractmethod
    def add(self, a: Any, b: Any) -> Any:
        """逐元素加法 a + b（支持广播）。"""

    @abstractmethod
    def mul(self, a: Any, b: Any) -> Any:
        """逐元素乘法 a * b（支持广播）。"""

    @abstractmethod
    def transpose(self, a: Any, dim0: int = -1, dim1: int = -2) -> Any:
        """交换两个维度（默认交换最后两维）。"""

    @abstractmethod
    def reshape(self, a: Any, shape: tuple) -> Any:
        """重塑张量形状。"""

    # ------------------------------------------------------------------
    # 激活函数
    # ------------------------------------------------------------------
    @abstractmethod
    def relu(self, x: Any) -> Any:
        """ReLU: max(0, x)。"""

    @abstractmethod
    def sigmoid(self, x: Any) -> Any:
        """Sigmoid: 1 / (1 + exp(-x))。"""

    @abstractmethod
    def softmax(self, x: Any, axis: int = -1) -> Any:
        """Softmax，沿指定 axis 归一化为概率分布（数值稳定实现）。"""

    @abstractmethod
    def tanh(self, x: Any) -> Any:
        """双曲正切 tanh(x)。"""

    # ------------------------------------------------------------------
    # 损失函数
    # ------------------------------------------------------------------
    @abstractmethod
    def cross_entropy(self, pred: Any, target: Any) -> Any:
        """交叉熵损失。

        pred: 形状 (batch, classes) 的**未归一化 logits**（或概率分布，
              两种后端必须口径一致）。
        target: 形状 (batch,) 的 class indices（整数类别下标）。
        返回: 标量损失，对 batch 取均值。
        实现口径: log_softmax(pred, axis=-1) 然后取 target 对应位置取负对数求均值。
        """

    @abstractmethod
    def mse(self, pred: Any, target: Any) -> Any:
        """均方误差损失 mean((pred - target)^2)。"""

    @abstractmethod
    def l1(self, pred: Any, target: Any) -> Any:
        """平均绝对误差 mean(|pred - target|)。"""

    # ------------------------------------------------------------------
    # 张量转换与元信息
    # ------------------------------------------------------------------
    @abstractmethod
    def to_tensor(self, x: Any, dtype: Optional[str] = "float32") -> Any:
        """把 Python list / numpy array 等转换为后端张量。"""

    @abstractmethod
    def from_tensor(self, x: Any) -> Any:
        """把后端张量转回为 numpy array（或纯 Python 结构），便于跨后端对齐。"""

    @abstractmethod
    def get_backend_name(self) -> str:
        """返回后端名字符串（如 "pytorch" / "numpy"）。"""

    # ------------------------------------------------------------------
    # autograd 自动微分（P714 第十二步补充，2026-10-16）
    # ------------------------------------------------------------------
    @abstractmethod
    def make_parameter(self, data: Any, requires_grad: bool = True) -> Any:
        """创建可训练参数。

        PyTorch 后端：返回 ``torch.as_tensor(data, dtype=torch.float32)``，
        并 ``requires_grad_(True)``，后续会被 autograd 追踪。
        NumPy 后端：返回内部 ``_NumpyParam`` 包装对象，持有 ``.data``(np.float32)
        和 ``.grad``(np.float32 零矩阵)，实现 ``__array__`` 便于参与计算。

        Args:
            data: 初始值，list / np.ndarray / 后端张量均可。
            requires_grad: 是否追踪梯度。False 等价于冻结参数。
        """

    @abstractmethod
    def backward(self, loss: Any, loss_fn: Optional[callable] = None) -> None:
        """反向传播，计算已注册参数的梯度。

        PyTorch 后端：``loss.backward()``，autograd 自动从计算图反推，
        ``loss_fn`` 参数被忽略。
        NumPy 后端：无 autograd 图，必须传入 ``loss_fn`` 闭包——它零参数、
        返回当前参数取值下的标量损失；本方法用中心有限差分
        (eps=1e-3，float32 下平衡截断/舍入误差) 逐元素数值近似梯度并写入
        ``param.grad``。

        Args:
            loss: 标量损失。PyTorch 后端使用；NumPy 后端可传 None。
            loss_fn: 仅 NumPy 后端需要，零参数 callable，重算损失。
        """

    @abstractmethod
    def zero_grad(self) -> None:
        """清零所有已注册参数的梯度。

        PyTorch 后端：遍历参数列表，``p.grad = None``。
        NumPy 后端：遍历参数，``p.grad[:] = 0``。
        """

    # ------------------------------------------------------------------
    # 优化器（SGD 语义）
    # ------------------------------------------------------------------
    @abstractmethod
    def add_param_group(self, params: list, lr: float) -> None:
        """把一组参数以学习率 ``lr`` 注册进优化器。

        PyTorch 后端：把参数并入 ``self._params`` 与 ``self._param_groups``，
        然后用 ``torch.optim.SGD`` 按所有 group 重建优化器（每次调用都重建，
        以支持多组不同 lr）。
        NumPy 后端：``self._param_groups.append((list(params), lr))``。

        Args:
            params: 参数张量列表（``make_parameter`` 返回的对象）。
            lr: 该组学习率。
        """

    @abstractmethod
    def step(self) -> None:
        """执行一步参数更新（SGD: ``p.data -= lr * p.grad``）。

        PyTorch 后端：``self._optimizer.step()``。
        NumPy 后端：遍历 ``param_groups``，对每个参数就地更新 ``p.data``。
        """

    # ------------------------------------------------------------------
    # 设备管理
    # ------------------------------------------------------------------
    @abstractmethod
    def to_device(self, tensor: Any, device: str) -> Any:
        """把张量搬到指定设备。

        PyTorch 后端：``tensor.to(device)``，device 形如 "cuda" / "cpu"。
        NumPy 后端：永远 CPU，原样返回 ``tensor``。
        """

    @abstractmethod
    def get_device(self) -> str:
        """返回当前后端默认设备字符串。

        PyTorch 后端：``"cuda" if torch.cuda.is_available() else "cpu"``。
        NumPy 后端：永远 ``"cpu"``。
        """
