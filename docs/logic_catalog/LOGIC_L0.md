# 逻辑清册 L0 层 (自动提取, 逻辑锚定物理位置)

> 由 scripts/extract_logic_inventory.py 生成 — 名字会变, 逻辑锚定在此

本层含真实逻辑连接文件: 3 个


## `registry`  [registry, ⚠孤立, 346行]
- 物理位置: `common/L0_0_adapters/hardware/registry.py`
- 完整模块路径: `common.L0_0_adapters.hardware.registry`
- 说明: HardwareRegistry — 硬件注册表 (YAML驱动, 非硬编码)
  - **class DeviceEntry** — 
  - **class DriverDef** — 
  - **class ProbeRule** — 
  - **class HardwareRegistry** — 硬件注册表 — YAML驱动, 自动扫描, 环境适配
    - `def __init__(self, config_path)` 
    - `def hal(self)` 
    - `def _load_config(self)` 
    - `def scan(self, force)` — 自动扫描所有硬件设备
    - `def _run_probe(self, probe)` 
    - `def _register_or_update(self, device_id, probe, driver_name, status)` 
    - `def set_profile(self, profile_name)` — 切换到指定环境配置 (如 'nighttime')
    - `def detect_environment(self)` — 自动检测当前环境条件并切换
    - `def get(self, identifier)` — 按 device_id 获取驱动的实际实例 (自动初始化)
    - `def get_all(self, category)` 
    - `def _instantiate_driver(self, entry)` 
    - `def register(self, device_id, category, driver, params)` 
    - ... 另 3 个方法

## `numpy_adapter`  [adapter, ⚠孤立, 150行]
- 物理位置: `common/L0_0_adapters/external/numpy_adapter.py`
- 完整模块路径: `common.L0_0_adapters.external.numpy_adapter`
- 说明: NumPy 适配器
  - **class NumPyMock** — NumPy Mock 实现
    - `def __init__(self)` 
    - `def _warn_once(self)` — 只警告一次
    - `def pi(self)` 
    - `def e(self)` 
    - `def array(self, data, **kwargs)` 
    - `def zeros(self, shape, **kwargs)` 
    - `def ones(self, shape, **kwargs)` 
    - `def mean(self, a, **kwargs)` 
    - `def std(self, a, **kwargs)` 
    - `def max(self, a, **kwargs)` 
    - `def min(self, a, **kwargs)` 
    - `def abs(self, a, **kwargs)` 
    - ... 另 7 个方法
  - `def check_numpy_available()` — 检查 NumPy 是否可用
  - `def get_numpy_install_command()` — 获取 NumPy 安装命令
  - `def enable_mock_mode()` — 启用 Mock 模式（使用标准库模拟部分 NumPy 功能）
  - `def is_mock_mode()` — 检查是否处于 Mock 模式
  - `def get_numpy()` — 获取 NumPy 模块
  - `def array(data, **kwargs)` — 创建数组
  - `def zeros(shape, **kwargs)` — 创建全0数组
  - `def ones(shape, **kwargs)` — 创建全1数组
  - `def mean(a, **kwargs)` — 计算均值
  - `def std(a, **kwargs)` — 计算标准差

## `torch_adapter`  [adapter, ⚠孤立, 125行]
- 物理位置: `common/L0_0_adapters/external/torch_adapter.py`
- 完整模块路径: `common.L0_0_adapters.external.torch_adapter`
- 说明: PyTorch 适配器
  - **class PyTorchMock** — PyTorch Mock 实现
    - `def __init__(self)` 
    - `def _warn_once(self)` — 只警告一次
    - `def float32(self)` 
    - `def float64(self)` 
    - `def int32(self)` 
    - `def int64(self)` 
    - `def tensor(self, data, **kwargs)` 
    - `def zeros(self, *size, **kwargs)` 
    - `def ones(self, *size, **kwargs)` 
    - `def randn(self, *size, **kwargs)` 
    - `def cat(self, tensors, dim)` 
    - `def stack(self, tensors, dim)` 
    - ... 另 3 个方法
  - `def check_torch_available()` — 检查 PyTorch 是否可用
  - `def get_torch_install_command()` — 获取 PyTorch 安装命令
  - `def enable_mock_mode()` — 启用 Mock 模式（使用 NumPy 模拟部分 PyTorch 功能）
  - `def is_mock_mode()` — 检查是否处于 Mock 模式
  - `def get_torch()` — 获取 PyTorch 模块
  - `def tensor(data, **kwargs)` — 创建张量
  - `def zeros(*size, **kwargs)` — 创建全0张量
  - `def ones(*size, **kwargs)` — 创建全1张量