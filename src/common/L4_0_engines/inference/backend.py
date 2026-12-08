"""统一 OpenVINO 推理后端

将 PyTorch 训练的模型导出为 ONNX → 编译到 Intel NPU/GPU 上执行推理。
训练走 CPU（PyTorch），推理走 NPU/GPU（OpenVINO），形成异构闭环。

核心流程：
  PyTorch nn.Module → torch.onnx.export → OpenVINO IR → compile to NPU/GPU → infer()
  训练后更新：refresh() 重新导出+编译
"""

import io
import logging
import time
from typing import Dict, Any, Optional, List, Tuple
from common.L1_0_definitions.brand import get_env_var

import numpy as np

logger = logging.getLogger(__name__)

# ── OpenVINO 可用性检测 ──
# 环境变量 TIANDAO_NO_OPENVINO=1 完全禁用 OpenVINO (沙箱限制/NPU驱动问题时使用)
import os as _os
_HAS_OPENVINO = False
_OVCore = None
if not get_env_var("NO_OPENVINO"):
    try:
        try:
            from openvino import Core as _Core
            _HAS_OPENVINO = True
            _OVCore = _Core
        except ImportError as e:
            logger.debug("backend 执行失败: %s", e)
            from openvino.runtime import Core as _Core
            _HAS_OPENVINO = True
            _OVCore = _Core
    except ImportError as e:
        logger.debug("backend 执行失败: %s", e)
else:
    logger.info("OpenVINO 已通过 TIANDAO_NO_OPENVINO=1 禁用")


def _detect_ov_devices() -> List[str]:
    """检测 OpenVINO 可用设备列表

    环境变量 TIANDAO_NO_NPU=1 / TIANDAO_NO_GPU=1 可过滤对应设备
    （沙箱限制或驱动问题时使用,避免 OpenVINO 底层访问 NPU 驱动文件）
    """
    if not _HAS_OPENVINO:
        return []
    try:
        core = _OVCore()
        devices = list(core.available_devices)
    except Exception as e:
        logger.debug("_detect_ov_devices 执行失败: %s", e)
        return []
    # 按环境变量过滤设备
    filtered = []
    for d in devices:
        du = d.upper()
        if 'NPU' in du and get_env_var("NO_NPU"):
            continue
        if 'GPU' in du and get_env_var("NO_GPU"):
            continue
        filtered.append(d)
    return filtered


def _select_inference_device() -> str:
    """自动选择最优推理设备：NPU > GPU > CPU

    环境变量:
        TIANDAO_NO_NPU=1  跳过 NPU (沙箱限制/驱动问题时使用)
        TIANDAO_NO_GPU=1  跳过 GPU
        TIANDAO_CPU_ONLY=1 强制只用 CPU
    """
    if get_env_var("CPU_ONLY"):
        return 'CPU'
    devices = _detect_ov_devices()
    # NPU 优先（低延迟推理）
    if not get_env_var("NO_NPU"):
        for d in devices:
            if 'NPU' in d.upper():
                return d
    # GPU 次之（高吞吐）
    if not get_env_var("NO_GPU"):
        for d in devices:
            if 'GPU' in d.upper():
                return d
    # CPU 兜底
    return 'CPU'


class OpenVINOBackend:
    """单个组件的 OpenVINO 推理后端

    将一个 PyTorch nn.Module 编译到 OpenVINO 设备上执行推理。

    用法：
        backend = OpenVINOBackend('thalamus', model, input_shape=(1, 128))
        output = backend.infer(input_array)
        # 训练后更新
        backend.refresh(updated_model)
    """

    def __init__(self, name: str, model, input_shape: Tuple, device: Optional[str] = None,
                 opset_version: int = 18):
        """
        Args:
            name: 组件名称（用于日志）
            model: PyTorch nn.Module（必须可导出为 ONNX）
            input_shape: 模型输入形状（不含 batch 维度，或含 batch=1）
            device: OpenVINO 设备名（如 'NPU', 'GPU', 'CPU'），None 则自动选择
            opset_version: ONNX opset 版本
        """
        self.name = name
        self.model = model
        self.input_shape = input_shape
        self.opset_version = opset_version
        self.device = device or _select_inference_device()
        self.compiled = None
        self._core = None
        self._input_names = []
        self._output_names = []
        self._compile_count = 0
        self._infer_count = 0
        self._total_infer_time = 0.0

        # ── 分片Δdiff：权重指纹 + 延迟刷新 + Δdiff分片导出 ──
        # 训练后只检测变化权重，按阈值触发刷新，避免每步全量重编译
        self._weight_fingerprints: Dict[str, str] = {}   # 上次编译时的权重指纹
        self._dirty_params: set = set()                   # 训练后标记的变化参数名
        self._pending_steps: int = 0                      # 累积未刷新的训练步数
        self._change_ratio_threshold: float = 0.10        # 变化参数比例阈值（10%）
        self._max_pending_steps: int = 10                 # 最大累积步数阈值
        self._last_delta_shard_path: Optional[str] = None # 最近一次Δdiff分片路径
        self._delta_export_count: int = 0                 # Δdiff分片导出次数

        if not _HAS_OPENVINO:
            logger.warning("[%s] OpenVINO未安装，推理降级到PyTorch CPU", name)
            self.device = 'cpu_fallback'
            return

        # [2026-08-20 运行效率 P0] torch XPU 在岗时跳过 OpenVINO 编译：
        # XPU 主图在 torch 侧（concept_decoder 等组件已按角色迁移到 XPU），
        # OpenVINO 编译（NPU/GPU/CPU）是无谓的 ONNX 导出+编译+失败降级——
        # 实测 XPU 模式下冷启动 ~108s 中大量耗在 OpenVINO 编译尝试，且 NPU
        # 编译写 %LOCALAPPDATA%\Intel\NPU\cookie 触发沙箱拦截（与 2026-08-18
        # 探测层同源教训）。跳过 → 调用方走 torch forward（组件已在目标设备），
        # 零编译开销、零 cookie 风险、设备一致。L8：探测异常保持原路径。
        # [2026-12-03 npu_pilot2] 显式 OV 请求（显式 device 参数，或 TIANDAO_FORCE_OV=1）
        # 不被 XPU 在岗守卫拦截；自动选择（device=None 且未强制）保持原行为：
        # XPU 在岗跳过 OV 编译走 torch 主图。改动可逆，默认路径行为不变。
        _explicit_ov = device is not None or bool(get_env_var("FORCE_OV"))
        try:
            import torch as _t
            if (not _explicit_ov) and bool(hasattr(_t, "xpu") and _t.xpu.is_available()):
                logger.info("[%s] torch XPU 在岗，跳过 OpenVINO 编译（走 torch 主图）",
                            name)
                self.device = 'cpu_fallback'
                return
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("__init__ 执行失败: %s", e)

        try:
            self._core = _OVCore()
            self._compile_with_fallback()
        except Exception as e:
            logger.warning("[%s] OpenVINO编译失败(%s)，降级到PyTorch CPU", name, e)
            self.device = 'cpu_fallback'

    def _compile_with_fallback(self):
        """尝试编译到最优设备，失败则逐级回退：NPU → GPU → CPU

        [2026-08-19 沙箱拦截根治] 回退链尊重环境变量过滤：TIANDAO_NO_NPU=1 /
        TIANDAO_NO_GPU=1 时对应设备不入链——否则即使 _select_inference_device
        返回 CPU，硬编码回退链仍会尝试 NPU/GPU 编译（OpenVINO 插件访问
        Intel NPU 驱动写 %LOCALAPPDATA%\\Intel\\NPU\\cookie 触发沙箱拦截，
        2026-08-18 已修探测层，本路径为独立编译回退链，需同步过滤）。
        """
        device_priority = []
        if self.device and self.device != 'CPU':
            device_priority.append(self.device)
        # 添加回退选项（按环境变量过滤：NO_NPU/NO_GPU 时对应设备不入链）
        for d in ['NPU', 'GPU', 'CPU']:
            if d not in device_priority:
                if d == 'NPU' and get_env_var("NO_NPU"):
                    continue
                if d == 'GPU' and get_env_var("NO_GPU"):
                    continue
                device_priority.append(d)

        for dev in device_priority:
            try:
                self._compile_to_device(dev)
                self.device = dev
                return
            except Exception as e:
                logger.debug("[%s] 编译到 %s 失败: %s", self.name, dev, str(e)[:120])
                continue

        # 全部失败
        logger.warning("[%s] 所有OpenVINO设备编译失败，降级到PyTorch CPU", self.name)
        self.device = 'cpu_fallback'

    def _compile_to_device(self, device: str):
        """将 PyTorch 模型导出为 ONNX 并编译到指定 OpenVINO 设备"""
        import torch

        # 确保模型在评估模式
        if hasattr(self.model, 'eval'):
            self.model.eval()

        # 构造 dummy input
        dummy = torch.randn(*self.input_shape)

        # 导出为 ONNX 字节流（固定形状，不用 dynamic_axes — NPU 不支持动态维度）
        # dynamo=False: torch>=2.13 默认走 torch.export 导出器，对含 LSTM/多输入
        # 的自定义模块常失败；传统导出器对 nn.LSTM 等算子支持更稳（实测 GPU/NPU 可编译）
        buf = io.BytesIO()
        torch.onnx.export(
            self.model, dummy, buf,
            export_params=True,
            opset_version=self.opset_version,
            input_names=['input'],
            output_names=['output'],
            dynamo=False,
        )
        buf.seek(0)

        # 读取并编译
        ov_model = self._core.read_model(buf)
        self.compiled = self._core.compile_model(ov_model, device)

        # 记录输入输出名
        self._input_names = [i.get_any_name() for i in ov_model.inputs]
        self._output_names = [o.get_any_name() for o in ov_model.outputs]

        self._compile_count += 1
        # 编译成功后刷新权重指纹快照，作为后续Δdiff比对的基准
        self._weight_fingerprints = self._compute_weight_fingerprints()
        self._dirty_params.clear()
        self._pending_steps = 0
        logger.info("[%s] OpenVINO编译成功 → %s (输入:%s 输出:%s) [第%d次编译] 指纹=%d个",
                    self.name, device, self._input_names, self._output_names,
                    self._compile_count, len(self._weight_fingerprints))

    def infer(self, input_data) -> np.ndarray:
        """在 OpenVINO 设备上执行推理

        Args:
            input_data: numpy 数组或 torch tensor

        Returns:
            numpy 数组（推理输出）
        """
        # 降级模式：直接用 PyTorch
        if self.device == 'cpu_fallback' or self.compiled is None:
            return self._infer_pytorch(input_data)

        # 转换为 numpy float32
        if hasattr(input_data, 'detach'):
            input_data = input_data.detach().cpu().numpy()
        input_data = np.asarray(input_data, dtype=np.float32)

        # 执行推理
        t0 = time.perf_counter()
        result = self.compiled([input_data])
        elapsed = time.perf_counter() - t0

        self._infer_count += 1
        self._total_infer_time += elapsed

        # 提取输出
        output = next(iter(result.values()))
        return output

    def _infer_pytorch(self, input_data) -> np.ndarray:
        """降级模式：直接用 PyTorch CPU 推理"""
        import torch
        if hasattr(self.model, 'eval'):
            self.model.eval()

        t0 = time.perf_counter()
        with torch.no_grad():
            if hasattr(input_data, 'detach'):
                output = self.model(input_data)
            else:
                output = self.model(torch.from_numpy(np.asarray(input_data, dtype=np.float32)))
        elapsed = time.perf_counter() - t0

        self._infer_count += 1
        self._total_infer_time += elapsed

        if hasattr(output, 'detach'):
            output = output.detach().cpu().numpy()
        return output

    # ═══════════════════════════════════════════
    # 分片Δdiff：权重指纹 + 延迟刷新 + Δdiff分片导出
    # ═══════════════════════════════════════════

    def _compute_weight_fingerprints(self) -> Dict[str, str]:
        """计算模型所有可训练参数的SHA1指纹

        对每个参数张量计算哈希（基于数值内容），用于检测训练后的变化。
        采用降采样哈希以降低大张量的计算开销（每stride个元素取一个）。
        """
        import hashlib
        fingerprints: Dict[str, str] = {}
        if not hasattr(self.model, 'state_dict'):
            return fingerprints
        try:
            with __import__('torch').no_grad():
                for name, param in self.model.state_dict().items():
                    if param is None:
                        continue
                    arr = param.detach().cpu().numpy()
                    # 降采样：大张量每16个元素取1个，降低哈希计算开销
                    flat = arr.reshape(-1)
                    if flat.size > 4096:
                        stride = max(flat.size // 4096, 1)
                        sampled = flat[::stride]
                    else:
                        sampled = flat
                    # 同时哈希形状和dtype，避免形状变化被忽略
                    shape_sig = f"{arr.shape}:{str(arr.dtype)}:"
                    h = hashlib.sha1(shape_sig.encode('ascii') + sampled.tobytes()).hexdigest()
                    fingerprints[name] = h
        except Exception as e:
            logger.debug("[%s] 计算权重指纹失败: %s", self.name, e)
        return fingerprints

    def _detect_delta(self) -> Tuple[set, float]:
        """检测自上次编译以来的权重变化

        Returns:
            (changed_params, change_ratio)
            changed_params: 变化的参数名集合
            change_ratio: 变化参数数量占总参数数量的比例 (0.0~1.0)
        """
        if not self._weight_fingerprints:
            # 无基准指纹，视为全部变化
            if hasattr(self.model, 'state_dict'):
                all_params = set(self.model.state_dict().keys())
                return all_params, 1.0
            return set(), 0.0

        current = self._compute_weight_fingerprints()
        if not current:
            return set(), 0.0

        changed = set()
        # 新增的参数
        for name in current:
            if name not in self._weight_fingerprints:
                changed.add(name)
            elif current[name] != self._weight_fingerprints[name]:
                changed.add(name)
        # 删除的参数（罕见，结构变化）
        for name in self._weight_fingerprints:
            if name not in current:
                changed.add(name)

        ratio = len(changed) / max(len(current), 1)
        return changed, ratio

    def mark_dirty_after_training(self) -> bool:
        """训练后标记权重变化，按阈值决定是否需要立即刷新

        Returns:
            True 表示需要立即调用 refresh_if_needed(force=False) 触发编译；
            False 表示变化轻微，可延迟刷新（推理仍用旧权重，短期可接受）。
        """
        changed, ratio = self._detect_delta()
        self._dirty_params.update(changed)
        self._pending_steps += 1

        # 触发条件1：变化参数比例超阈值
        if ratio >= self._change_ratio_threshold:
            logger.debug("[%s] Δdiff触发刷新: 变化比例=%.2f%% (阈值=%.0f%%)",
                         self.name, ratio * 100, self._change_ratio_threshold * 100)
            return True
        # 触发条件2：累积步数超阈值
        if self._pending_steps >= self._max_pending_steps:
            logger.debug("[%s] Δdiff触发刷新: 累积步数=%d (阈值=%d)",
                         self.name, self._pending_steps, self._max_pending_steps)
            return True
        # 触发条件3：dirty参数绝对数量较大（>50个）
        if len(self._dirty_params) > 50:
            logger.debug("[%s] Δdiff触发刷新: dirty参数=%d个",
                         self.name, len(self._dirty_params))
            return True

        logger.debug("[%s] Δdiff延迟刷新: dirty=%d, 比例=%.2f%%, pending=%d/%d",
                     self.name, len(self._dirty_params), ratio * 100,
                     self._pending_steps, self._max_pending_steps)
        return False

    def refresh_if_needed(self, force: bool = False) -> bool:
        """按需刷新推理后端（延迟刷新策略）

        Args:
            force: True 则强制刷新（无论阈值）

        Returns:
            True 表示本次触发了实际编译；False 表示跳过（未达阈值或force=False）
        """
        if not force and self._pending_steps == 0 and not self._dirty_params:
            return False

        if not force:
            # 未达阈值，跳过编译
            if self._pending_steps < self._max_pending_steps and \
               len(self._dirty_params) <= 50:
                # 但如果变化比例已超阈值则不跳过 — mark_dirty_after_training已判断
                # 这里是外部主动调用的兜底
                pass

        # 执行实际刷新（全量重编译，因为OpenVINO不支持权重热更新）
        ok = self.refresh()
        if ok:
            logger.info("[%s] Δdiff刷新完成: 触发编译 (force=%s, dirty=%d, pending=%d)",
                        self.name, force, len(self._dirty_params), self._pending_steps)
        return ok

    def export_delta_shard(self, directory: str) -> Optional[str]:
        """导出Δdiff分片 — 只序列化变化的权重

        用于云同步/持久化：只传输变化的权重，大幅降低流量消耗。
        输出safetensors格式，文件名含步数和变化参数数量。

        Args:
            directory: 输出目录

        Returns:
            成功则返回分片文件路径，失败返回None
        """
        import os
        try:
            from safetensors.torch import save_file
        except ImportError as e:
            logger.debug("export_delta_shard 执行失败: %s", e)
            logger.warning("[%s] safetensors未安装，无法导出Δdiff分片", self.name)
            return None

        if not self._dirty_params:
            logger.debug("[%s] 无dirty参数，跳过Δdiff导出", self.name)
            return None

        if not hasattr(self.model, 'state_dict'):
            return None

        try:
            os.makedirs(directory, exist_ok=True)
            # 只收集dirty参数的当前值
            with __import__('torch').no_grad():
                full_state = self.model.state_dict()
                delta_state = {
                    name: full_state[name].detach().cpu().clone()
                    for name in self._dirty_params
                    if name in full_state
                }
            if not delta_state:
                return None

            # 文件名: {name}_step{pending}_{count}params.safetensors
            filename = f"{self.name}_step{self._pending_steps}_{len(delta_state)}params.safetensors"
            filepath = os.path.join(directory, filename)
            save_file(delta_state, filepath)

            self._delta_export_count += 1
            self._last_delta_shard_path = filepath
            logger.info("[%s] Δdiff分片已导出: %s (%d个参数, %d步)",
                        self.name, filename, len(delta_state), self._pending_steps)
            return filepath
        except Exception as e:
            logger.warning("[%s] Δdiff分片导出失败: %s", self.name, e)
            return None

    def refresh(self, updated_model=None):
        """训练后更新推理模型（重新编译）

        Args:
            updated_model: 新的 PyTorch 模型，None 则用原有模型（重新编译）
        """
        if updated_model is not None:
            self.model = updated_model

        if self.device == 'cpu_fallback':
            if self._core is None:
                # 从未成功编译过 OpenVINO，尝试重新编译
                try:
                    self._core = _OVCore()
                    self._compile_with_fallback()
                    if self.device != 'cpu_fallback':
                        return True
                except Exception as e:
                    logger.warning("refresh 执行失败: %s", e)
            self._compile_count += 1
            logger.debug("[%s] 降级模式：模型已更新（第%d次）", self.name, self._compile_count)
            return True

        try:
            self._compile_to_device(self.device)
            return True
        except Exception as e:
            logger.warning("[%s] 模型刷新失败(%s)，尝试重新选择设备", self.name, e)
            try:
                self._compile_with_fallback()
                return self.device != 'cpu_fallback'
            except Exception as e:
                logger.warning("refresh 执行失败: %s", e)
                return False

    @property
    def stats(self) -> Dict[str, Any]:
        """推理统计信息"""
        avg_time = self._total_infer_time / max(self._infer_count, 1)
        return {
            'name': self.name,
            'device': self.device,
            'compile_count': self._compile_count,
            'infer_count': self._infer_count,
            'total_infer_time': round(self._total_infer_time, 4),
            'avg_infer_time_ms': round(avg_time * 1000, 2),
            # Δdiff统计
            'weight_fingerprint_count': len(self._weight_fingerprints),
            'dirty_param_count': len(self._dirty_params),
            'pending_steps': self._pending_steps,
            'change_ratio_threshold': self._change_ratio_threshold,
            'max_pending_steps': self._max_pending_steps,
            'delta_export_count': self._delta_export_count,
            'last_delta_shard': self._last_delta_shard_path,
        }


class InferenceDispatcher:
    """推理调度器 — 统一管理多组件的 OpenVINO 推理后端

    职责：
    1. 自动选择最优推理设备（NPU > GPU > CPU）
    2. 管理多个组件的推理后端实例
    3. 训练后自动刷新推理模型
    4. 提供统一的推理接口

    闭环流程：
      think() → dispatcher.infer('thalamus', input)  [NPU/GPU推理]
             → bridge_inference_to_training(output)  [CPU训练]
             → train_step() → 参数更新
             → dispatcher.refresh('thalamus')         [重新编译到NPU/GPU]
    """

    def __init__(self, device: Optional[str] = None):
        self.device = device or _select_inference_device()
        self._backends: Dict[str, OpenVINOBackend] = {}
        self._ov_devices = _detect_ov_devices()

        logger.info("推理调度器初始化: device=%s, OpenVINO设备=%s",
                    self.device, self._ov_devices)

    def register(self, name: str, model, input_shape: Tuple,
                 device: Optional[str] = None) -> bool:
        """注册一个组件到推理调度器

        Args:
            name: 组件名称
            model: PyTorch nn.Module
            input_shape: 输入形状
            device: 指定设备，None 则用调度器默认设备

        Returns:
            是否成功注册
        """
        if name in self._backends:
            logger.debug("[%s] 已注册，执行刷新", name)
            self._backends[name].refresh(model)
            return True

        backend = OpenVINOBackend(name, model, input_shape,
                                  device=device or self.device)
        self._backends[name] = backend
        # 注册即成功（无论 OpenVINO 还是降级到 CPU）
        return True

    def infer(self, name: str, input_data) -> Optional[np.ndarray]:
        """对指定组件执行推理

        Args:
            name: 组件名称
            input_data: 输入数据

        Returns:
            推理输出，组件不存在则返回 None
        """
        backend = self._backends.get(name)
        if backend is None:
            logger.warning("[%s] 未注册到推理调度器", name)
            return None
        return backend.infer(input_data)

    def refresh(self, name: str, updated_model=None) -> bool:
        """训练后刷新组件的推理模型（全量重编译）

        Args:
            name: 组件名称
            updated_model: 新模型，None 则用原模型重新编译

        Returns:
            是否成功
        """
        backend = self._backends.get(name)
        if backend is None:
            return False
        backend.refresh(updated_model)
        return True

    def mark_dirty(self, name: str) -> bool:
        """训练后标记组件权重变化（Δdiff检测）

        按阈值决定是否需要立即刷新。若返回True，应紧接着调用
        refresh_if_needed(name) 触发实际编译；若返回False，可延迟刷新。

        Args:
            name: 组件名称

        Returns:
            True 表示需要立即刷新；False 表示变化轻微可延迟
        """
        backend = self._backends.get(name)
        if backend is None:
            return False
        return backend.mark_dirty_after_training()

    def refresh_if_needed(self, name: str, force: bool = False) -> bool:
        """按需刷新组件推理后端（延迟刷新策略）

        Args:
            name: 组件名称
            force: True 则强制刷新

        Returns:
            True 表示本次触发了实际编译；False 表示跳过
        """
        backend = self._backends.get(name)
        if backend is None:
            return False
        return backend.refresh_if_needed(force=force)

    def export_delta_shard(self, name: str, directory: str) -> Optional[str]:
        """导出组件的Δdiff分片（只含变化权重）

        Args:
            name: 组件名称
            directory: 输出目录

        Returns:
            成功则返回分片文件路径，失败返回None
        """
        backend = self._backends.get(name)
        if backend is None:
            return None
        return backend.export_delta_shard(directory)

    def refresh_all(self, models: Optional[Dict[str, Any]] = None):
        """刷新所有已注册组件的推理模型

        Args:
            models: 组件名→新模型的字典，None 则用原模型重新编译
        """
        refreshed = 0
        for name, backend in self._backends.items():
            model = models.get(name) if models else None
            if backend.refresh(model):
                refreshed += 1
        logger.info("刷新 %d/%d 个组件的推理模型", refreshed, len(self._backends))
        return refreshed

    def unregister(self, name: str):
        """注销组件"""
        if name in self._backends:
            del self._backends[name]

    @property
    def stats(self) -> Dict[str, Any]:
        """所有组件的推理统计"""
        return {
            'device': self.device,
            'ov_devices': self._ov_devices,
            'registered': list(self._backends.keys()),
            'backends': {n: b.stats for n, b in self._backends.items()},
        }

    @property
    def is_openvino_active(self) -> bool:
        """是否真正使用 OpenVINO（而非降级到 PyTorch CPU）"""
        return any(b.device != 'cpu_fallback' for b in self._backends.values())


# ── 全局单例 ──
_DISPATCHER: Optional[InferenceDispatcher] = None


def get_inference_dispatcher() -> InferenceDispatcher:
    """获取全局推理调度器单例"""
    global _DISPATCHER
    if _DISPATCHER is None:
        _DISPATCHER = InferenceDispatcher()
    return _DISPATCHER
