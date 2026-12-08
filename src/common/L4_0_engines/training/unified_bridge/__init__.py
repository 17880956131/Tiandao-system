# -*- coding: utf-8 -*-
"""
硬件感知的统一训练桥接层

将两条训练路径（全脑自动训练 + 统一训练编排器）合二为一：
  1. 自动发现：从 DynamicBrainAssembler._regions 扫描可训练组件
  2. 硬件适配：OS级CIM/WMI检测为主，Python库为辅
  3. 统一注册：所有组件共享同一批实例，双向同步
  4. 配置联动：unified_training.yaml 同时驱动两边
  5. 数据流：全脑推理产生的信号自动流入训练管道

设计原则（WB-CCM 对齐）：
  - 单一真相来源：组件实例只创建一次
  - 硬件自适应：OS级检测为主，不依赖Python库是否安装
  - 零侵入：不改变原有两条路径的接口
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
import os
from common.L1_0_definitions.brand import get_env_var
import platform
import subprocess
import json

logger = logging.getLogger("unified_training_bridge")

# ── OS级硬件检测（设备管理器底层接口）────────────────────────────────


def _cim_query(cls: str, select: str = None, where: str = None) -> List[Dict]:
    """通过PowerShell Get-CimInstance查询WMI（Windows设备管理器底层）。

    这是Windows设备管理器使用的同一套接口，能检测到所有物理存在的硬件，
    不依赖任何Python第三方库是否安装。
    """
    cmd = f"Get-CimInstance -ClassName {cls}"
    if where:
        cmd += f' -Filter "{where}"'
    if select:
        cmd += f" | Select-Object {select} | ConvertTo-Json"
    else:
        cmd += " | ConvertTo-Json"
    try:
        result = subprocess.run(
            ['powershell', '-NoProfile', '-Command', cmd],
            capture_output=True, text=True, encoding='utf-8', errors='ignore', timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P879] 弹窗治理：CIM 查询 powershell 不闪黑窗
        out = result.stdout.strip()
        if not out:
            return []
        data = json.loads(out)
        return data if isinstance(data, list) else [data]
    except Exception as e:
        logger.warning("_cim_query 执行失败: %s", e)
        return []


def _pnp_query(filter_regex: str = None) -> List[Dict]:
    """枚举PNP设备（Get-PnpDevice），可按名称过滤。"""
    cmd = "Get-PnpDevice -PresentOnly"
    if filter_regex:
        cmd += f" | Where-Object {{$_.FriendlyName -match '{filter_regex}'}}"
    cmd += " | Select-Object FriendlyName,Status,Class,InstanceId | ConvertTo-Json"
    try:
        result = subprocess.run(
            ['powershell', '-NoProfile', '-Command', cmd],
            capture_output=True, text=True, encoding='utf-8', errors='ignore', timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P879] 弹窗治理：PNP 设备枚举 powershell 不闪黑窗
        out = result.stdout.strip()
        if not out:
            return []
        data = json.loads(out)
        return data if isinstance(data, list) else [data]
    except Exception as e:
        logger.warning("_pnp_query 执行失败: %s", e)
        return []


def _detect_gpu_os() -> List[Dict[str, Any]]:
    """OS级GPU检测 — 查询所有显示适配器。"""
    gpus = []
    if platform.system() != 'Windows':
        return gpus
    results = _cim_query('Win32_VideoController', 'Name,AdapterRAM,DriverVersion')
    for r in results:
        name = r.get('Name', '')
        if not name:
            continue
        ram = r.get('AdapterRAM', 0)
        if isinstance(ram, (int, float)) and ram > 0:
            # Win32_VideoController 的 AdapterRAM 是 uint32，最大4GB截断
            # 但名称里通常包含显存信息
            pass
        gpus.append({
            'name': name,
            'driver': r.get('DriverVersion', ''),
            'vram_bytes': ram if isinstance(ram, (int, float)) else 0,
            'is_intel': 'intel' in name.lower() or 'arc' in name.lower(),
            'is_nvidia': 'nvidia' in name.lower() or 'geforce' in name.lower() or 'rtx' in name.lower() or 'quadro' in name.lower(),
            'is_amd': 'amd' in name.lower() or 'radeon' in name.lower(),
        })
    return gpus


def _detect_npu_os() -> List[Dict[str, Any]]:
    """OS级NPU/AI加速器检测 — 查询PNP设备中的ComputeAccelerator类。"""
    npus = []
    if platform.system() != 'Windows':
        return npus
    # 方法1: 搜索ComputeAccelerator类的设备
    ai_keywords = ['NPU', 'Neural', 'AI Boost', 'VPU', 'GNA', 'Movidius', 'accelerator', 'tensor']
    for kw in ai_keywords:
        devices = _pnp_query(kw)
        for d in devices:
            name = d.get('FriendlyName', '')
            cls = d.get('Class', '')
            # 排除误匹配（如HIDClass中的"NPU"匹配）
            if cls == 'ComputeAccelerator' or 'AI' in name or 'NPU' in name or 'Neural' in name or 'VPU' in name:
                npus.append({
                    'name': name,
                    'status': d.get('Status', ''),
                    'class': cls,
                    'is_intel': 'intel' in name.lower(),
                })
    # 去重
    seen = set()
    unique_npus = []
    for n in npus:
        if n['name'] not in seen:
            seen.add(n['name'])
            unique_npus.append(n)
    return unique_npus


def _detect_cpu_os() -> Dict[str, Any]:
    """OS级CPU检测。"""
    if platform.system() == 'Windows':
        results = _cim_query('Win32_Processor', 'Name,NumberOfCores,NumberOfLogicalProcessors')
        if results:
            r = results[0]
            return {
                'name': r.get('Name', platform.processor()),
                'physical_cores': r.get('NumberOfCores', os.cpu_count() or 4),
                'logical_cores': r.get('NumberOfLogicalProcessors', os.cpu_count() or 4),
            }
    return {
        'name': platform.processor() or 'Unknown',
        'physical_cores': os.cpu_count() or 4,
        'logical_cores': os.cpu_count() or 4,
    }


def detect_hardware() -> Dict[str, Any]:
    """检测当前硬件环境，返回设备信息和推荐优化策略。

    检测策略（分层优先级）：
      1. OS级CIM/WMI检测（主源）— 设备管理器底层，不依赖任何Python库
      2. Python库检测（补充）— torch.cuda / openvino，检测运行时可用性
      3. 系统设备管理器复用（增强）— ResourceScheduler / DeviceManager

    解决的核心问题：
      - torch装的是CPU版 → torch.cuda返回False → 但GPU物理存在
      - OpenVINO没装 → 检测不到NPU → 但NPU物理存在
      - CIM/WMI直接查OS驱动栈 → 不管Python库装没装，硬件都能查到

    Returns:
        {
            'device': str,          # 推荐使用的设备类型
            'device_name': str,     # 设备名称
            'has_cuda': bool,       # GPU是否物理存在
            'has_npu': bool,        # NPU是否物理存在
            'cuda_runtime': bool,   # torch.cuda运行时是否可用
            'npu_runtime': bool,    # OpenVINO运行时是否可用
            'cpu_cores': int,
            'has_mkldnn': bool,
            'gpus': list,           # 所有GPU列表
            'npus': list,           # 所有NPU列表
            'recommended_precision': str,
            'recommended_batch_size': int,
            'optimization_flags': dict,
            'source': str,
        }
    """
    info = {
        'device': 'cpu',
        'device_name': 'CPU',
        'has_cuda': False,
        'has_npu': False,
        'cuda_runtime': False,
        'npu_runtime': False,
        'cpu_cores': os.cpu_count() or 4,
        'has_mkldnn': False,
        'gpus': [],
        'npus': [],
        'recommended_precision': 'fp32',
        'recommended_batch_size': 16,
        'optimization_flags': {},
        'source': 'fallback',
    }

    # ═══ 第1层：OS级CIM/WMI检测（主源）═══
    try:
        # CPU
        cpu_info = _detect_cpu_os()
        info['cpu_cores'] = cpu_info['logical_cores']
        info['device_name'] = cpu_info['name']

        # GPU（区分厂商：Intel→XPU候选，NVIDIA/AMD→CUDA）
        gpus = _detect_gpu_os()
        info['gpus'] = gpus
        info['has_xpu'] = False
        for g in gpus:
            # 排除虚拟显示设备（如OrayIddDriver）
            if 'idd' in g['name'].lower() or 'virtual' in g['name'].lower():
                continue
            is_intel = g.get('is_intel', False) or 'intel' in g['name'].lower() or 'arc' in g['name'].lower()
            if is_intel:
                # Intel GPU → 标记 XPU 候选，OS层不直接设 device（等 Python 层确认 torch.xpu 可用）
                info['has_xpu'] = True
                info['optimization_flags']['gpu_vendor'] = 'intel'
                if info['device'] == 'cpu':
                    info['device_name'] = g['name']
            else:
                # NVIDIA / AMD GPU → CUDA
                info['has_cuda'] = True
                if info['device'] == 'cpu':
                    info['device'] = 'cuda'
                    info['device_name'] = g['name']
                    info['recommended_precision'] = 'fp16'
                    info['recommended_batch_size'] = 32
            info['optimization_flags']['gpu_driver'] = g['driver']

        # NPU
        npus = _detect_npu_os()
        info['npus'] = npus
        for n in npus:
            if n.get('status') == 'OK':
                info['has_npu'] = True
                # NPU优先级低于GPU（如果已有GPU，不覆盖）
                if info['device'] == 'cpu':
                    info['device'] = 'npu'
                    info['device_name'] = n['name']

        info['source'] = 'CIM/WMI'
        logger.info("CIM/WMI检测: GPU=%d, NPU=%d, CPU=%s",
                    len(gpus), len(npus), cpu_info['name'])
    except Exception as e:
        logger.debug("CIM/WMI检测失败: %s", e)

    # ═══ 第2层：Python库运行时检测（补充）═══
    try:
        import torch
        info['cuda_runtime'] = torch.cuda.is_available()
        if info['cuda_runtime'] and not info['has_cuda']:
            # torch能检测到但CIM没检测到（罕见，补上）
            info['has_cuda'] = True
            info['device'] = 'cuda'
            info['device_name'] = torch.cuda.get_device_name(0)

        # XPU 检测（Intel Arc / Core Ultra 核显）
        info['xpu_runtime'] = hasattr(torch, 'xpu') and torch.xpu.is_available()
        if info['xpu_runtime']:
            if info.get('has_xpu', False) or 'intel' in info.get('device_name', '').lower() or 'arc' in info.get('device_name', '').lower():
                # Intel GPU + torch.xpu 可用 → 训练设备设为 xpu
                info['device'] = 'xpu'
                info['device_name'] = torch.xpu.get_device_name(0)
                info['recommended_precision'] = 'fp16'
                info['optimization_flags']['gpu_backend'] = 'xpu'
                info['optimization_flags']['gpu_detect_only'] = False
                logger.info("XPU 可用: %s，训练设备已设为 xpu", info['device_name'])
        elif info['device'] == 'cuda' and not info['cuda_runtime']:
            # OS 检测到 GPU 但 CUDA 不可用（Intel GPU 误标 cuda）→ 回退 CPU
            info['device'] = 'cpu'
            info['optimization_flags']['gpu_detect_only'] = True
            logger.info("GPU 硬件存在但 CUDA 不可用，训练回退 CPU（如需 Intel GPU 加速请安装 torch xpu 版）")

        if hasattr(torch.backends, 'mkldnn') and torch.backends.mkldnn.is_available():
            info['has_mkldnn'] = True

        # 检测torch是否为CPU-only版
        torch_ver = torch.__version__
        if '+cpu' in torch_ver:
            info['optimization_flags']['torch_build'] = 'cpu-only'
            logger.info("PyTorch是CPU-only版(%s)，GPU硬件存在但运行时不可用", torch_ver)
        else:
            info['optimization_flags']['torch_build'] = 'full'

        # MPS
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            if info['device'] == 'cpu':
                info['device'] = 'mps'
                info['device_name'] = 'Apple Silicon MPS'
    except ImportError as e:
        logger.debug("detect_hardware 执行失败: %s", e)

    # OpenVINO运行时检测
    if get_env_var("NO_OPENVINO"):
        info['optimization_flags']['openvino'] = 'disabled-by-env'
    else:
        try:
            # OpenVINO 2024+ API: openvino.Core（旧版: openvino.runtime.Core）
            try:
                from openvino import Core as OVCore
            except ImportError as e:
                logger.debug("detect_hardware 执行失败: %s", e)
                from openvino.runtime import Core as OVCore
            core = OVCore()
            ov_devices = core.available_devices
            # 按环境变量过滤设备
            if get_env_var("NO_NPU"):
                ov_devices = [d for d in ov_devices if 'NPU' not in d.upper()]
            if get_env_var("NO_GPU"):
                ov_devices = [d for d in ov_devices if 'GPU' not in d.upper()]
            info['npu_runtime'] = any('NPU' in d for d in ov_devices)
            info['optimization_flags']['openvino_devices'] = ov_devices
            info['optimization_flags']['gpu_runtime'] = any('GPU' in d for d in ov_devices)

            # OpenVINO能检测到GPU和NPU → 运行时可用
            if info['gpu_runtime'] and not info['cuda_runtime']:
                info['has_cuda'] = True  # GPU硬件可用（通过OpenVINO）
                info['optimization_flags']['gpu_backend'] = 'openvino'
            if info['npu_runtime']:
                info['has_npu'] = True
                info['optimization_flags']['npu_backend'] = 'openvino'

            # 获取设备详细信息
            for d in ov_devices:
                try:
                    name = core.get_property(d, "FULL_DEVICE_NAME")
                    if 'GPU' in d:
                        info['optimization_flags']['gpu_name'] = name
                    elif 'NPU' in d:
                        info['optimization_flags']['npu_name'] = name
                except Exception as e:
                    logger.debug("detect_hardware 执行失败: %s", e)

            logger.info("OpenVINO设备: %s", ov_devices)
        except ImportError as e:
            logger.debug("detect_hardware 执行失败: %s", e)
            info['optimization_flags']['openvino'] = 'not-installed'
        except Exception as e:
            logger.debug("OpenVINO检测失败: %s", e)

    # ═══ 第3层：系统设备管理器复用（增强）═══
    try:
        from common.L4_1_models.resource_scheduler import ResourceScheduler
        rs = ResourceScheduler()
        for dev_id, dev in rs._devices.items():
            if hasattr(dev, 'memory_total') and dev.memory_total > 0:
                info['optimization_flags']['memory_total_mb'] = dev.memory_total
                break
    except Exception as e:
        logger.debug("detect_hardware 执行失败: %s", e)

    try:
        if os.environ.get("TIANDAO_SKIP_HW_POOL") == "1":
            # 训练验证模式：跳过硬件探测（OpenCV DSHOW 摄像头原生偶发崩溃 0xC0000374，
            # Python except 无法拦截 → 直接进程退出；此处显式跳过）
            logger.info("训练验证模式: 跳过 DeviceManager 硬件探测")
        else:
            from common.L4_0_engines.hardware.device.manager import DeviceManager
            dm = DeviceManager()
            report = dm.initialize()
            if report.get('ready'):
                info['optimization_flags']['pipelines_bound'] = report.get('pipelines_bound', 0)
    except Exception as e:
        logger.debug("detect_hardware 执行失败: %s", e)

    info['optimization_flags']['num_threads'] = min(info['cpu_cores'], 8)

    # ═══ 设备选择策略 ═══
    # 优先级：cuda_runtime(torch原生) > xpu(Intel Arc GPU) > cpu
    if info['cuda_runtime']:
        info['device'] = 'cuda'
        info['recommended_precision'] = 'fp16'
        info['recommended_batch_size'] = 32
        logger.info("检测到 CUDA 运行时，使用 GPU")
    elif info.get('xpu_runtime'):
        # Intel Arc GPU + torch.xpu 可用 → 训练设备设为 xpu
        info['device'] = 'xpu'
        info['recommended_precision'] = 'fp16'
        info['recommended_batch_size'] = 32
        info['optimization_flags']['gpu_backend'] = 'xpu'
        info['optimization_flags']['gpu_detect_only'] = False
        logger.info("检测到 XPU 运行时(%s)，使用 Intel GPU 训练", info['device_name'])
    else:
        # 无 GPU 运行时 → CPU 基线
        info['device'] = 'cpu'
        info['recommended_precision'] = 'fp32'
        info['recommended_batch_size'] = 16

        if info['optimization_flags'].get('gpu_runtime'):
            info['optimization_flags']['gpu_backend'] = 'openvino_inference_only'
            info['optimization_flags']['gpu_detect_only'] = True
            logger.debug("检测到 GPU(%s) — 但 torch.xpu/cuda 均不可用，仅 OpenVINO 推理",
                         info['device_name'])
        else:
            info['optimization_flags']['gpu_backend'] = 'none'

        if info['npu_runtime']:
            info['optimization_flags']['npu_inference_available'] = True
            logger.debug("检测到 NPU — 仅用于推理 offload")
        if info['has_cuda']:
            info['optimization_flags']['gpu_detect_only'] = True
        if info['has_npu']:
            info['optimization_flags']['npu_detect_only'] = True

    logger.info("硬件检测完成: device=%s(开发基线), CPU=%d核, MKLDNN=%s, GPU硬件=%s, NPU硬件=%s, source=%s",
                info['device'], info['cpu_cores'],
                info['has_mkldnn'],
                info['has_cuda'], info['has_npu'],
                info['source'])
    return info


def apply_hardware_optimizations(hw_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """根据硬件信息应用优化设置。

    Args:
        hw_info: detect_hardware() 的结果，None 则自动检测

    Returns:
        应用的设置字典
    """
    if hw_info is None:
        hw_info = detect_hardware()

    settings = {'device': hw_info['device']}

    if hw_info['device'] == 'cpu':
        try:
            from common.L2_0_tools.perf import optimize_for_cpu
            cpu_settings = optimize_for_cpu(
                num_threads=hw_info['optimization_flags'].get('num_threads'),
                enable_mkldnn=hw_info.get('has_mkldnn', True),
            )
            settings['cpu'] = cpu_settings
        except Exception as e:
            logger.debug("CPU 优化应用失败: %s", e)

    return settings


# ── 统一组件发现与注册 ────────────────────────────────────────────────


class UnifiedTrainingBridge:
    """统一训练桥接器 — 连接全脑装配器与统一训练编排器。

    职责：
      1. 从 DynamicBrainAssembler._regions 自动发现可训练组件
      2. 将组件同步注册到 UnifiedTrainingOrchestrator.registry
      3. 硬件感知的设备放置和精度设置
      4. 配置联动：读取 unified_training.yaml
      5. 双向同步：任何一边的组件变更都反映到另一边

    使用方式：
        bridge = UnifiedTrainingBridge(assembler=my_dynamic_brain_assembler)
        bridge.sync_to_orchestrator(orchestrator)
        bridge.apply_hardware_profile()
    """

    def __init__(self,
                 assembler: Any = None,
                 orchestrator: Any = None,
                 config_path: Optional[str] = None):
        self._assembler = assembler
        self._orchestrator = orchestrator
        self._config_path = config_path
        self._hw_info: Optional[Dict[str, Any]] = None
        self._synced_components: set = set()
        self._inference_dispatcher = None  # 延迟初始化
        self._infer_registry: Dict[str, dict] = {}  # name → {model, input_shape}（协调层注册表）

    # ── 推理调度器集成 ─────────────────────────────────────────────

    @property
    def inference_dispatcher(self):
        """获取推理调度器（延迟初始化）"""
        if self._inference_dispatcher is None:
            try:
                from common.L4_0_engines.inference import get_inference_dispatcher
                self._inference_dispatcher = get_inference_dispatcher()
            except Exception as e:
                logger.debug("推理调度器初始化失败: %s", e)
        return self._inference_dispatcher

    def _coordinator(self):
        """获取统一加速协调层（延迟初始化）。

        用于把推理路径接进 UnifiedAccelCoordinator（三方案合并自动协调：
        OpenVINO / ONNX Runtime / Intel NPU，按任务类型/设备/负载选路）。
        """
        try:
            from common.L4_0_engines.hardware.unified import UnifiedAccelCoordinator
            return UnifiedAccelCoordinator.get_instance()
        except Exception as e:
            logger.debug("统一加速协调层初始化失败: %s", e)
            return None

    def register_inference_component(self, name: str, model, input_shape: tuple) -> bool:
        """将组件注册到统一推理路径（协调层 + 兼容传统推理调度器）

        记录到统一加速协调层的注册表（推理时走 UnifiedAccelCoordinator，
        按任务类型/设备/负载自动选 NPU/GPU/OpenVINO），并同步注册到传统
        InferenceDispatcher 以保持向后兼容。

        Args:
            name: 组件名称
            model: PyTorch nn.Module
            input_shape: 模型输入形状

        Returns:
            是否成功注册
        """
        self._infer_registry[name] = {"model": model, "input_shape": tuple(input_shape)}
        try:
            dispatcher = self.inference_dispatcher
            if dispatcher is not None:
                return bool(dispatcher.register(name, model, input_shape))
        except Exception as e:
            logger.debug("传统推理调度器注册失败（已注册到协调层）: %s", e)
        return True

    def infer_via_dispatcher(self, name: str, input_data):
        """通过统一加速协调层执行推理（NPU/GPU/OpenVINO 自动选路）

        优先走 UnifiedAccelCoordinator（三方案合并自动协调）；未注册到
        协调层时回退到传统 InferenceDispatcher。

        Args:
            name: 组件名称
            input_data: 输入数据

        Returns:
            推理输出
        """
        entry = self._infer_registry.get(name)
        if entry is not None:
            try:
                uc = self._coordinator()
                if uc is not None:
                    res = uc.execute("inference", entry["model"], input_data,
                                     input_shape=entry.get("input_shape"))
                    return res.get("output")
            except Exception as e:
                logger.debug("协调层推理失败，回退传统调度器: %s", e)
        dispatcher = self.inference_dispatcher
        if dispatcher is None:
            return None
        return dispatcher.infer(name, input_data)

    def _refresh_inference_backends(self):
        """训练后自动刷新所有已注册的推理后端

        将 CPU 训练更新后的模型重新编译到 NPU/GPU，实现训练→推理的异构闭环。
        协调层：清除注册表内模型的编译缓存（权重已变，强制重新编译）；
        传统调度器：刷新所有已注册组件的推理模型（向后兼容）。
        """
        try:
            uc = self._coordinator()
            if uc is not None:
                if self._infer_registry:
                    for entry in self._infer_registry.values():
                        uc.clear_model_cache(entry["model"])
                else:
                    uc.clear_model_cache()
        except Exception as e:
            logger.debug("协调层缓存清理失败: %s", e)

        dispatcher = self._inference_dispatcher
        if dispatcher is None or not dispatcher._backends:
            return
        try:
            refreshed = dispatcher.refresh_all()
            if refreshed > 0:
                logger.debug("推理后端已刷新 %d 个组件", refreshed)
        except Exception as e:
            logger.debug("推理后端刷新失败: %s", e)

    # ── 硬件适配 ─────────────────────────────────────────────────────

    def detect_and_apply_hardware(self) -> Dict[str, Any]:
        """检测硬件并应用优化设置。"""
        self._hw_info = detect_hardware()
        settings = apply_hardware_optimizations(self._hw_info)

        # 同步到编排器
        if self._orchestrator is not None:
            device = self._hw_info['device']
            if hasattr(self._orchestrator, 'device'):
                self._orchestrator.device = device
            logger.info("编排器设备已设置为: %s", device)

        return settings

    @property
    def device(self) -> str:
        if self._hw_info is None:
            self.detect_and_apply_hardware()
        dev = self._hw_info['device']
        # [P599 2026-10-11] CPU 训练 / GPU 推理分工——对齐 WholeBrainTrainingEngine
        # 的 P510 崩溃面隔离：adaptive_device.yaml 的 cpu_ops 含 training 时，
        # 训练桥接（→ UnifiedTrainingOrchestrator 训练编排器）强制 CPU；
        # 推理不受影响（推理不在 cpu_ops，core 经 apply_to_torch 保持 XPU）。
        try:
            # [P935-A] 走 config_router（P327），不再硬编码相对路径拼接。
            from common.L3_0_base.config.config_router import load_yaml_config as _load_cfg
            _cfg = (_load_cfg("systems/adaptive_device", required=False) or {}).get("adaptive_device", {})
            if _cfg:
                # [P604 联动] 后端豁免：当前后端 ∉ backend_exempt.training 才钉 CPU；
                #   backend_exempt 段缺失/空 → 行为与改造前完全一致（向后兼容）。
                if "training" in _cfg.get("cpu_ops", []) and dev != "cpu":
                    try:
                        from common.L3_0_base.hardware.capabilities import (
                            normalize_device as _p604_nd)
                        _p604_cur = _p604_nd(dev)
                    except Exception as e:
                        logger.warning("device 执行失败: %s", e)
                        _p604_cur = dev
                    _p604_exempt = (_cfg.get("backend_exempt", {}) or {}).get(
                        "training", []) or []
                    if _p604_cur in _p604_exempt:
                        logger.info("[P604 联动] 后端豁免：training 当前后端 %s 在豁免列表 %s，"
                                    "不强制 CPU", _p604_cur, _p604_exempt)
                    else:
                        logger.info("[P599] 训练强制 CPU（cpu_ops 含 training，原设备=%s，"
                                    "当前后端=%s，豁免=%s）", dev, _p604_cur, _p604_exempt)
                        dev = "cpu"
        except Exception as _e:  # noqa: BLE001 — 配置缺失不阻断训练桥接
            logger.debug("[P599] cpu_ops 熔断配置读取失败（保持原设备）：%s", _e)
        return dev

    # ── 组件发现 ─────────────────────────────────────────────────────

    def discover_trainable_components(self, source: str = 'auto') -> Dict[str, Any]:
        """发现所有可训练组件。

        Args:
            source: 'assembler' | 'orchestrator' | 'auto'
                    'auto' 优先从 assembler 发现，再补充 orchestrator 的

        Returns:
            {组件名: {'instance': ..., 'meta': {...}, 'source': 'assembler'|'orchestrator'}}
        """
        discovered = {}

        # 路径B：从全脑装配器发现
        if source in ('assembler', 'auto') and self._assembler is not None:
            from .auto_trainable_adapter import scan_assembler_components
            assembler_comps = scan_assembler_components(self._assembler)
            for name, info in assembler_comps.items():
                discovered[name] = {**info, 'source': 'assembler'}

        # 路径A：从编排器发现
        if source in ('orchestrator', 'auto') and self._orchestrator is not None:
            orch_comps = self._scan_orchestrator_components()
            for name, info in orch_comps.items():
                if name not in discovered:  # assembler 优先
                    discovered[name] = {**info, 'source': 'orchestrator'}

        logger.info("发现可训练组件: %d 个", len(discovered))
        return discovered

    def _scan_orchestrator_components(self) -> Dict[str, Any]:
        """从统一训练编排器扫描已注册组件。"""
        comps = {}
        if self._orchestrator is None:
            return comps
        registry = getattr(self._orchestrator, 'registry', None)
        if registry is None:
            return comps
        for name, comp in registry.components:
            comps[name] = {
                'instance': comp.module,
                'meta': {
                    'name': name,
                    'lr': comp.param_group_config.get('lr', 1e-3),
                    'weight_decay': comp.param_group_config.get('weight_decay', 1e-5),
                    'priority': getattr(comp, 'priority', 50),
                },
            }
        return comps

    # ── 编排器懒加载 ────────────────────────────────────────────────

    def _ensure_orchestrator(self) -> bool:
        """确保编排器已创建（懒加载）。

        如果 _orchestrator 为 None，自动创建 UnifiedTrainingOrchestrator，
        并将装配器中的组件同步注册进去。

        Returns:
            是否成功获取编排器
        """
        if self._orchestrator is not None:
            return True

        try:
            from common.L5_2_services.orchestrators.unified.training.orchestrator import (
                UnifiedTrainingOrchestrator)

            # [P543-包4a] 装配前内存判据闸门：构建编排器（将装配 76 个组件）之前
            # site 锚定本行：unified_bridge/__init__.py:699
            # 这里 params=0：只检查当前水位 + pinned 占位是否还有余量；
            # 逐组件检查由 whole_brain_component_mixin / training_step_mixin 两个插入点覆盖。
            try:
                from common.L4_0_engines.training.unified_bridge.memory_budget import (
                    assert_room as _mb_assert_room,
                    memory_budget_exceeded as _mb_exc,
                )
            except Exception as _mb_imp_e:
                logger.warning("[P543-MEMBUDGET] 闸门模块导入失败（放行）: %s", str(_mb_imp_e)[:200])
                _mb_assert_room = None
                _mb_exc = None

            if _mb_assert_room is not None:
                try:
                    _mb_assert_room(
                        site="unified_bridge/__init__.py:699",
                        component_id="_orchestrator_build",
                        params=0,
                        trainable=False,
                    )
                except Exception as _mb_e:
                    if _mb_exc is not None and isinstance(_mb_e, _mb_exc):
                        raise
                    logger.warning("[P543-MEMBUDGET] 编排器闸门检查异常（放行）: %s", str(_mb_e)[:200])

            self._orchestrator = UnifiedTrainingOrchestrator(device=self.device)
            logger.info("懒加载统一训练编排器成功: device=%s", self.device)

            # 自动同步装配器组件到编排器
            self._sync_assembler_to_orchestrator()
            return True
        except Exception as e:
            logger.debug("懒加载编排器失败: %s", e)
            return False

    # ── 双向同步 ─────────────────────────────────────────────────────

    def sync_to_orchestrator(self) -> int:
        """将装配器中发现的组件同步注册到编排器。

        Returns:
            新注册的组件数量
        """
        if not self._ensure_orchestrator():
            return 0
        return self._sync_assembler_to_orchestrator()

    def _sync_assembler_to_orchestrator(self) -> int:
        """内部方法：同步装配器组件到编排器（不检查编排器是否存在）。"""
        discovered = self.discover_trainable_components(source='assembler')
        registry = self._orchestrator.registry
        registered = 0

        for name, info in discovered.items():
            if registry.get(name) is not None:
                continue  # 已注册

            instance = info['instance']
            meta = info.get('meta', {})
            lr = meta.get('lr', 1e-3)
            wd = meta.get('weight_decay', 1e-5)
            priority = meta.get('priority', 70)

            try:
                # 移动到正确设备（device 已确保是 PyTorch 可接受的值）
                if hasattr(instance, 'to') and hasattr(instance, 'parameters'):
                    device = self.device
                    try:
                        instance.to(device)
                        logger.debug("组件 %s 已移动到设备 %s", name, device)
                    except Exception as e:
                        logger.warning("组件 %s 移动到设备 %s 失败: %s（将在 CPU 上运行）",
                                       name, device, e)

                registry.register(
                    name=name,
                    module=instance,
                    lr=lr,
                    weight_decay=wd,
                    priority=priority,
                )
                registered += 1
                self._synced_components.add(name)
            except Exception as e:
                logger.debug("注册组件 %s 失败: %s", name, e)

        if registered > 0:
            logger.info("已同步 %d 个组件到统一训练编排器", registered)
            # 重建优化器以包含新组件
            if hasattr(self._orchestrator, 'build_optimizer'):
                try:
                    self._orchestrator.build_optimizer()
                except Exception as e:
                    logger.warning("_sync_assembler_to_orchestrator 执行失败: %s", e)

        return registered

    def sync_to_assembler(self) -> int:
        """将编排器中的组件同步到装配器（反向同步）。

        对于编排器中有但装配器中没有的组件，
        将其注入到装配器的 _regions['unified_training'] 中。

        Returns:
            新添加的组件数量
        """
        if self._assembler is None:
            return 0

        orch_comps = self._scan_orchestrator_components()
        added = 0

        if not hasattr(self._assembler, '_regions'):
            return 0

        regions = self._assembler._regions
        # 创建统一训练区域（如果不存在）
        if 'unified_training' not in regions:
            try:
                from whole_brain.assembler._data_models import RegionActivation
                regions['unified_training'] = RegionActivation(region='unified_training', level='primary')
            except Exception as e:
                logger.warning("sync_to_assembler 执行失败: %s", e)
                return 0

        region = regions['unified_training']
        for name, info in orch_comps.items():
            if name in region.components:
                continue
            instance = info['instance']
            region.components[name] = instance
            added += 1

        if added > 0:
            logger.info("已同步 %d 个组件到全脑装配器", added)

        return added

    # ── 配置联动 ─────────────────────────────────────────────────────

    def load_unified_config(self, config_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """加载 unified_training.yaml 配置，同时应用到两边。

        Args:
            config_path: 配置文件路径，None 则使用默认路径

        Returns:
            配置字典
        """
        import yaml

        path = config_path or self._config_path
        if path is None:
            base = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))))
            path = os.path.join(base, 'configs', 'unified_training.yaml')

        if not os.path.exists(path):
            logger.warning("配置文件不存在: %s", path)
            return None

        try:
            with open(path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("加载配置失败: %s", e)
            return None

        # 应用硬件覆盖配置
        hw_cfg = config.get('hardware_profile', {})
        if hw_cfg:
            logger.info("应用硬件配置: %s", list(hw_cfg.keys()))

        logger.info("统一训练配置加载完成: %s", path)
        return config

    # ── 数据流桥接 ──────────────────────────────────────────────────

    def bridge_inference_to_training(self,
                                      inference_output: Dict[str, Any],
                                      reward: float = 0.0) -> Dict[str, Any]:
        """将推理输出桥接到训练信号。

        从全脑推理的输出中提取训练信号，
        触发统一训练编排器的训练步骤。

        自动懒加载：如果编排器未创建，首次调用时自动创建
        并同步所有装配器组件。

        Args:
            inference_output: think() 的输出字典
            reward: 外部奖励信号

        Returns:
            训练结果字典
        """
        # 懒加载编排器（首次调用时自动创建并同步组件）
        if not self._ensure_orchestrator():
            return {'skipped': True, 'reason': 'no orchestrator'}

        # 从推理输出构造 sensory 输入
        sensory = self._extract_sensory_from_inference(inference_output)

        # 触发编排器训练
        if hasattr(self._orchestrator, 'train_step'):
            try:
                text_tokens = inference_output.get('text_tokens', None)
                if text_tokens is None:
                    import torch
                    text_tokens = torch.zeros(1, 1, dtype=torch.long)
                coherence = inference_output.get('coherence', 0.5)
                entropy = inference_output.get('entropy', 0.5)
                purity = inference_output.get('purity', 0.5)

                result = self._orchestrator.train_step(
                    sensory=sensory,
                    text_tokens=text_tokens,
                    coherence=coherence,
                    entropy=entropy,
                    purity=purity,
                )
                result['reward'] = reward

                # ═══ 训练后自动刷新推理模型（CPU训练 → NPU/GPU推理闭环） ═══
                self._refresh_inference_backends()

                return result
            except Exception as e:
                logger.debug("桥接训练失败: %s", e)
                return {'skipped': True, 'error': str(e)}

        return {'skipped': True, 'reason': 'no train_step'}

    def _extract_sensory_from_inference(self, output: Dict[str, Any]) -> Any:
        """从推理输出中提取 sensory 数组。"""
        # 优先找 consciousness_state
        if 'consciousness_state' in output:
            state = output['consciousness_state']
            import numpy as np
            import torch
            if isinstance(state, torch.Tensor):
                return state.detach().cpu().numpy()
            if isinstance(state, np.ndarray):
                return state
        # 退化：返回一个默认 sensory
        import numpy as np
        return np.random.randn(64).astype(np.float32)
