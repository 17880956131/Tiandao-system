# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
SNN处理器 - 脉冲神经网络统一入口

实现 ISpikingNeuralNetwork 接口，提供统一的：
- spike(): 处理脉冲输入
- learn_stdp(): STDP学习
- get_spike_rates(): 获取脉冲率
- save_system() / load_system(): 权重持久化（v1.5 从 IntegratedSNN 合并）
- get_system_status(): 含资源监控的完整状态（v1.5 从 IntegratedSNN 合并）

v1.5 合并: IntegratedSNN 的资源监控和 save/load 功能已合并到此类。
"""

import logging
from typing import Any, Dict, List, Optional

import torch
import numpy as np

from common.L3_0_base.base.model.interface import ISpikingNeuralNetwork

from .spike.pulse_encoder import PulseEncoder
from .architectures.spiking_cnn import SpikingCNN
from .architectures.spiking_rnn import SpikingRNN
from .lif_neuron import LIFLayer
from .spike.scheduler import GlobalSpikeScheduler
from .learning.synaptic_plasticity import SynapticPlasticityController
from .spike.recorder import SpikeTimingRecorder, AdaptiveParamController

_logger = logging.getLogger("SNNProcessor")


class SNNProcessor(torch.nn.Module, ISpikingNeuralNetwork):
    """
    SNN处理器 - 统一脉冲神经网络接口

    实现 ISpikingNeuralNetwork 接口，支持：
    - 多模态输入 (vision/temporal/generic)
    - 脉冲编码与调度
    - STDP学习
    - 脉冲时序记录
    """

    def __init__(self, time_steps: int = 10,
                 vision_num_classes: int = 10,
                 temporal_input_size: int = 100,
                 temporal_hidden_size: int = 64,
                 temporal_output_size: int = 10,
                 generic_in_features: int = 50,
                 generic_out_features: int = 50,
                 synaptic_controller: Optional[SynapticPlasticityController] = None):
        torch.nn.Module.__init__(self)
        ISpikingNeuralNetwork.__init__(self)

        self.time_steps = time_steps
        # [DeviceRole-P1 2026-08-18] 硬编码设备收口
        from common.L2_0_tools.hardware.device_role import resolve_device_default
        self._snn_device = torch.device(resolve_device_default(None, "whole_brain.spiking_cnn"))

        self.pulse_encoder = PulseEncoder(time_steps=time_steps)
        self.spike_scheduler = GlobalSpikeScheduler(time_steps=time_steps)
        # [P1052-批4] 单例收口：控制器由装配器建一次注入；None 才自建，错误类型报错。
        # stdp_learning 是同一控制器的别名（STDPLearning 即本类），禁止再 new 第二份。
        # 用 object.__setattr__ 存为普通引用、不进 _modules，使 state_dict 只持久化一份
        # （若用普通赋值，nn.Module 会按第二个名字再注册，state_dict 仍重复一份）。
        if synaptic_controller is not None:
            if not isinstance(synaptic_controller, SynapticPlasticityController):
                raise TypeError(
                    "synaptic_controller 必须是 SynapticPlasticityController 实例，"
                    "禁止传 None 以外的非控制器对象"
                )
            self.synaptic_plasticity = synaptic_controller
        else:
            self.synaptic_plasticity = SynapticPlasticityController()
        object.__setattr__(self, "stdp_learning", self.synaptic_plasticity)
        self.spike_recorder = SpikeTimingRecorder()
        self.adaptive_param_controller = AdaptiveParamController()
        self.resource_snn = None  # 延迟加载，避免循环依赖

        self._config = {
            'vision_num_classes': vision_num_classes,
            'temporal_input_size': temporal_input_size,
            'temporal_hidden_size': temporal_hidden_size,
            'temporal_output_size': temporal_output_size,
            'generic_in_features': generic_in_features,
            'generic_out_features': generic_out_features,
        }

        self._initialize_models()
        self._initialized = True

    def _initialize_models(self):
        cfg = self._config
        self.spiking_models = torch.nn.ModuleDict({
            'vision': SpikingCNN(num_classes=cfg['vision_num_classes']),
            'temporal': SpikingRNN(
                input_size=cfg['temporal_input_size'],
                hidden_size=cfg['temporal_hidden_size'],
                output_size=cfg['temporal_output_size'],
            ),
            'generic': LIFLayer(
                in_features=cfg['generic_in_features'],
                out_features=cfg['generic_out_features'],
            ),
        })
        self.spiking_models.to(self._snn_device)

    def forward(self, input_data: Any, data_type: str = 'generic') -> Any:
        return self.process(input_data, data_type=data_type)

    def encode_to_spikes(self, data, data_type='generic'):
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data)
        data = data.to(self._snn_device)
        spike_data = self.pulse_encoder.encode(data, encoding_type='rate')
        self.spike_scheduler.schedule_spikes(spike_data, data_type)
        return spike_data

    def process_vision_data(self, visual_data):
        if isinstance(visual_data, np.ndarray):
            visual_data = torch.from_numpy(visual_data)
        spike_data = self.encode_to_spikes(visual_data, data_type='vision')
        model = self.spiking_models['vision']
        model.reset_state()
        output = model(spike_data)
        self.spike_recorder.record_spike_train('vision_output', output)
        firing_rate = self.spike_recorder.calculate_firing_rate('vision_output')
        self.adaptive_param_controller.adapt_threshold('vision', firing_rate)
        return output

    def process_temporal_data(self, temporal_data):
        if isinstance(temporal_data, np.ndarray):
            if temporal_data.ndim == 1:
                temporal_data = torch.from_numpy(temporal_data).unsqueeze(0)
            else:
                temporal_data = torch.from_numpy(temporal_data)
        else:
            if temporal_data.dim() == 1:
                temporal_data = temporal_data.unsqueeze(0)
        spike_data = self.encode_to_spikes(temporal_data, data_type='temporal')
        model = self.spiking_models['temporal']
        model.reset_state()
        output, hidden_states = model(spike_data)
        self.spike_recorder.record_spike_train('temporal_output', output)
        self.spike_recorder.record_spike_train('temporal_hidden', hidden_states)
        firing_rate = self.spike_recorder.calculate_firing_rate('temporal_output')
        self.adaptive_param_controller.adapt_threshold('temporal', firing_rate)
        return output

    def process_generic_data(self, generic_data):
        if isinstance(generic_data, np.ndarray):
            if generic_data.ndim == 1:
                generic_data = torch.from_numpy(generic_data).unsqueeze(0)
            else:
                generic_data = torch.from_numpy(generic_data)
        else:
            if generic_data.dim() == 1:
                generic_data = generic_data.unsqueeze(0)
        spike_data = self.encode_to_spikes(generic_data, data_type='generic')
        model = self.spiking_models['generic']
        model.reset_state()
        output = model(spike_data)
        self.spike_recorder.record_spike_train('generic_output', output)
        firing_rate = self.spike_recorder.calculate_firing_rate('generic_output')
        self.adaptive_param_controller.adapt_threshold('generic', firing_rate)
        return output

    def process(self, data, data_type='generic'):
        if data_type == 'vision':
            return self.process_vision_data(data)
        elif data_type == 'temporal':
            return self.process_temporal_data(data)
        else:
            return self.process_generic_data(data)

    def spike(self, input_data: Any) -> Any:
        if isinstance(input_data, np.ndarray):
            input_data = torch.from_numpy(input_data)
        return self.process(input_data, data_type='generic')

    def learn_stdp(self, pre_spikes: Any, post_spikes: Any) -> Any:
        return self.update_synaptic_weights(pre_spikes, post_spikes, learning_rule='stdp')

    def get_spike_rates(self) -> Dict[str, Any]:
        rates = {}
        for model_name in self.spiking_models:
            firing_rate = self.spike_recorder.calculate_firing_rate(f'{model_name}_output')
            rates[model_name] = float(firing_rate) if firing_rate is not None else 0.0
        return rates

    def process_multimodal(self, multimodal_data):
        results = {}
        for modality, data in multimodal_data.items():
            if data is None:
                continue
            if isinstance(data, str):
                text_vector = torch.rand(50, device=self._snn_device)
                results[modality] = self.process_generic_data(text_vector)
            elif modality == 'visual':
                results[modality] = self.process_vision_data(data)
            elif modality == 'audio':
                results[modality] = self.process_temporal_data(data)
            else:
                results[modality] = self.process_generic_data(data)
        return results

    def update_synaptic_weights(self, pre_spikes, post_spikes, learning_rule='stdp'):
        return self.synaptic_plasticity.update_weights(None, pre_spikes, post_spikes, learning_rule)

    def get_spike_timings(self):
        return self.spike_recorder.get_spike_timings()

    def get_adaptive_parameters(self):
        return self.adaptive_param_controller.parameters

    def parameters(self, recurse: bool = True):
        # [修复 2026-08-18] 返回生成器而非 list——list 不是迭代器，
        # `next(module.parameters())` 抛 "'list' object is not an iterator"
        # （DeviceRoleResolver.move_to_role 用 next() 取首参数设备 → 迁移失败）。
        # 语义保持：仍只收集 spiking_models 三个任务模型（设计意图不变）。
        for model in self.spiking_models.values():
            if model is not None:
                yield from model.parameters(recurse=recurse)

    def named_parameters(self, prefix: str = '', recurse: bool = True):
        for name, model in self.spiking_models.items():
            if model is not None:
                for n, p in model.named_parameters(prefix=f'{prefix}{name}.', recurse=recurse):
                    yield n, p

    def train(self, mode: bool = True):
        for model in self.spiking_models.values():
            if model is not None:
                model.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def to(self, device):
        self._snn_device = device if isinstance(device, torch.device) else torch.device(device)
        for key in self.spiking_models:
            if self.spiking_models[key] is not None:
                self.spiking_models[key] = self.spiking_models[key].to(device)
        return self

    def reset_all_states(self):
        for model in self.spiking_models.values():
            if hasattr(model, 'reset_state'):
                model.reset_state()
        self.spike_scheduler.reset_schedule()
        self.spike_recorder.reset_records()
        self.adaptive_param_controller.reset_parameters()
        self.synaptic_plasticity.reset_updates()

    def get_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "time_steps": self.time_steps,
            "device": str(self._snn_device),
            "models": {k: v is not None for k, v in self.spiking_models.items()},
            "spike_rates": self.get_spike_rates(),
        }

    def shutdown(self) -> bool:
        self.reset_all_states()
        self._initialized = False
        return True

    def train_step(self, x: torch.Tensor,
                   target: Optional[torch.Tensor] = None,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:
        # [P1052-批4] 废弃 shim：忽略 optimizer，统一训练走 snn_processor_reconstruction
        import warnings as _w
        _w.warn("[P360] train_step 已收口为废弃 shim，不再接收 optimizer；"
                "统一训练走 snn_processor_reconstruction 接口",
                DeprecationWarning, stacklevel=2)
        return self.train_sensory_step(x)

    @staticmethod
    def _deterministic_input(sensory: torch.Tensor, B: int, width: int,
                             device: torch.device) -> torch.Tensor:
        """由真实 sensory 确定性铺到 width（周期重复真实列），无 randn/无随机。"""
        if sensory.shape[-1] == 0:
            return torch.zeros(B, width, device=device)
        reps = (width + sensory.shape[-1] - 1) // sensory.shape[-1]
        return sensory.repeat(1, reps)[:, :width] * 0.3

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        # [P1052-批4] 废弃 shim：确定性前向，禁止 randn/backward，不更新参数。
        import warnings as _w
        _w.warn("[P360] train_sensory_step 已收口为无 randn/无 backward 的废弃 shim；"
                "训练走 snn_processor_reconstruction 统一接口",
                DeprecationWarning, stacklevel=2)
        self.eval()
        device = self._snn_device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        metrics: Dict[str, float] = {}

        with torch.no_grad():
            # 1. generic LIFLayer：确定性输入由真实 sensory 平铺，无 randn
            generic_model = self.spiking_models['generic']
            if hasattr(generic_model, 'linear'):
                generic_in = generic_model.linear.in_features
                x = self._deterministic_input(sensory, B, generic_in, device)
                out = generic_model.linear(x)
                metrics['generic_loss'] = float(
                    torch.nn.functional.mse_loss(out, torch.zeros_like(out)).item()
                )

            # 2. temporal SpikingRNN：确定性输入沿时间维展开，无 randn
            temporal_model = self.spiking_models['temporal']
            if hasattr(temporal_model, 'w_ih') and hasattr(temporal_model, 'w_hh'):
                temporal_in = temporal_model.input_size
                temporal_hidden = temporal_model.hidden_size
                time_steps = 10
                base = self._deterministic_input(sensory, B, temporal_in, device)
                x = base.unsqueeze(-1).expand(B, temporal_in, time_steps)

                h = torch.zeros(B, temporal_hidden, device=device)
                hiddens = []
                for t in range(time_steps):
                    out_t = temporal_model.w_ih(x[..., t]) + temporal_model.w_hh(h)
                    hiddens.append(out_t)
                    h = torch.tanh(out_t) * 0.3
                hidden_stack = torch.stack(hiddens, dim=-1)
                pred = temporal_model.w_ho(hidden_stack.mean(dim=-1))
                metrics['temporal_loss'] = float(
                    torch.nn.functional.mse_loss(
                        pred, torch.zeros_like(pred)).item()
                )

            # 3. vision SpikingCNN：确定性零图像，无 rand/randn
            vision_model = self.spiking_models['vision']
            if vision_model is not None:
                img = torch.zeros(B, 3, 32, 32, device=device)
                feat = img
                if hasattr(vision_model, 'conv1'):
                    feat = torch.relu(vision_model.conv1.conv(feat))
                if hasattr(vision_model, 'pool1'):
                    feat = torch.nn.functional.max_pool2d(feat, 2)
                if hasattr(vision_model, 'conv2'):
                    feat = torch.relu(vision_model.conv2.conv(feat))
                if hasattr(vision_model, 'pool2'):
                    feat = torch.nn.functional.max_pool2d(feat, 2)
                if hasattr(vision_model, 'conv3'):
                    feat = torch.relu(vision_model.conv3.conv(feat))
                if hasattr(vision_model, 'pool3'):
                    feat = torch.nn.functional.max_pool2d(feat, 2)
                feat_flat = feat.view(B, -1)
                if hasattr(vision_model, 'fc'):
                    pred = vision_model.fc(feat_flat)
                    metrics['vision_loss'] = float(
                        torch.nn.functional.mse_loss(
                            pred, torch.zeros_like(pred)).item()
                    )

        metrics['pipeline'] = 'snn_processor'
        return metrics

    # ── 权重持久化（v1.5 从 IntegratedSNN 合并）──────────

    def save_system(self, path: str) -> bool:
        """[P1052-批4] 已废弃：禁止 torch.save，唯一保存入口为 weight_save_contract。

        保留方法签名以兼容旧调用，但不再写文件、恒返回 False。
        真实持久化走：
        common.L4_0_engines.infra.storage.weight_save_contract
        .save_contract_state_dict（.nshard + registry）。
        """
        _logger.warning(
            "save_system() 已废弃（禁止 torch.save）；请改用 weight_save_contract "
            "唯一入口，本次未写入任何文件: %s", path,
        )
        return False

    def load_system(self, path: str) -> bool:
        """从文件加载系统权重

        Args:
            path: 权重文件路径

        Returns:
            True 如果加载成功
        """
        checkpoint = torch.load(path, map_location=self._snn_device)
        for name, state_dict in checkpoint.items():
            model = self.spiking_models.get(name)
            if model is not None:
                model.load_state_dict(state_dict)
        _logger.info(f"系统权重已从 {path} 加载")
        return True

    # ── 完整系统状态（v1.5 从 IntegratedSNN 合并）──────────

    def get_system_status(self) -> Dict[str, Any]:
        """获取完整系统状态（含脉冲时序、自适应参数、资源状态、发放率）"""
        status = {
            'spike_timings': self.get_spike_timings(),
            'adaptive_parameters': self.get_adaptive_parameters(),
            'firing_rates': {},
            'resource_status': None,
        }
        # 发放率
        for group_id in self.spike_recorder.get_spike_timings():
            status['firing_rates'][group_id] = (
                self.spike_recorder.calculate_firing_rate(group_id)
            )
        # 资源状态（延迟加载）
        if self.resource_snn is not None:
            status['resource_status'] = self.resource_snn.get_resource_status()
        return status

    def _ensure_resource_snn(self):
        """延迟加载 ResourceSNN（避免循环依赖）"""
        if self.resource_snn is None:
            try:
                from .resource_snn import ResourceSNN
                self.resource_snn = ResourceSNN()
            except Exception as e:
                _logger.debug(f"ResourceSNN 不可用: {e}")
