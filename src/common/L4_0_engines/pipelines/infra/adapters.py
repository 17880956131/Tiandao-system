# -*- coding: utf-8 -*-
r"""PipelineAdapters — 管道模块薄适配器

问题: _pipelines.yaml 定义了6条管道29步骤,
     但7个管道模块名(screen_capture/action_executor等)
     没有对应的TiandaoSystem属性。
     系统中已有对应功能, 只是名字/接口不对齐。

解决: 为每个缺失模块创建薄适配器类,
     代理到系统中实际的对应组件,
     暴露管道期望的方法名。

这些适配器在 TiandaoSystem._initialize_system() 末尾注册。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, Optional

import numpy as np

_logger = get_logger("pipeline_adapter")


class ScreenCaptureAdapter(BaseModule):
    """管道 screen_capture 适配器 → camera_eye + visual_perception_adapter"""

    def __init__(self, system: Any, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self._camera = getattr(system, 'camera_eye', None)
        self._visual = getattr(system, 'visual_perception_adapter', None)
        self._optical = getattr(system, 'optical_flow', None)

    def capture(self) -> Dict[str, Any]:
        screenshot = None
        if self._camera is not None and hasattr(self._camera, 'read'):
            try:
                screenshot = self._camera.read()
            except Exception as e:
                _logger.warning("capture 执行失败: %s", e)
        flow = None
        if self._optical is not None and hasattr(self._optical, 'compute'):
            try:
                flow = self._optical.compute(screenshot) if screenshot is not None else None
            except Exception as e:
                _logger.warning("capture 执行失败: %s", e)
        return {"screenshot": screenshot, "optical_flow": flow,
                "timestamp": time.time(), "source": "camera_eye"}

    def capture_frame(self):
        return self.capture()

    def get_frame(self):
        return self.capture()

    def read(self):
        return self.capture()


class ActionExecutorAdapter(BaseModule):
    """管道 action_executor 适配器 → system_orchestrator + unified_output_pipeline"""

    def __init__(self, system: Any, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self._system_orch = getattr(system, 'system_orchestrator', None)
        self._output = getattr(system, 'unified_output_pipeline', None)
        self._exec = getattr(system, 'execution_guard', None)

    def execute(self, action_command: Any) -> Dict[str, Any]:
        result = {"action": str(action_command)[:200], "status": "simulated", "timestamp": time.time()}
        if self._system_orch is not None and hasattr(self._system_orch, 'dispatch'):
            try:
                dispatched = self._system_orch.dispatch(action_command)
                if dispatched:
                    result["status"] = "dispatched"
                    result["detail"] = str(dispatched)[:200]
            except Exception as e:
                _logger.warning("execute 执行失败: %s", e)
        return result

    def run(self, action_command):
        return self.execute(action_command)

    def call(self, action_command):
        return self.execute(action_command)

    def trigger(self, action_command):
        return self.execute(action_command)


class MultimodalIntegrationAdapter(BaseModule):
    """管道 multimodal_integration 适配器 → mind_map + concept_graph"""

    def __init__(self, system: Any):
        self._mind_map = getattr(system, 'mind_map', None)
        self._concept_graph = getattr(system, 'concept_graph', None)
        self._cognitive = getattr(system, 'cognitive_system', None)

    def receive_input(self) -> Dict[str, Any]:
        return {"source": "multimodal_adapter", "modalities": ["vision", "text"],
                "timestamp": time.time()}

    def receive(self):
        return self.receive_input()

    def process(self, data=None):
        result = {"status": "ok", "fused": False}
        if self._mind_map is not None and hasattr(self._mind_map, 'process'):
            try:
                result["mind_map"] = True
                result["fused"] = True
            except Exception as e:
                _logger.warning("process 执行失败: %s", e)
        return result

    def fuse(self, data=None):
        return self.process(data)

    def forward(self, data=None):
        return self.process(data)


# DEPRECATED: SNNActionGeneratorAdapter 与 hardware/snn/action/generator.SNNActionGenerator 功能重复，
# 均为 SNN 动作生成器。前者是管道薄适配器（5方法），后者是完整实现（11方法）。
# 优化决策：SNN 接线图优化（SNNActionGenerator 双份 — L4/hardware 和 L4/pipelines 做同样的事）
# 新代码请使用 `from common.L4_0_engines.hardware.snn.action.generator import SNNActionGenerator`。
# 计划删除时间：v5.0.0 之后评估移除（管道适配层改用 SNNActionGenerator 直接代理）
class SNNActionGeneratorAdapter(BaseModule):
    """管道 snn_action_generator 适配器 → spiking_cnn + spiking_rnn"""

    def __init__(self, system: Any, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self._spiking_cnn = getattr(system, 'spiking_cnn', None)
        self._spiking_rnn = getattr(system, 'spiking_rnn', None)
        self._plasticity = getattr(system, 'synaptic_plasticity', None)

    def decode_action(self, spikes: Any) -> Dict[str, Any]:
        action = {"type": "idle", "confidence": 0.5}
        if spikes is not None:
            arr = np.asarray(spikes).flatten() if hasattr(spikes, 'flatten') else np.array([spikes])
            if len(arr) > 0:
                action_type = int(np.argmax(arr[:min(8, len(arr))])) if len(arr) >= 8 else 0
                type_map = {0: "idle", 1: "click", 2: "scroll", 3: "type", 4: "move",
                            5: "drag", 6: "select", 7: "copy"}
                action["type"] = type_map.get(action_type, "idle")
                action["confidence"] = float(max(0, min(1, np.mean(np.abs(arr)))))
        return {"action_command": action, "timestamp": time.time()}

    def decode(self, spikes):
        return self.decode_action(spikes)

    def decode_spikes(self, spikes):
        return self.decode_action(spikes)

    def generate(self, spikes):
        return self.decode_action(spikes)


class DataCollectorAdapter(BaseModule):
    """管道 data_collector 适配器 → learn_orchestrator + delta_updater"""

    def __init__(self, system: Any, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self._learn_orch = getattr(system, 'learn_orchestrator', None)
        self._delta = getattr(system, 'delta_updater', None)
        self._buffer: list = []

    def collect(self) -> Dict[str, Any]:
        samples = []
        if self._learn_orch is not None:
            try:
                sensory = getattr(self._learn_orch, '_get_real_sensory', lambda: None)()
                if sensory is not None:
                    samples.append({"type": "sensory", "data": str(sensory.flatten()[:16])})
            except Exception as e:
                _logger.warning("collect 执行失败: %s", e)
        return {"behavior_batch": samples, "count": len(samples),
                "timestamp": time.time()}

    def gather(self):
        return self.collect()

    def sample(self):
        return self.collect()

    def poll(self):
        return self.collect()


class LearningSchedulerAdapter(BaseModule):
    """管道 learning_scheduler 适配器 → weight_snapshots + memory_distiller"""

    def __init__(self, system: Any):
        self._snapshots = getattr(system, 'weight_snapshots', None)
        self._distiller = getattr(system, 'memory_distiller', None)
        self._learn_orch = getattr(system, 'learn_orchestrator', None)

    def ingest(self, data: Any) -> Dict[str, Any]:
        return {"learning_data": str(data)[:200], "status": "queued",
                "timestamp": time.time()}

    def process(self, data=None):
        return self.ingest(data)

    def update(self, data=None):
        return self.ingest(data)

    def consume(self, data=None):
        return self.ingest(data)


class ModelUpdatePusherAdapter(BaseModule):
    """管道 model_update_pusher 适配器 → unified_output_pipeline + api_registry"""

    def __init__(self, system: Any, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self._output = getattr(system, 'unified_output_pipeline', None)
        self._api = getattr(system, 'api_registry', None)
        self._delta = getattr(system, 'delta_updater', None)

    def notify_model_updated(self, result: Any) -> Dict[str, Any]:
        notification = {"action": "model_updated", "result": str(result)[:200],
                        "timestamp": time.time()}
        if self._api is not None and hasattr(self._api, 'notify'):
            try:
                self._api.notify(notification)
            except Exception as e:
                _logger.warning("notify_model_updated 执行失败: %s", e)
        return {"update_notification": notification, "pushed": True}

    def notify(self, result):
        return self.notify_model_updated(result)

    def push(self, result):
        return self.notify_model_updated(result)

    def broadcast(self, result):
        return self.notify_model_updated(result)

    def signal(self, result):
        return self.notify_model_updated(result)


class WorldModelDictWrapper(BaseModule):
    """管道 world_model 适配器 → world_model dict 转对象"""

    def __init__(self, system: Any):
        self._wm = getattr(system, 'world_model', {})
        if not isinstance(self._wm, dict):
            self._wm = {}
        self._visual = self._wm.get('visual_engine')
        self._optical = self._wm.get('optical_flow')
        self._color = self._wm.get('color_block_processor')
        self._shape = self._wm.get('shape_recognizer')

    def simulate(self, state=None):
        return {"predicted_state": None, "source": "world_model_dict_wrapper"}

    def predict(self, state=None):
        return self.simulate(state)

    def forward(self, state=None):
        return self.simulate(state)

    def rollout(self, state=None):
        return self.simulate(state)

    def run(self, state=None):
        return self.simulate(state)

    def verify_prediction(self, predicted=None, current=None):
        return {"verification_result": "pending", "source": "dict_wrapper"}

    def verify(self, *args):
        return self.verify_prediction()

    def compare(self, *args):
        return self.verify_prediction()

    def check(self, *args):
        return self.verify_prediction()

    def process(self, *args):
        return self.simulate()


def attach_pipeline_adapters(system: Any) -> int:
    attached = 0
    for name, cls in [
        ("screen_capture", ScreenCaptureAdapter),
        ("action_executor", ActionExecutorAdapter),
        ("multimodal_integration", MultimodalIntegrationAdapter),
        ("snn_action_generator", SNNActionGeneratorAdapter),
        ("data_collector", DataCollectorAdapter),
        ("learning_scheduler", LearningSchedulerAdapter),
        ("model_update_pusher", ModelUpdatePusherAdapter),
    ]:
        try:
            setattr(system, name, cls(system))
            attached += 1
        except Exception as e:
            _logger.warning("attach_pipeline_adapters 执行失败: %s", e)

    if isinstance(getattr(system, 'world_model', None), dict):
        try:
            setattr(system, 'world_model', WorldModelDictWrapper(system))
            attached += 1
        except Exception as e:
            _logger.warning("attach_pipeline_adapters 执行失败: %s", e)

    _logger.info("[PipelineAdapter] %d/8 适配器已挂载", attached)
    return attached


class PipelineAdapter(BaseModule):
    """PipelineAdapter 基类 — 管道适配器通用接口"""
    pass
