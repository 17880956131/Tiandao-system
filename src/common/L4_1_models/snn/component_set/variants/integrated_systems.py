from typing import Dict

import numpy as np

from .numpy_snn import NumPySNN
from .cellular_grid import CellularGrid
from .neuron_lifecycle import NeuronLifecycleManager
from .npu_vla import HybridVLASystemNpuVla as HybridVLASystem
from .learning_systems import RealTimeLearningSystem
from common.L3_0_base import BaseModule


class LifecycleAwareCellularGrid(CellularGrid):
    """
    感知生命周期的元胞自动机
    将神经元生命周期管理与元胞自动机规则进化深度集成
    """

    def __init__(
        self,
        height: int = 32,
        width: int = 32,
        initial_density: float = 0.1,
        enable_lifecycle: bool = True
    ):
        super().__init__(height, width, initial_density)

        self.enable_lifecycle = enable_lifecycle
        if enable_lifecycle:
            self.lifecycle_manager = NeuronLifecycleManager(
                num_neurons=height * width,
                max_neurons=height * width * 2
            )

    def step_with_lifecycle(self, data: np.ndarray) -> np.ndarray:
        """
        结合生命周期管理的完整演化步骤

        流程：
          1. 输入数据
          2. 分配能量
          3. 元胞自动机演化
          4. 更新神经元状态
          5. 规则进化
          6. 修剪和生长
        """
        if not self.enable_lifecycle:
            return self.step_with_feed(data)

        self.feed(data)

        data_density = data if data.shape == (self.H, self.W) else None
        if data_density is not None:
            for y in range(self.H):
                for x in range(self.W):
                    data_val = data_density[y, x]
                    self.energy[y, x] = self.energy[y, x] * 0.5 + data_val * 0.8

        neighbor_counts = self._count_neighbors()
        new_state = np.zeros_like(self.state)

        for y in range(self.H):
            for x in range(self.W):
                n = neighbor_counts[y, x]
                e = self.energy[y, x]
                d = self.data_processed[y, x]

                if d > 0.6:
                    survive_min = 0.5
                    survive_max = 5.0
                    birth_thresh = 0.5
                elif d > 0.3:
                    survive_min = 1.5
                    survive_max = 4.0
                    birth_thresh = 1.5
                else:
                    survive_min = 3.0
                    survive_max = 5.0
                    birth_thresh = 3.0

                if e > 0.7:
                    survive_min = max(0.5, survive_min - 1.0)
                    birth_thresh = max(0.5, birth_thresh - 1.0)

                if self.state[y, x] > 0:
                    if survive_min <= n <= survive_max and (e > 0.1 or d > 0.3):
                        new_state[y, x] = 1
                    else:
                        new_state[y, x] = 0
                else:
                    data_boost = d * 2.0
                    if n + data_boost >= birth_thresh and (d > 0.1 or e > 0.2):
                        new_state[y, x] = 1
                    else:
                        new_state[y, x] = 0

        self.state = new_state
        self.step_count += 1

        if self.enable_lifecycle:
            active_spikes = self.state.flatten()
            for y in range(self.H):
                for x in range(self.W):
                    neuron_id = y * self.W + x
                    if neuron_id in self.lifecycle_manager.neurons:
                        spike_activity = active_spikes[neuron_id]
                        performance = self.energy[y, x]
                        data_relevance = self.data_processed[y, x]

                        self.lifecycle_manager.update_neuron_state(
                            neuron_id, spike_activity, performance, data_relevance
                        )

        self.evolve_rules()

        if self.step_count % 10 == 0:
            self.lifecycle_manager.prune_dead_neurons()
            self.lifecycle_manager.grow_new_neurons(count=5)
            self.lifecycle_manager.prune_weak_synapses(pruning_ratio=0.05)
            self.lifecycle_manager.grow_new_synapses(connectivity_density=0.1)

        return self.state

    def get_lifecycle_statistics(self) -> Dict:
        """获取生命周期管理的统计信息"""
        if not self.enable_lifecycle:
            return {'lifecycle_enabled': False}

        stats = self.lifecycle_manager.get_statistics()
        cellular_stats = self.get_statistics()

        return {
            **stats,
            **cellular_stats,
            'lifecycle_enabled': True
        }


class LifecycleAwareSNN(NumPySNN):
    """
    具有生命周期感知能力的SNN
    集成元胞自动机和神经元生命周期管理
    """

    def __init__(
        self,
        layer_dims,
        tau=20.0,
        v_thresh=1.0,
        v_reset=0.0,
        dt=1.0,
        refractory_period=5.0,
        enable_cellular: bool = True,
        grid_height: int = 32,
        grid_width: int = 32
    ):
        super().__init__(layer_dims, tau, v_thresh, v_reset, dt, refractory_period)

        self.enable_cellular = enable_cellular
        if enable_cellular:
            self.cellular_grid = LifecycleAwareCellularGrid(
                height=grid_height,
                width=grid_width,
                enable_lifecycle=True
            )

    def forward_with_cellular(self, input_data: np.ndarray, reset_state: bool = True) -> np.ndarray:
        """
        结合元胞自动机的前向传播

        流程：
          1. 元胞自动机预处理输入
          2. 正常SNN前向传播
          3. 根据元胞状态调整输出
        """
        if reset_state:
            self.reset()

        if self.enable_cellular:
            grid_input = np.zeros((self.cellular_grid.H, self.cellular_grid.W))
            flat_input = input_data.flatten()
            grid_input.flat[:len(flat_input)] = flat_input

            cellular_state = self.cellular_grid.step_with_lifecycle(grid_input)

            gate = cellular_state.flatten()
            gate = np.pad(gate, (0, max(0, input_data.shape[-1] - len(gate))))
            gate = gate[:input_data.shape[-1]]

            gated_input = input_data * (0.5 + 0.5 * gate[:input_data.size].reshape(input_data.shape))
        else:
            gated_input = input_data

        output = gated_input
        for layer in self.layers:
            output = layer.forward(output)

        return output

    def get_system_statistics(self) -> Dict:
        """获取完整系统的统计信息"""
        stats = {}

        if self.enable_cellular:
            stats['cellular'] = self.cellular_grid.get_lifecycle_statistics()

        return stats


class LearningEnabledHybridVLA(BaseModule):
    """
    集成实时学习的混合VLA系统
    NPU加速SNN推理 + 实时在线学习
    """

    def __init__(self, input_dim=512, hidden_dim=256, output_dim=5,
                 use_npu=True, use_numba=True, enable_learning=True):
        super().__init__(name='LearningEnabledHybridVLA')
        self.vla = HybridVLASystem(input_dim, hidden_dim, output_dim, use_npu, use_numba)

        self.enable_learning = enable_learning
        if enable_learning:
            self.learning_system = RealTimeLearningSystem(input_dim, output_dim)

        self.step_count = 0
        self.action_map = {0: "click", 1: "up", 2: "down", 3: "left", 4: "right"}

    def forward(self, visual_features: np.ndarray) -> dict:
        """前向推理 + 可选学习"""
        self.step_count += 1

        result = self.vla.run_step(visual_features)

        if self.enable_learning and self.learning_system:
            learning_action = self.learning_system.select_action(visual_features)

            if np.random.random() < self.learning_system.meta_controller.decide_learning_mode(
                self.learning_system.stdp_learner.get_stats()['avg_reward']
            )[1]:
                result['action_idx'] = learning_action
                result['action_type'] = self.action_map[learning_action]
                result['learning_mode'] = 'explore'
            else:
                result['learning_mode'] = 'exploit'

        return result

    def feedback(self, action_result: dict):
        """提供反馈触发学习"""
        if self.enable_learning and self.learning_system:
            return self.learning_system.process_feedback(
                action_result['action_idx'],
                action_result
            )
        return None

    def get_learning_status(self) -> dict:
        """获取学习状态"""
        if not self.enable_learning or not self.learning_system:
            return {'learning_enabled': False}

        status = self.learning_system.get_status()
        status['device'] = self.vla.device
        status['step_count'] = self.step_count
        status['learning_enabled'] = True
        return status

    def save_learning(self, path="vla_learning_state.pkl"):
        """保存学习状态"""
        if self.enable_learning and self.learning_system:
            self.learning_system.save(path)

    def load_learning(self, path="vla_learning_state.pkl"):
        """加载学习状态"""
        if self.enable_learning and self.learning_system:
            self.learning_system.load(path)
