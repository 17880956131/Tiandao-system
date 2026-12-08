# -*- coding: utf-8 -*-
import torch

import numpy as np

import psutil

import time


from common.L3_0_base import BaseModule
class GlobalResourceMonitorResource(BaseModule):

    def __init__(self):

        self.cpu_usage_history = []

        self.memory_usage_history = []

        self.gpu_usage_history = []

        self.timestamps = []

    def monitor_resources(self):

        cpu_usage = psutil.cpu_percent(interval=0.1)

        memory_info = psutil.virtual_memory()

        memory_usage = memory_info.percent

        gpu_usage = 0.0

        if torch.cuda.is_available():

            gpu_usage = torch.cuda.utilization()

        self.cpu_usage_history.append(cpu_usage)

        self.memory_usage_history.append(memory_usage)

        self.gpu_usage_history.append(gpu_usage)

        self.timestamps.append(time.time())

        if len(self.cpu_usage_history) > 100:

            self.cpu_usage_history.pop(0)

            self.memory_usage_history.pop(0)

            self.gpu_usage_history.pop(0)

            self.timestamps.pop(0)

        return {

            'cpu_usage': cpu_usage,

            'memory_usage': memory_usage,

            'gpu_usage': gpu_usage,

            'timestamp': time.time()

        }

    def get_average_usage(self, window=10):

        if len(self.cpu_usage_history) < window:

            window = len(self.cpu_usage_history)

        if window == 0:

            return {

                'cpu_usage': 0.0,

                'memory_usage': 0.0,

                'gpu_usage': 0.0

            }

        return {

            'cpu_usage': np.mean(self.cpu_usage_history[-window:]),

            'memory_usage': np.mean(self.memory_usage_history[-window:]),

            'gpu_usage': np.mean(self.gpu_usage_history[-window:])

        }

    def reset_monitoring(self):

        self.cpu_usage_history.clear()

        self.memory_usage_history.clear()

        self.gpu_usage_history.clear()

        self.timestamps.clear()


class EnergyConsumptionCalculator(BaseModule):

    def __init__(self):

        self.spike_count_history = {}

        self.energy_consumption_history = []

    def calculate_energy_consumption(self, spike_data, neuron_group_id):

        if neuron_group_id not in self.spike_count_history:

            self.spike_count_history[neuron_group_id] = []

        spike_count = spike_data.sum().item()

        self.spike_count_history[neuron_group_id].append(spike_count)

        energy_per_spike = 0.001

        energy_consumption = spike_count * energy_per_spike

        self.energy_consumption_history.append({

            'neuron_group': neuron_group_id,

            'spike_count': spike_count,

            'energy_consumption': energy_consumption,

            'timestamp': time.time()

        })

        return energy_consumption

    def get_total_energy_consumption(self, neuron_group_id=None):

        if neuron_group_id:

            total = sum(item['energy_consumption'] for item in self.energy_consumption_history

                        if item['neuron_group'] == neuron_group_id)

        else:

            total = sum(item['energy_consumption']
                        for item in self.energy_consumption_history)

        return total

    def get_average_spike_rate(self, neuron_group_id, window=10):

        if neuron_group_id not in self.spike_count_history:

            return 0.0

        history = self.spike_count_history[neuron_group_id]

        if len(history) < window:

            window = len(history)

        if window == 0:

            return 0.0

        return np.mean(history[-window:])

    def reset_calculations(self):

        self.spike_count_history.clear()

        self.energy_consumption_history.clear()


class AdaptiveScalingEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。AdaptiveScalingEngine是SNN脉冲神经网络自适应缩放引擎，根据资源状态动态调整SNN模型容量。"""

    def __init__(self):

        self.scaling_factors = {}

        self.performance_metrics = {}

    def set_scaling_factor(self, component_id, factor):

        self.scaling_factors[component_id] = factor

    def get_scaling_factor(self, component_id):

        return self.scaling_factors.get(component_id, 1.0)

    def adapt_scaling(self, resource_usage, performance_metrics):

        self.performance_metrics = performance_metrics

        for component_id in self.scaling_factors:

            current_factor = self.scaling_factors[component_id]

            if resource_usage['cpu_usage'] > 80:

                new_factor = max(0.5, current_factor * 0.9)

            elif resource_usage['cpu_usage'] < 30:

                new_factor = min(2.0, current_factor * 1.1)

            else:

                new_factor = current_factor

            self.scaling_factors[component_id] = new_factor

        return self.scaling_factors

    def reset_scaling(self):

        self.scaling_factors.clear()

        self.performance_metrics.clear()


class EfficiencyOptimizer(BaseModule):

    def __init__(self):

        self.optimization_history = []

    def optimize_efficiency(self, spike_data, resource_usage, scaling_factors):

        optimization_actions = []

        for component_id, factor in scaling_factors.items():

            if factor < 0.7:

                optimization_actions.append({

                    'component': component_id,

                    'action': 'reduce_resolution',

                    'parameter': 'time_steps',

                    'value': int(10 * factor)

                })

            elif factor > 1.5:

                optimization_actions.append({

                    'component': component_id,

                    'action': 'increase_resolution',

                    'parameter': 'time_steps',

                    'value': int(10 * factor)

                })

        if resource_usage['memory_usage'] > 85:

            optimization_actions.append({

                'component': 'global',

                'action': 'reduce_batch_size',

                'parameter': 'batch_size',

                'value': 0.8

            })

        self.optimization_history.append({

            'timestamp': time.time(),

            'resource_usage': resource_usage,

            'scaling_factors': scaling_factors,

            'optimization_actions': optimization_actions

        })

        return optimization_actions

    def get_optimization_history(self):

        return self.optimization_history

    def reset_optimizer(self):

        self.optimization_history.clear()


class ResourceSNN(BaseModule):

    def __init__(self):

        self.resource_monitor = GlobalResourceMonitorResource()

        self.energy_calculator = EnergyConsumptionCalculator()

        self.scaling_engine = AdaptiveScalingEngine()

        self.efficiency_optimizer = EfficiencyOptimizer()

    def monitor_and_optimize(self, spike_data_dict):

        resource_usage = self.resource_monitor.monitor_resources()

        energy_consumption = {}

        for neuron_group_id, spike_data in spike_data_dict.items():

            energy = self.energy_calculator.calculate_energy_consumption(
                spike_data, neuron_group_id)

            energy_consumption[neuron_group_id] = energy

        performance_metrics = {

            'total_energy': sum(energy_consumption.values()),

            'average_spike_rate': {

                group_id: self.energy_calculator.get_average_spike_rate(
                    group_id)

                for group_id in spike_data_dict

            }

        }

        scaling_factors = self.scaling_engine.adapt_scaling(
            resource_usage, performance_metrics)

        optimization_actions = self.efficiency_optimizer.optimize_efficiency(

            spike_data_dict, resource_usage, scaling_factors

        )

        return {

            'resource_usage': resource_usage,

            'energy_consumption': energy_consumption,

            'scaling_factors': scaling_factors,

            'optimization_actions': optimization_actions

        }

    def get_resource_status(self):

        return {

            'monitoring_data': {

                'cpu_history': self.resource_monitor.cpu_usage_history,

                'memory_history': self.resource_monitor.memory_usage_history,

                'gpu_history': self.resource_monitor.gpu_usage_history

            },

            'energy_data': {

                'total_consumption': self.energy_calculator.get_total_energy_consumption(),

                'consumption_history': self.energy_calculator.energy_consumption_history

            },

            'optimization_data': {

                'scaling_factors': self.scaling_engine.scaling_factors,

                'optimization_history': self.efficiency_optimizer.get_optimization_history()

            }

        }

    def reset_all(self):

        self.resource_monitor.reset_monitoring()

        self.energy_calculator.reset_calculations()

        self.scaling_engine.reset_scaling()

        self.efficiency_optimizer.reset_optimizer()
