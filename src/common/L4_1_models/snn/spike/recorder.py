# -*- coding: utf-8 -*-
import torch

import numpy as np


from common.L3_0_base import BaseModule
class SpikeTimingRecorder(BaseModule):

    def __init__(self):

        self.spike_timings = {}

        self.neuron_firing_rates = {}

    def record_spike(self, neuron_id, spike_time):

        if neuron_id not in self.spike_timings:

            self.spike_timings[neuron_id] = []

        self.spike_timings[neuron_id].append(spike_time)

    def record_spike_train(self, neuron_group_id, spike_train):

        if neuron_group_id not in self.spike_timings:

            self.spike_timings[neuron_group_id] = []

        if spike_train.dim() == 3:

            batch_size, num_neurons, time_steps = spike_train.shape

            for batch in range(batch_size):

                for neuron in range(num_neurons):

                    spike_times = torch.where(spike_train[batch, neuron, :] == 1)[
                        0].cpu().numpy()

                    self.spike_timings[neuron_group_id].extend(
                        spike_times.tolist())

        elif spike_train.dim() == 2:

            batch_size, num_neurons = spike_train.shape


            for batch in range(batch_size):

                for neuron in range(num_neurons):

                    if spike_train[batch, neuron] == 1:

                        self.spike_timings[neuron_group_id].extend([0])

    def calculate_firing_rate(self, neuron_id, time_window=100):

        if neuron_id not in self.spike_timings:

            return 0.0

        spike_times = np.array(self.spike_timings[neuron_id])

        if len(spike_times) == 0:

            return 0.0

        return len(spike_times) / time_window

    def get_spike_timings(self, neuron_id=None):

        if neuron_id:

            return self.spike_timings.get(neuron_id, [])

        else:

            return self.spike_timings

    def reset_records(self):

        self.spike_timings.clear()

        self.neuron_firing_rates.clear()


class AdaptiveParamController(BaseModule):

    def __init__(self):

        self.parameters = {

            'threshold': {},

            'tau': {},

            'refractory_period': {},

            'learning_rate': {}

        }

    def set_parameter(self, param_type, neuron_group_id, value):

        if neuron_group_id not in self.parameters[param_type]:

            self.parameters[param_type][neuron_group_id] = []

        self.parameters[param_type][neuron_group_id].append(value)

    def get_parameter(self, param_type, neuron_group_id):

        if neuron_group_id in self.parameters[param_type]:

            return self.parameters[param_type][neuron_group_id][-1]

        return None

    def adapt_threshold(self, neuron_group_id, firing_rate, target_rate=0.1):

        current_threshold = self.get_parameter(
            'threshold', neuron_group_id) or 1.0

        if firing_rate > target_rate:

            new_threshold = current_threshold * 1.1

        elif firing_rate < target_rate * 0.5:

            new_threshold = current_threshold * 0.9

        else:

            new_threshold = current_threshold

        self.set_parameter('threshold', neuron_group_id, new_threshold)

        return new_threshold

    def adapt_tau(self, neuron_group_id, activity_level):

        current_tau = self.get_parameter('tau', neuron_group_id) or 20.0

        if activity_level > 0.8:

            new_tau = current_tau * 0.9

        elif activity_level < 0.2:

            new_tau = current_tau * 1.1

        else:

            new_tau = current_tau

        self.set_parameter('tau', neuron_group_id, new_tau)

        return new_tau

    def reset_parameters(self):

        for param_type in self.parameters:

            self.parameters[param_type].clear()
