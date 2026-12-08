# -*- coding: utf-8 -*-



from common.L3_0_base import BaseModule
class GlobalSpikeScheduler(BaseModule):

    def __init__(self, time_steps=10):

        self.time_steps = time_steps

        self.scheduled_spikes = {}

        self.timestamps = []

    def schedule_spikes(self, spike_data, neuron_group_id):

        if neuron_group_id not in self.scheduled_spikes:

            self.scheduled_spikes[neuron_group_id] = []

        self.scheduled_spikes[neuron_group_id].append(spike_data)

    def get_spikes_at_time(self, time_step, neuron_group_id=None):

        if neuron_group_id:

            if neuron_group_id in self.scheduled_spikes:

                return self.scheduled_spikes[neuron_group_id][time_step] if time_step < len(self.scheduled_spikes[neuron_group_id]) else None

            return None

        else:

            all_spikes = []

            for group_id, spikes in self.scheduled_spikes.items():

                if time_step < len(spikes):

                    all_spikes.append(spikes[time_step])

            return all_spikes

    def reset_schedule(self):

        self.scheduled_spikes.clear()

        self.timestamps.clear()
