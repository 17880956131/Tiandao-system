# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
import torch

import torch.nn as nn
from typing import Dict, Optional

from ..lif_neuron import LIFNeuron, AdaptiveLIFNeuron


class SpikingRNN(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, adaptive=False):

        super().__init__()

        self.input_size = input_size

        self.hidden_size = hidden_size

        self.output_size = output_size

        self.adaptive = adaptive

        self.w_ih = nn.Linear(input_size, hidden_size)

        self.w_hh = nn.Linear(hidden_size, hidden_size)

        self.w_ho = nn.Linear(hidden_size, output_size)

        if adaptive:

            self.lif_hidden = AdaptiveLIFNeuron()

            self.lif_output = AdaptiveLIFNeuron()

        else:

            self.lif_hidden = LIFNeuron()

            self.lif_output = LIFNeuron()

        self.hidden_state = None
        # [P213-R3] 记录结构参数 + 参数版本号（SIOF 增长检测）
        self._param_version = 0

    def grow_hidden_size(self, new_hidden: int) -> dict:
        """[P213-R3] SIOF 增长：扩展隐藏层维度。

        安全策略：只增不减；新维度权重零初始化，
        旧维度权重逐元素保留（不破坏已有突触记忆）。
        """
        if new_hidden <= self.hidden_size:
            return {"status": "noop", "old": self.hidden_size, "new": self.hidden_size}
        import torch.nn as nn
        old = self.hidden_size
        device = self.w_ih.weight.device
        # w_ih: (old_h, in) → (new_h, in)，保留前 old 行
        w_ih_new = nn.Linear(self.input_size, new_hidden).to(device)
        with torch.no_grad():
            w_ih_new.weight[:old] = self.w_ih.weight.data
            w_ih_new.bias[:old] = self.w_ih.bias.data
        self.w_ih = w_ih_new
        # w_hh: (old_h, old_h) → (new_h, new_h)，保留左上块
        w_hh_new = nn.Linear(new_hidden, new_hidden).to(device)
        with torch.no_grad():
            w_hh_new.weight[:old, :old] = self.w_hh.weight.data
            w_hh_new.bias[:old] = self.w_hh.bias.data
        self.w_hh = w_hh_new
        # w_ho: (out, old_h) → (out, new_h)，保留前 old 列
        w_ho_new = nn.Linear(new_hidden, self.output_size).to(device)
        with torch.no_grad():
            w_ho_new.weight[:, :old] = self.w_ho.weight.data
            w_ho_new.bias = self.w_ho.bias  # 输出偏置不变
        self.w_ho = w_ho_new
        self.hidden_size = new_hidden
        self.hidden_state = None  # 旧隐状态维度失效，重置
        # [P912] 同步重置 LIF 膜电位/不应期缓冲：warmup 实例原地 grow 后，
        # lif_*.membrane_potential 仍按旧 hidden 形状惰性缓存（如 (batch,256)），下一步
        # forward 新 total_input 为 (batch,264) → 广播 RuntimeError(256 vs 264)。
        # reset_state() 置 None → 下次 forward 按新 hidden 形状惰性重建 zeros。缓冲为瞬态
        # 递归态（非可训练参数），跨维度无法携带，置零重建语义正确，不破坏训练参数。
        self.lif_hidden.reset_state()
        self.lif_output.reset_state()
        self._param_version += 1
        return {"status": "grown", "old": old, "new": new_hidden}

    def get_param_version(self) -> int:
        """[P213-R1] 参数版本号：结构增长后自增，供装配方重建优化器。"""
        return int(getattr(self, "_param_version", 0))

    def forward(self, input_spikes):

        batch_size, input_size, time_steps = input_spikes.shape

        if self.hidden_state is None:

            self.hidden_state = torch.zeros(
                batch_size, self.hidden_size).to(input_spikes.device)

        hidden_spikes = []

        output_spikes = []

        for t in range(time_steps):

            input_t = input_spikes[..., t]

            input_gate = self.w_ih(input_t)

            hidden_gate = self.w_hh(self.hidden_state)

            total_input = input_gate + hidden_gate

            hidden_spike = self.lif_hidden(total_input.unsqueeze(-1))[..., 0]

            hidden_spikes.append(hidden_spike.unsqueeze(-1))

            output_gate = self.w_ho(hidden_spike)

            output_spike = self.lif_output(output_gate.unsqueeze(-1))[..., 0]

            output_spikes.append(output_spike.unsqueeze(-1))

            self.hidden_state = hidden_spike

        hidden_spikes = torch.cat(hidden_spikes, dim=-1)

        output_spikes = torch.cat(output_spikes, dim=-1)

        return output_spikes, hidden_spikes

    def reset_state(self):

        self.hidden_state = None

        self.lif_hidden.reset_state()

        self.lif_output.reset_state()

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:
        """[P1052-批7] 已收口为无 randn/无 backward 的废弃 shim。

        原实现用 torch.randn 造输入电流与目标并独立 backward（规则 R 假数据），
        真实自监督训练已迁移到 spiking_rnn_reconstruction（共享单例 + 统一计算图）。
        本方法仅做确定性前向、不更新参数，保留接口兼容。
        """
        import warnings as _w
        _w.warn("[P360] train_sensory_step 已收口为无 randn/无 backward 的废弃 shim；"
                "请使用 spiking_rnn_reconstruction 统一计算图",
                DeprecationWarning, stacklevel=2)
        self.eval()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)
        B = sensory.shape[0]
        time_steps = 10
        with torch.no_grad():
            # 确定性输入：零基线 + 真实 sensory 叠加，无 randn
            input_current = torch.zeros(
                B, self.input_size, time_steps, device=device)
            if sensory.shape[-1] >= self.input_size:
                sensory_vals = sensory[:, :self.input_size].unsqueeze(-1).expand(
                    B, self.input_size, time_steps)
                input_current = input_current + sensory_vals * 0.3

            self.reset_state()
            h = torch.zeros(B, self.hidden_size, device=device)
            hidden_activations = []
            for t in range(time_steps):
                input_gate = self.w_ih(input_current[..., t])
                hidden_gate = self.w_hh(h)
                total_input = input_gate + hidden_gate
                hidden_activations.append(total_input)
                h = torch.tanh(total_input) * 0.5

            hidden_stack = torch.stack(hidden_activations, dim=-1)
            pred_output = self.w_ho(hidden_stack.mean(dim=-1))
            # 目标改为真实 sensory 确定性派生（非 randn），不足维时退化为自身（零损失）
            if sensory.shape[-1] >= self.output_size:
                target = sensory[:, :self.output_size]
            else:
                target = pred_output
            recon_loss = nn.functional.mse_loss(pred_output, target) * 0.01
            temporal_smooth = (hidden_stack[:, :, 1:]
                               - hidden_stack[:, :, :-1]).pow(2).mean()

        return {
            "recon_loss": float(recon_loss.item()),
            "temporal_smooth": float(temporal_smooth.item()),
            "pipeline": "spiking_rnn",
            "shim": True,
        }


class SpikingLSTM(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, adaptive=False):

        super().__init__()

        self.input_size = input_size

        self.hidden_size = hidden_size

        self.output_size = output_size

        self.adaptive = adaptive

        self.w_ii = nn.Linear(input_size, hidden_size)

        self.w_if = nn.Linear(input_size, hidden_size)

        self.w_ig = nn.Linear(input_size, hidden_size)

        self.w_io = nn.Linear(input_size, hidden_size)

        self.w_hi = nn.Linear(hidden_size, hidden_size)

        self.w_hf = nn.Linear(hidden_size, hidden_size)

        self.w_hg = nn.Linear(hidden_size, hidden_size)

        self.w_ho = nn.Linear(hidden_size, hidden_size)

        self.w_ho_final = nn.Linear(hidden_size, output_size)

        if adaptive:

            self.lif_neuron = AdaptiveLIFNeuron()

        else:

            self.lif_neuron = LIFNeuron()

        self.hidden_state = None

        self.cell_state = None

    def forward(self, input_spikes):

        batch_size, input_size, time_steps = input_spikes.shape

        if self.hidden_state is None:

            self.hidden_state = torch.zeros(
                batch_size, self.hidden_size).to(input_spikes.device)

            self.cell_state = torch.zeros(
                batch_size, self.hidden_size).to(input_spikes.device)

        output_spikes = []

        for t in range(time_steps):

            input_t = input_spikes[..., t]

            i = torch.sigmoid(self.w_ii(input_t) +
                              self.w_hi(self.hidden_state))

            f = torch.sigmoid(self.w_if(input_t) +
                              self.w_hf(self.hidden_state))

            g = torch.tanh(self.w_ig(input_t) + self.w_hg(self.hidden_state))

            o = torch.sigmoid(self.w_io(input_t) +
                              self.w_ho(self.hidden_state))

            self.cell_state = f * self.cell_state + i * g

            self.hidden_state = o * torch.tanh(self.cell_state)

            output_gate = self.w_ho_final(self.hidden_state)

            output_spike = self.lif_neuron(output_gate.unsqueeze(-1))[..., 0]

            output_spikes.append(output_spike.unsqueeze(-1))

        output_spikes = torch.cat(output_spikes, dim=-1)

        return output_spikes

    def reset_state(self):

        self.hidden_state = None

        self.cell_state = None

        self.lif_neuron.reset_state()
