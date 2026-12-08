from typing import Any, Dict, List, Set

import numpy as np

from common.L3_0_base import (
    BaseModule,
    LifecycleState,
    LifecycleEntity,
    BaseLifecycleManager,
)


from common.L1_0_definitions.types.research.liquid_neuron_types import NeuronState


class NeuronMetadata(LifecycleEntity):
    """单个神经元的完整元数据（继承自通用生命周期实体）

    在基类基础上扩展 SNN 特有的神经元信息
    """
    incoming_synapses: Set[int]
    outgoing_synapses: Set[int]
    spike_rate_history: List[float]

    def __init__(
        self,
        neuron_id: int,
        state: LifecycleState = LifecycleState.GROWING,
        creation_time: float = 0.0,
        last_spike_time: float = 0.0,
        total_spikes: int = 0,
        fitness: float = 0.0,
        energy: float = 1.0,
        age: int = 0,
    ):
        super().__init__(
            entity_id=neuron_id,
            state=state,
            creation_time=creation_time,
            last_active_time=last_spike_time,
            total_active_steps=total_spikes,
            fitness=fitness,
            energy=energy,
            age=age,
        )
        self.incoming_synapses = set()
        self.outgoing_synapses = set()
        self.spike_rate_history = []

    @property
    def neuron_id(self) -> int:
        return self.entity_id

    @property
    def last_spike_time(self) -> float:
        return self.last_active_time

    @last_spike_time.setter
    def last_spike_time(self, val: float):
        self.last_active_time = val

    @property
    def total_spikes(self) -> int:
        return self.total_active_steps

    @total_spikes.setter
    def total_spikes(self, val: int):
        self.total_active_steps = val


class Synapse:
    """单个突触的完整信息"""
    age: 'Any' = None
    delay: 'Any' = None
    last_modified: 'Any' = None
    post: 'Any' = None
    pre: 'Any' = None
    stp_factor: 'Any' = None

    def __init__(
        self,
        pre_neuron: int,
        post_neuron: int,
        weight: float,
        creation_time: float = 0.0,
        last_used: float = 0.0,
        usage_count: int = 0,
        plasticity: float = 0.01,
    ):
        self.pre_neuron = pre_neuron
        self.post_neuron = post_neuron
        self.weight = weight
        self.creation_time = creation_time
        self.last_used = last_used
        self.usage_count = usage_count
        self.plasticity = plasticity


class NeuronLifecycleManager(BaseLifecycleManager):
    """
    神经元生命周期管理器（继承自通用生命周期管理器）

    负责：
      - 神经元的生长、存活、死亡决策
      - 能量分配和管理
      - 突触修剪和新生
      - 适应性阈值调整

    复用基类的统一生命周期状态机，扩展 SNN 特有的突触管理功能
    """

    def __init__(
        self,
        num_neurons: int = 1000,
        max_neurons: int = 2000,
        min_neurons: int = 100,
        energy_budget: float = 100.0,
    ):
        super().__init__(
            initial_count=num_neurons,
            max_count=max_neurons,
            min_count=min_neurons,
            name='NeuronLifecycleManager',
        )
        self.num_neurons = num_neurons
        self.energy_budget = energy_budget
        self.synapses: List[Synapse] = []

    def _initialize_entities(self) -> None:
        """初始化神经元实体（GROWING状态）"""
        for i in range(self.initial_count):
            self.entities[i] = NeuronMetadata(
                neuron_id=i,
                state=LifecycleState.GROWING,
                energy=np.random.uniform(0.5, 1.0),
            )

    def _decide_state_transition(self, entity: LifecycleEntity) -> LifecycleState:
        """决定神经元状态转移（基类接口实现）

        根据神经元的适应度、能量、年龄等指标，
        计算下一个生命周期状态。
        """
        neuron = entity
        current_state = neuron.state
        fitness = neuron.fitness
        energy = neuron.energy
        age = neuron.age

        if current_state == LifecycleState.GROWING:
            if age > 50 and fitness > 0.4:
                return LifecycleState.ACTIVE
            elif age > 100 and fitness < 0.2:
                return LifecycleState.DYING

        elif current_state == LifecycleState.ACTIVE:
            if energy < 0.1:
                return LifecycleState.DORMANT
            elif fitness < 0.15:
                return LifecycleState.DYING

        elif current_state == LifecycleState.DORMANT:
            if energy > 0.6 and fitness > 0.3:
                return LifecycleState.ACTIVE
            elif age > 200:
                return LifecycleState.DYING

        elif current_state == LifecycleState.DYING:
            return LifecycleState.DEAD

        return current_state

    def _on_entity_death(self, entity_id: int) -> None:
        """神经元死亡时的回调（清理关联突触）"""
        self.synapses = [
            s for s in self.synapses
            if s.pre_neuron != entity_id and s.post_neuron != entity_id
        ]
        for n in self.entities.values():
            if isinstance(n, NeuronMetadata):
                n.incoming_synapses.discard(entity_id)
                n.outgoing_synapses.discard(entity_id)

    def update_neuron_state(
        self,
        neuron_id: int,
        spike_activity: float,
        performance: float,
        data_relevance: float = 0.5,
    ) -> None:
        """更新单个神经元的状态（兼容旧接口）"""
        self.update_entity(neuron_id, spike_activity, performance, data_relevance)

    def prune_dead_neurons(self) -> int:
        """清除已死亡的神经元并返回清除数量（兼容旧接口）"""
        return self.prune_dead()

    def grow_new_neurons(self, count: int = 10, target_region=None):
        """
        在高数据量区域生长新神经元（兼容旧接口）

        Args:
            count: 要生长的神经元数量
            target_region: 可选，指定优先生长的区域（与元胞自动机配合使用）
        """
        return self.grow(count)

    def prune_weak_synapses(self, pruning_ratio: float = 0.1):
        """修剪最弱的突触"""
        if not self.synapses:
            return 0

        sorted_synapses = sorted(
            self.synapses,
            key=lambda s: (s.weight * (1 + 0.1 * s.usage_count))
        )

        num_to_prune = int(len(sorted_synapses) * pruning_ratio)
        pruned = sorted_synapses[:num_to_prune]

        for syn in pruned:
            if syn.pre_neuron in self.entities:
                neuron = self.entities[syn.pre_neuron]
                if isinstance(neuron, NeuronMetadata):
                    neuron.outgoing_synapses.discard(syn.post_neuron)
            if syn.post_neuron in self.entities:
                neuron = self.entities[syn.post_neuron]
                if isinstance(neuron, NeuronMetadata):
                    neuron.incoming_synapses.discard(syn.pre_neuron)

        self.synapses = sorted_synapses[num_to_prune:]

        return num_to_prune

    def grow_new_synapses(self, connectivity_density: float = 0.1):
        """生长新的突触连接"""
        active_ids = self.get_active_ids()

        if len(active_ids) < 2:
            return 0

        new_synapses = 0
        max_possible = len(active_ids) * (len(active_ids) - 1)
        target_synapses = int(max_possible * connectivity_density)

        while len(self.synapses) < target_synapses:
            pre = int(np.random.choice(active_ids))
            post = int(np.random.choice(active_ids))

            pre_neuron = self.entities.get(pre)
            if pre == post:
                continue
            if pre_neuron and isinstance(pre_neuron, NeuronMetadata):
                if post in pre_neuron.outgoing_synapses:
                    continue

            self.synapses.append(Synapse(
                pre_neuron=pre,
                post_neuron=post,
                weight=np.random.uniform(0.01, 0.1)
            ))

            if pre_neuron and isinstance(pre_neuron, NeuronMetadata):
                pre_neuron.outgoing_synapses.add(post)
            post_neuron = self.entities.get(post)
            if post_neuron and isinstance(post_neuron, NeuronMetadata):
                post_neuron.incoming_synapses.add(pre)

            new_synapses += 1

        return new_synapses

    def allocate_energy(self, data_density: np.ndarray) -> np.ndarray:
        """
        根据数据密度分配能量给每个神经元

        与元胞自动机配合：高数据区域获得更多能量
        """
        neuron_energy = np.ones(len(self.entities))

        if data_density is not None and len(data_density) > 0:
            density_mean = np.mean(data_density)
            density_std = np.std(data_density) + 1e-6

            sorted_ids = sorted(self.entities.keys())
            for i, nid in enumerate(sorted_ids):
                if i < len(data_density):
                    normalized_density = (data_density[i] - density_mean) / density_std
                    energy_bonus = 0.2 * np.tanh(normalized_density)
                    neuron_energy[i] = np.clip(1.0 + energy_bonus, 0.5, 1.5)

        return neuron_energy

    def get_statistics(self) -> Dict[str, Any]:
        """获取生命周期管理的统计信息"""
        base_stats = super().get_statistics()
        base_stats.update({
            'total_synapses': len(self.synapses),
            'energy_budget': self.energy_budget,
        })
        return base_stats

    # [P1-fix 2026-07-30] 突触修剪: 针对深度学习权重张量的修剪
    # 生物学对应: 小胶质细胞吞噬无效突触 → 精简网络 → 提高效率
    def prune_weight_tensor(self, weight_tensor, threshold: float = 0.01,
                            dormant_steps: int = 0, current_step: int = 0):
        """修剪权重张量中绝对值低于阈值的连接

        模拟小胶质细胞的突触修剪功能：
        1. 标记 |w| < threshold 的权重为 DORMANT
        2. 超过宽限期仍低于阈值 → 清零 (DEAD)
        3. 返回修剪统计

        Args:
            weight_tensor: nn.Parameter 或 torch.Tensor, 2D权重矩阵
            threshold: 修剪阈值, |w| < threshold 的连接被标记
            dormant_steps: DORMANT 宽限期步数, 0=立即清零
            current_step: 当前训练步数, 用于宽限期计算

        Returns:
            dict: {
                'total': 总参数数,
                'pruned': 修剪数,
                'pruned_ratio': 修剪比例,
                'dormant': 当前DORMANT数,
                'sparsity': 修剪后稀疏度,
            }
        """
        import torch

        if not isinstance(weight_tensor, torch.Tensor):
            return {'total': 0, 'pruned': 0, 'pruned_ratio': 0.0,
                    'dormant': 0, 'sparsity': 0.0}

        w = weight_tensor.data if hasattr(weight_tensor, 'data') else weight_tensor
        total = w.numel()

        # 初始化或获取 DORMANT 掩码
        if not hasattr(self, '_weight_dormant_mask'):
            self._weight_dormant_mask = {}
        key = id(weight_tensor)
        if key not in self._weight_dormant_mask:
            self._weight_dormant_mask[key] = {
                'mask': torch.zeros_like(w, dtype=torch.bool),
                'dormant_since': {},
            }

        mask_info = self._weight_dormant_mask[key]
        dormant_mask = mask_info['mask']
        dormant_since = mask_info['dormant_since']

        # 1. 标记新的 DORMANT (|w| < threshold 且尚未标记)
        small_mask = w.abs() < threshold
        new_dormant = small_mask & (~dormant_mask)
        dormant_mask[new_dormant] = True
        for idx in torch.nonzero(new_dormant, as_tuple=False):
            tup = tuple(idx.tolist())
            dormant_since[tup] = current_step

        # 2. 清零超过宽限期的 DORMANT
        pruned_count = 0
        if dormant_steps > 0:
            # 有宽限期: 只清零超过宽限期的
            to_kill = torch.zeros_like(dormant_mask)
            for idx_tuple, since_step in list(dormant_since.items()):
                if current_step - since_step >= dormant_steps:
                    to_kill[idx_tuple] = True
                    del dormant_since[idx_tuple]
            w[to_kill] = 0.0
            dormant_mask[to_kill] = False  # 已清零不再标记DORMANT
            pruned_count = int(to_kill.sum().item())
        else:
            # 无宽限期: 立即清零所有 |w| < threshold
            w[small_mask] = 0.0
            dormant_mask[small_mask] = False
            pruned_count = int(small_mask.sum().item())
            dormant_since.clear()

        # 3. 统计
        current_dormant = int(dormant_mask.sum().item())
        zero_count = int((w == 0).sum().item())

        return {
            'total': total,
            'pruned': pruned_count,
            'pruned_ratio': pruned_count / max(total, 1),
            'dormant': current_dormant,
            'sparsity': zero_count / max(total, 1),
        }

    def sleep_consolidation(self, model, shrink_ratio: float = 0.2):
        """睡眠期突触整体缩小 (模拟睡眠稳态可塑性)

        生物学: 睡眠时突触整体缩小 ~20%, 防止饱和, 保留相对重要性

        Args:
            model: nn.Module, 遍历所有权重参数
            shrink_ratio: 缩小比例 (0.2 = 缩小20%)

        Returns:
            dict: {'layers_processed': 层数, 'total_params': 总参数数,
                   'avg_shrink': 平均缩小量}
        """
        import torch

        layers_processed = 0
        total_params = 0
        total_shrink = 0.0

        for name, param in model.named_parameters():
            if 'weight' not in name or param.dim() < 2:
                continue
            # 不缩小 LayerNorm 和 Embedding
            if 'norm' in name.lower() or 'embed' in name.lower():
                continue

            w = param.data
            # 整体缩小: w = w * (1 - shrink_ratio)
            # 但保留相对重要性: 大权重缩小少, 小权重缩小多
            abs_w = w.abs()
            max_w = abs_w.max().clamp(min=1e-8)
            relative = abs_w / max_w  # [0, 1]
            # 大权重缩小 shrink_ratio*0.5, 小权重缩小 shrink_ratio*1.5
            adaptive_shrink = shrink_ratio * (1.5 - relative * 1.0)
            w *= (1.0 - adaptive_shrink)

            layers_processed += 1
            total_params += w.numel()
            total_shrink += float(adaptive_shrink.mean().item())

        avg_shrink = total_shrink / max(layers_processed, 1)
        return {
            'layers_processed': layers_processed,
            'total_params': total_params,
            'avg_shrink': avg_shrink,
        }
