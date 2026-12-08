import numpy as np
from common.L3_0_base import BaseModule



class CellularGrid(BaseModule):
    """数据驱动的元胞自动机网格 — 与SNN神经元无缝对接

    与传统Conway的区别:
      Conway: 固定阈值 B3/S23, 为数学娱乐设计
      本实现: 动态阈值 = f(数据量, 能量), 为神经形态计算设计

    每个元胞是三重状态:
      state  [0,1] — 当前是否激活 (脉冲发放)
      energy [0,1] — 剩余算力/能量, 决定存亡门槛
      rules  [3]    — 可学习的 (survive_min, survive_max, birth_thresh)

    规则演化: 表现好的元胞的规则向邻居传播 (局部STDP式更新)
    """

    def __init__(self, height: int = 32, width: int = 32,
                 initial_density: float = 0.1):
        super().__init__(name='CellularGrid')
        self.H = height
        self.W = width
        self.state = np.random.choice(
            [0, 1], size=(height, width),
            p=[1 - initial_density, initial_density]
        ).astype(np.float32)

        self.energy = np.zeros((height, width), dtype=np.float32)
        self.data_processed = np.zeros((height, width), dtype=np.float32)

        self.survive_min = np.full((height, width), 2.0, dtype=np.float32)
        self.survive_max = np.full((height, width), 3.0, dtype=np.float32)
        self.birth_thresh = np.full((height, width), 2.5, dtype=np.float32)

        self.rule_lr = 0.01
        self.energy_decay = 0.95
        self.step_count = 0

    def feed(self, data: np.ndarray):
        """喂数据 — 活跃元胞消耗能量来'吃'数据, 获得新能量"""
        if data.shape != (self.H, self.W):
            data = data[:min(data.shape[0], self.H),
                       :min(data.shape[1], self.W)]
            padded = np.zeros((self.H, self.W), dtype=np.float32)
            padded[:data.shape[0], :data.shape[1]] = data
            data = padded

        energy_gain = data.astype(np.float32) * self.state
        self.energy = self.energy * self.energy_decay + energy_gain
        self.data_processed += data.astype(np.float32)

    def step(self) -> np.ndarray:
        """演化一步, 返回新状态网格"""
        neighbor_counts = self._count_neighbors()
        new_state = np.zeros_like(self.state)

        for y in range(self.H):
            for x in range(self.W):
                n = neighbor_counts[y, x]
                e = self.energy[y, x]
                d = self.data_processed[y, x]

                s_min = self.survive_min[y, x] - 0.1 * e
                s_max = self.survive_max[y, x] + 0.1 * e
                b_th = self.birth_thresh[y, x] - 0.05 * d

                if self.state[y, x] > 0:
                    if s_min <= n <= s_max and e > 0.05:
                        new_state[y, x] = 1
                    else:
                        new_state[y, x] = 0
                else:
                    if n >= max(b_th, 2.0) and d > 0.3:
                        new_state[y, x] = 1
                    else:
                        new_state[y, x] = 0

        self.state = new_state
        self.step_count += 1
        return self.state

    def evolve_rules(self):
        """两阶段规则演化:
          1. 局部自适应 — 每个元胞根据自身的数据/能量表现微调规则
          2. 全局传播   — 表现最好的元胞的规则向邻居扩散

          元胞存活条件: 需要恰好n个邻居, e能量和d数据量动态调整门槛
          能量高的元胞: 门槛放宽(容易存活)
          数据多的区域: 诞生门槛降低(容易新生)
        """
        if self.step_count < 5:
            return

        fitness = self.energy * self.data_processed
        if np.max(fitness) <= 0:
            return

        local_lr = self.rule_lr * 0.3
        mask = (self.data_processed > 0) & (self.energy > 0.01)
        self.survive_min[mask] = np.clip(
            self.survive_min[mask] - local_lr * self.energy[mask] * 0.5,
            0.0, 5.0)
        self.birth_thresh[mask] = np.clip(
            self.birth_thresh[mask] - local_lr * self.data_processed[mask] * 0.01,
            0.0, 8.0)

        by, bx = np.unravel_index(np.argmax(fitness), fitness.shape)

        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                ny = (by + dy) % self.H
                nx = (bx + dx) % self.W

                lr = self.rule_lr / (1 + abs(dy) + abs(dx))
                self.survive_min[ny, nx] = np.clip(
                    self.survive_min[ny, nx] * (1 - lr)
                    + self.survive_min[by, bx] * lr,
                    0.0, 5.0)
                self.survive_max[ny, nx] = np.clip(
                    self.survive_max[ny, nx] * (1 - lr)
                    + self.survive_max[by, bx] * lr,
                    self.survive_min[ny, nx], 8.0)
                self.birth_thresh[ny, nx] = np.clip(
                    self.birth_thresh[ny, nx] * (1 - lr)
                    + self.birth_thresh[by, bx] * lr,
                    0.0, 8.0)

    def _count_neighbors(self) -> np.ndarray:
        """向量化摩尔邻域计数"""
        p = np.pad(self.state, 1, mode='wrap')
        return (p[0:-2, 0:-2] + p[0:-2, 1:-1] + p[0:-2, 2:]
                + p[1:-1, 0:-2] + p[1:-1, 2:]
                + p[2:, 0:-2] + p[2:, 1:-1] + p[2:, 2:])

    def step_with_feed(self, data: np.ndarray) -> np.ndarray:
        """喂数据 + 演化一步 + 规则传播 (一次完整迭代)"""
        self.feed(data)
        new_state = self.step()
        self.evolve_rules()
        return new_state

    def get_spike_map(self) -> np.ndarray:
        """返回脉冲发放图 — 直接对接SNN编码器"""
        return self.state.astype(np.float32)

    def get_statistics(self) -> dict:
        return {
            "active_ratio": float(np.mean(self.state)),
            "mean_energy": float(np.mean(self.energy)),
            "mean_data": float(np.mean(self.data_processed)),
            "survive_min_mean": float(np.mean(self.survive_min)),
            "survive_max_mean": float(np.mean(self.survive_max)),
            "birth_thresh_mean": float(np.mean(self.birth_thresh)),
            "step": self.step_count,
        }


def cellular_to_spike_train(grid: CellularGrid,
                              num_neurons: int = 256) -> np.ndarray:
    """将元胞网格的脉冲模式编码为SNN可用的脉冲序列

    32×32 网格 → 256个输入神经元 → 每个神经元对网格区域的脉冲计数
    """
    state = grid.get_spike_map()
    h, w = state.shape
    patch_h, patch_w = max(1, h // 16), max(1, w // 16)
    spikes = np.zeros(num_neurons, dtype=np.float32)
    idx = 0
    for y in range(0, h, patch_h):
        for x in range(0, w, patch_w):
            if idx >= num_neurons:
                break
            patch = state[y:y+patch_h, x:x+patch_w]
            spikes[idx] = float(np.mean(patch))
            idx += 1
    return spikes
