# -*- coding: utf-8 -*-
"""
minimal_cognitive_system.py
最小认知系统 - 约200行核心架构实现

这是一个最小可运行的认知系统，展示了核心认知循环的本质：
- 意识矩阵：动态状态
- 记忆系统：时序记忆
- 执行器：需求处理
- 认知循环：感知→意识→执行→记忆
"""

import numpy as np
import time
from typing import Dict, List
from collections import deque


from common.L3_0_base import BaseModule
class MinimalConsciousness(BaseModule):
    """最小意识矩阵
    
    核心功能：
    1. 维持动态状态
    2. 从感知输入更新
    3. 涌现需求（基于能量）
    """
    
    def __init__(self):
        # 意识状态矩阵 (10个时间步 x 64维特征)
        self.state = np.random.randn(10, 64) * 0.15  # 初始化适中噪声
        self.energy = 0.5  # 意识能量
        self.history = deque(maxlen=100)  # 能量历史
    
    def update(self, sensory: np.ndarray) -> Dict:
        """更新意识状态
        
        Args:
            sensory: 感知输入 (>=64维)
            
        Returns:
            包含能量和涌现需求的状态字典
        """
        # 状态滚动更新（保留最近10步）
        self.state = np.roll(self.state, 1, axis=0)
        # 动态平衡：60%保留惯性 + 40%新感知
        self.state[0] = 0.6 * self.state[1] + 0.4 * sensory[:64] * 0.8
        
        # 计算意识能量（动态归一化到0-1）
        energy_raw = np.linalg.norm(self.state)
        self.energy = np.tanh(energy_raw / 6)  # 适中的分母
        
        # 涌现需求机制（简化版：低能量时探索，高能量时休息）
        demands = []
        if self.energy < 0.5:
            demands.append({
                'type': 'explore',
                'urgency': 1 - self.energy,
                'description': '低能量状态，需要探索'
            })
        elif self.energy > 0.8:
            demands.append({
                'type': 'rest',
                'urgency': self.energy - 0.7,
                'description': '高能量状态，需要休息'
            })
        
        # 记录能量历史
        self.history.append(self.energy)
        
        return {
            'energy': self.energy,
            'demands': demands,
            'state': self.state.copy()
        }


class MinimalMemory(BaseModule):
    """最小记忆系统
    
    核心功能：
    1. 存储意识状态、需求、执行结果
    2. 支持历史回忆
    3. 自动管理容量
    """
    
    def __init__(self, max_memories: int = 100):
        self.memories: List[Dict] = []
        self.max_memories = max_memories
    
    def store(self, state: Dict, demands: List, results: List):
        """存储一次认知循环的完整状态
        
        Args:
            state: 意识状态
            demands: 涌现需求
            results: 执行结果
        """
        memory = {
            'time': time.time(),
            'datetime': time.strftime('%Y-%m-%d %H:%M:%S'),
            'energy': state['energy'],
            'demands_count': len(demands),
            'demands': demands,
            'results': results
        }
        
        self.memories.append(memory)
        
        # 自动清理旧记忆
        if len(self.memories) > self.max_memories:
            self.memories.pop(0)
    
    def recall(self, n: int = 10) -> List[Dict]:
        """回忆最近的记忆
        
        Args:
            n: 回忆条数
            
        Returns:
            记忆列表
        """
        return self.memories[-n:]
    
    def recall_by_energy(self, target_energy: float, tolerance: float = 0.1) -> List[Dict]:
        """按能量状态回忆
        
        Args:
            target_energy: 目标能量
            tolerance: 容差
            
        Returns:
            相似能量状态的记忆
        """
        return [
            m for m in self.memories
            if abs(m['energy'] - target_energy) < tolerance
        ]


class MinimalExecutor(BaseModule):
    """最小执行器
    
    核心功能：
    1. 理解需求类型
    2. 执行对应操作
    3. 返回执行结果
    """
    
    def execute(self, demands: List, consciousness: object) -> List:
        """执行需求列表
        
        Args:
            demands: 需求列表
            consciousness: 意识对象引用，用于反馈调节
            
        Returns:
            执行结果列表
        """
        results = []
        for demand in demands:
            result = self._execute_one(demand, consciousness)
            results.append(result)
        return results
    
    def _execute_one(self, demand: Dict, consciousness: object) -> Dict:
        """执行单个需求（会改变意识状态形成闭环）
        
        Args:
            demand: 单个需求
            consciousness: 意识对象引用，用于反馈调节
            
        Returns:
            执行结果
        """
        demand_type = demand.get('type', 'unknown')
        
        if demand_type == 'explore':
            # 模拟探索：生成随机数据，并温和提升意识能量
            exploration_result = np.random.randn(10)
            # 探索后温和注入能量
            consciousness.state[0] += np.random.randn(64) * 0.15
            return {
                'action': 'explore',
                'result': exploration_result,
                'result_summary': f'探索完成，发现{len(exploration_result)}个新数据点，能量温和提升',
                'success': True
            }
        elif demand_type == 'rest':
            # 模拟休息：直接衰减整个意识矩阵的能量
            consciousness.state *= 0.75  # 整体衰减，降低整体能量
            return {
                'action': 'rest',
                'result': '休息完成',
                'result_summary': '成功休息，整体能量得到有效调节',
                'success': True
            }
        else:
            return {
                'action': 'unknown',
                'result': None,
                'result_summary': f'未知需求类型: {demand_type}',
                'success': False
            }


class MinimalCognitiveSystem(BaseModule):
    """最小认知系统 - 核心认知循环
    
    这是整个认知架构的最小可运行版本，
    展示了认知循环的本质：感知→意识→执行→记忆
    """
    
    def __init__(self):
        # 核心认知组件
        self.consciousness = MinimalConsciousness()
        self.memory = MinimalMemory()
        self.executor = MinimalExecutor()
        
        # 统计信息
        self.step_count = 0
        self.start_time = time.time()
        
        print("🎉 最小认知系统初始化完成！")
        print(f"   意识矩阵: {self.consciousness.state.shape}")
        print(f"   记忆容量: {self.memory.max_memories}")
    
    def step(self, sensory: np.ndarray) -> Dict:
        """执行一次完整认知循环
        
        Args:
            sensory: 感知输入
            
        Returns:
            循环结果
        """
        self.step_count += 1
        
        # 1. 感知更新意识
        state = self.consciousness.update(sensory)
        
        # 2. 执行需求（带意识状态反馈）
        results = self.executor.execute(state['demands'], self.consciousness)
        
        # 3. 记忆存储
        self.memory.store(state, state['demands'], results)
        
        # 4. 构建返回结果
        return {
            'step': self.step_count,
            'energy': state['energy'],
            'demands': state['demands'],
            'results': results,
            'memories_count': len(self.memory.memories)
        }
    
    def run_n_steps(self, n_steps: int, verbose: bool = True):
        """连续运行N步认知循环
        
        Args:
            n_steps: 步数
            verbose: 是否打印进度
        """
        print(f"\n🚀 开始运行 {n_steps} 步认知循环...")
        
        for i in range(n_steps):
            # 随机生成感知输入
            sensory = np.random.randn(64)
            
            # 执行一步
            result = self.step(sensory)
            
            # 打印进度
            if verbose and (i % 5 == 0 or i == n_steps - 1):
                energy = result['energy']
                demand_count = len(result['demands'])
                print(f"   Step {i+1:3d}: 能量={energy:.3f}, "
                      f"需求数={demand_count}, "
                      f"记忆数={result['memories_count']}")
        
        print(f"\n✅ 认知循环运行完成！共 {n_steps} 步")
    
    def get_statistics(self) -> Dict:
        """获取系统统计信息
        
        Returns:
            统计字典
        """
        memories = self.memory.memories
        if not memories:
            return {}
        
        energies = [m['energy'] for m in memories]
        demands_counts = [m['demands_count'] for m in memories]
        
        return {
            'total_steps': self.step_count,
            'running_seconds': time.time() - self.start_time,
            'memories_count': len(memories),
            'energy_mean': np.mean(energies),
            'energy_std': np.std(energies),
            'energy_min': np.min(energies),
            'energy_max': np.max(energies),
            'demands_total': np.sum(demands_counts),
            'demands_per_step_mean': np.mean(demands_counts)
        }
    
    def print_summary(self):
        """打印系统摘要"""
        stats = self.get_statistics()
        
        print(f"\n{'='*70}")
        print("📊 最小认知系统 - 运行摘要")
        print(f"{'='*70}")
        print(f"   总步数: {stats['total_steps']}")
        print(f"   运行时长: {stats['running_seconds']:.2f}秒")
        print(f"   记忆条数: {stats['memories_count']}")
        print(f"   能量范围: {stats['energy_min']:.3f} ~ {stats['energy_max']:.3f}")
        print(f"   平均能量: {stats['energy_mean']:.3f} (±{stats['energy_std']:.3f})")
        print(f"   总需求数: {stats['demands_total']}")
        print(f"   每步平均需求: {stats['demands_per_step_mean']:.2f}")
        print(f"{'='*70}")


# 运行示例
if __name__ == "__main__":
    print("="*70)
    print("🧠 最小认知系统 - 核心架构演示")
    print("="*70)
    
    # 创建系统
    system = MinimalCognitiveSystem()
    
    # 运行50步认知循环
    system.run_n_steps(50, verbose=True)
    
    # 回忆最近10条记忆
    print("\n📝 最近10条记忆摘要:")
    recent_memories = system.memory.recall(10)
    for i, m in enumerate(recent_memories):
        print(f"   [{m['datetime']}] 能量={m['energy']:.3f}, "
              f"需求数={m['demands_count']}")
    
    # 打印摘要
    system.print_summary()
    
    print("\n✅ 演示完成！")
