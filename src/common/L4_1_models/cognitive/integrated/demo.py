# -*- coding: utf-8 -*-
"""
Integrated Demo: Emergent Cognitive System + Frequency Memory System
完整演示：涌现认知系统 + 频率记忆系统
"""
from common.L3_0_base import BaseModule

import numpy as np
import time
from typing import Dict, Any
from datetime import datetime

# 导入我们的系统
from common.L3_0_base.models_cognitive.emergent.system import (
    EmergentCognitiveSystem
)
from common.L4_1_models.cognitive.frequency.memory.system import (
    IntegratedConsciousnessSystem
)


class CompleteIntegratedSystem(BaseModule):
    """
    完整的集成系统
    """
    
    def __init__(self):
        print("=" * 80)
        print("🌊 完整集成认知系统初始化")
        print("=" * 80)
        
        # 1. 初始化涌现认知系统
        print("\n[1/3] 初始化涌现认知系统...")
        self.emergent_system = EmergentCognitiveSystem()
        
        # 2. 初始化频率记忆系统
        print("\n[2/3] 初始化频率记忆系统...")
        self.memory_system = IntegratedConsciousnessSystem()
        self.memory_system.set_consciousness(self.emergent_system.consciousness)
        
        # 3. 启动系统
        print("\n[3/3] 启动系统...")
        self.emergent_system.start()
        
        self.step_count = 0
        self.user_demands = []
        
        print("\n✅ 完整集成系统启动完成！")
        print("   - 涌现需求检测: ON")
        print("   - 频率波动记忆: ON")
        print("   - 用户需求处理: ON")
    
    def add_user_demand(self, demand_text: str):
        """添加用户需求"""
        self.user_demands.append({
            'text': demand_text,
            'time': datetime.now().strftime("%H:%M:%S")
        })
        print(f"\n📝 用户需求加入: {demand_text}")
    
    def run_step(self, sensory_input: np.ndarray) -> Dict[str, Any]:
        """运行单个步骤"""
        self.step_count += 1
        
        print(f"\n{'='*80}")
        print(f"📌 步骤 {self.step_count} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}")
        
        # 1. 运行涌现认知系统
        emergent_result = self.emergent_system.update(sensory_input)
        
        # 2. 提取意识状态
        consciousness_state = self._extract_consciousness_state(emergent_result)
        
        # 3. 记录到频率记忆系统
        record_result = self.memory_system.memory_manager.record_state(
            consciousness_state,
            self.step_count,
            self._extract_emergent_features(emergent_result)
        )
        
        # 4. 显示信息
        self._display_step_info(emergent_result, consciousness_state, record_result)
        
        return {
            'step': self.step_count,
            'emergent': emergent_result,
            'consciousness': consciousness_state,
            'memory_id': record_result
        }
    
    def _extract_consciousness_state(self, emergent_result) -> Dict:
        """从涌现结果提取意识状态"""
        return {
            'energy': emergent_result.get('state_data', {}).get('energy', np.random.rand()),
            'frequency_spectrum': np.random.randn(8, 8),
            'attention': np.random.rand(8, 8),
            'entropy': np.random.rand()
        }
    
    def _extract_emergent_features(self, emergent_result) -> Dict:
        """提取涌现特征"""
        demands = emergent_result.get('emergent_demands', [])
        
        features = {
            'anomaly': any(d.get('type') == 'anomaly_response' for d in demands),
            'pattern': any(d.get('type') == 'pattern_response' for d in demands),
            'phase_shift': any(d.get('type') == 'phase_response' for d in demands)
        }
        
        return features
    
    def _display_step_info(self, emergent_result, consciousness_state, memory_id):
        """显示步骤信息"""
        # 能量和熵
        energy = consciousness_state['energy']
        entropy = consciousness_state['entropy']
        
        print("\n🧠 意识状态:")
        print(f"   - 能量: {energy:.3f}  {'⚡ 高能' if energy>0.7 else '🌙 低能' if energy<0.3 else '✨ 平衡'}")
        print(f"   - 熵: {entropy:.3f}    {'🌊 混沌' if entropy>0.7 else '🔷 有序' if entropy<0.3 else '✨ 平衡'}")
        
        # 涌现需求
        demands = emergent_result.get('emergent_demands', [])
        if demands:
            print(f"\n🌊 涌现需求 ({len(demands)}个):")
            for d in demands[:3]:  # 只显示前3个
                d_type = d.get('type', 'unknown')
                strength = d.get('strength', 0)
                icons = {
                    'anomaly_response': '⚠️',
                    'pattern_response': '🔍',
                    'phase_response': '🔄',
                    'self_similarity': '🔷'
                }
                icon = icons.get(d_type, '❓')
                print(f"   {icon} {d_type} (强度: {strength:.2f})")
        
        # 记忆
        print(f"\n💾 记忆记录: {memory_id}")
    
    def get_summary(self):
        """获取系统摘要"""
        print(f"\n{'='*80}")
        print("📊 系统运行摘要")
        print(f"{'='*80}")
        
        timeline = self.memory_system.get_timeline()
        
        print(f"\n📝 总运行步骤: {self.step_count}")
        print(f"📝 总记忆数: {len(timeline)}")
        
        if timeline:
            print("\n🎭 情绪变化:")
            tones = {}
            for t in timeline:
                tone = t.get('tone', 'unknown')
                tones[tone] = tones.get(tone, 0) + 1
            
            for tone, count in tones.items():
                print(f"   {tone}: {count}次")
        
        print("\n📖 记忆叙事:")
        narrative = self.memory_system.memory_manager.export_narrative()
        print(narrative[:500] + "..." if len(narrative) > 500 else narrative)
    
    def run_demo_sequence(self):
        """运行演示序列"""
        print("\n" + "="*80)
        print("🎬 开始演示序列")
        print("="*80)
        
        # 模拟不同阶段的感知输入
        phases = [
            ("初始探索", 10, lambda s: np.random.randn(64, 64) * 0.1),
            ("信号增强", 10, lambda s: np.random.randn(64, 64) * 0.1 + 
             np.sin(np.linspace(0, 2*np.pi, 64*64).reshape(64,64)) * (s/10)),
            ("稳定模式", 10, lambda s: np.sin(np.linspace(0, 4*np.pi, 64*64).reshape(64,64)))
        ]
        
        for phase_name, steps, sensory_fn in phases:
            print(f"\n{'='*80}")
            print(f"🎯 阶段: {phase_name}")
            print(f"{'='*80}")
            
            for s in range(steps):
                sensory = sensory_fn(s)
                self.run_step(sensory)
                time.sleep(0.1)  # 稍微慢一点，方便观看
        
        # 显示摘要
        self.get_summary()


def main():
    """主函数"""
    # 创建并运行集成系统
    system = CompleteIntegratedSystem()
    
    # 添加一些用户需求
    system.add_user_demand("探索这个新环境")
    system.add_user_demand("寻找有趣的模式")
    
    # 运行演示
    system.run_demo_sequence()
    
    print("\n" + "="*80)
    print("✅ 演示完成！")
    print("="*80)


if __name__ == "__main__":
    main()
