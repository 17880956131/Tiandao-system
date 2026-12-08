# -*- coding: utf-8 -*-
# DEPRECATED: EmergentConsciousnessMatrix 与 CognitiveMatrixCore 功能重叠
# （4D 矩阵 + 感知编码 + 涌现需求），属于概念命名变体。
# 新代码请使用：common.L4_1_models.matrix.core.CognitiveMatrixCore
# 重导出：common.L4_1_models.matrix.EmergentConsciousnessMatrix → CognitiveMatrixCore
# 整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
"""
emergent_cognitive_system.py
涌现式认知系统：需求从矩阵动态中自然涌现，无预设
"""

import numpy as np
import time
import heapq
import threading
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

from common.L3_0_base import BaseModule


# ==================== 1. 需求定义 ====================

class DemandSource(Enum):
    """需求来源"""
    USER = "user"
    CONSCIOUSNESS = "consciousness"
    SYSTEM = "system"


class DemandPriority(Enum):
    """需求优先级"""
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


@dataclass
class Demand:
    """需求实体"""
    id: str
    source: DemandSource
    source_id: str
    type: str
    content: Dict
    priority: DemandPriority
    created_at: float = field(default_factory=time.time)
    urgency: float = 1.0
    context: Dict = field(default_factory=dict)
    trigger: Optional[Dict] = None
    strength: float = 1.0
    
    def __lt__(self, other):
        return (self.priority.value, -self.urgency) < (other.priority.value, -other.urgency)


# ==================== 2. 需求涌现检测器 ====================

class EmergentDemandDetector:
    """
    需求涌现检测器
    不预设任何需求类型，从矩阵的动态中检测涌现模式
    """
    
    def __init__(self, history_length: int = 100):
        self.history_length = history_length
        
        # 矩阵状态历史
        self.state_history = deque(maxlen=history_length)
        self.energy_history = deque(maxlen=history_length)
        self.entropy_history = deque(maxlen=history_length)
        
        # 涌现模式库（动态构建，不是预设）
        self.emergent_patterns = {}
        self.pattern_lifetime = {}
        
        # 需求候选池
        self.demand_candidates = []
        
        # 基线（动态计算）
        self.baseline = None
        self.baseline_updated_at = 0
    
    def update(self, matrix_state: np.ndarray, metadata: Dict) -> List[Dict]:
        """
        更新检测器，返回涌现的需求
        不预设任何规则，纯粹从数据中检测
        """
        # 1. 记录状态
        energy = float(np.linalg.norm(matrix_state))
        entropy = float(self._compute_entropy(matrix_state))
        
        self.state_history.append(matrix_state.copy())
        self.energy_history.append(energy)
        self.entropy_history.append(entropy)
        
        # 2. 动态更新基线（滑动窗口）
        self._update_baseline()
        
        # 3. 检测异常模式（偏离基线）
        anomalies = self._detect_anomalies(energy, entropy, matrix_state)
        
        # 4. 检测重复模式（周期性）
        patterns = self._detect_patterns(matrix_state)
        
        # 5. 检测突变（相变）
        phase_shifts = self._detect_phase_shifts(energy, entropy)
        
        # 6. 检测自相似性（分形特征）
        self_similarity = self._compute_self_similarity(matrix_state)
        
        # 7. 组合所有涌现特征，生成需求
        demands = self._generate_emergent_demands(
            anomalies, patterns, phase_shifts, self_similarity, 
            energy, entropy, metadata
        )
        
        return demands
    
    def _compute_entropy(self, matrix: np.ndarray) -> float:
        """计算信息熵"""
        flat = matrix.flatten()
        probs = np.abs(flat) / (np.sum(np.abs(flat)) + 1e-8)
        entropy = -np.sum(probs * np.log2(probs + 1e-8))
        return min(1.0, entropy / 10)
    
    def _update_baseline(self):
        """动态更新基线"""
        if len(self.energy_history) < 50:
            return
        
        # 每100步更新一次基线
        now = time.time()
        if now - self.baseline_updated_at < 10:
            return
        
        self.baseline = {
            'energy_mean': np.mean(list(self.energy_history)[-100:]),
            'energy_std': np.std(list(self.energy_history)[-100:]),
            'entropy_mean': np.mean(list(self.entropy_history)[-100:]),
            'entropy_std': np.std(list(self.entropy_history)[-100:]),
            'updated_at': now
        }
        self.baseline_updated_at = now
    
    def _detect_anomalies(self, energy: float, entropy: float, matrix: np.ndarray) -> List[Dict]:
        """检测异常模式"""
        anomalies = []
        
        if self.baseline is None:
            return anomalies
        
        # 能量异常（尺度下限防退化：基线近常数时 std→0 会放大 z_score 至 1e8）
        energy_mean = float(self.baseline['energy_mean'])
        energy_scale = max(float(self.baseline['energy_std']), abs(energy_mean) * 0.01, 1e-6)
        energy_z = float(np.clip((energy - energy_mean) / energy_scale, -100.0, 100.0))
        if abs(energy_z) > 2.5:
            anomalies.append({
                'type': 'energy_anomaly',
                'z_score': energy_z,
                'value': energy,
                'direction': 'high' if energy_z > 0 else 'low'
            })
        
        # 熵异常（同样施加尺度下限与截断）
        entropy_mean = float(self.baseline['entropy_mean'])
        entropy_scale = max(float(self.baseline['entropy_std']), abs(entropy_mean) * 0.01, 1e-6)
        entropy_z = float(np.clip((entropy - entropy_mean) / entropy_scale, -100.0, 100.0))
        if abs(entropy_z) > 2.5:
            anomalies.append({
                'type': 'entropy_anomaly',
                'z_score': entropy_z,
                'value': entropy,
                'direction': 'high' if entropy_z > 0 else 'low'
            })
        
        return anomalies
    
    def _detect_patterns(self, matrix: np.ndarray) -> List[Dict]:
        """检测重复模式（不预设模式类型）"""
        patterns = []
        
        if len(self.state_history) < 20:
            return patterns
        
        current_flat = matrix.flatten()
        
        for i, past_state in enumerate(list(self.state_history)[-50:]):
            past_flat = past_state.flatten()
            similarity = np.corrcoef(current_flat, past_flat)[0, 1]
            
            if similarity > 0.85:
                period = len(self.state_history) - i - 1
                
                pattern_key = f"period_{period}"
                if pattern_key not in self.emergent_patterns:
                    self.emergent_patterns[pattern_key] = {
                        'first_seen': time.time(),
                        'occurrences': 0,
                        'similarity': similarity
                    }
                
                self.emergent_patterns[pattern_key]['occurrences'] += 1
                self.emergent_patterns[pattern_key]['similarity'] = \
                    0.9 * self.emergent_patterns[pattern_key]['similarity'] + 0.1 * similarity
                
                patterns.append({
                    'type': 'repeating_pattern',
                    'period': period,
                    'similarity': similarity,
                    'occurrences': self.emergent_patterns[pattern_key]['occurrences']
                })
                break
        
        return patterns
    
    def _detect_phase_shifts(self, energy: float, entropy: float) -> List[Dict]:
        """检测相变（状态突变）"""
        phase_shifts = []
        
        if len(self.energy_history) < 10:
            return phase_shifts
        
        energy_delta = energy - self.energy_history[-2] if len(self.energy_history) >= 2 else 0
        
        if abs(energy_delta) > 0.5:
            phase_shifts.append({
                'type': 'phase_shift',
                'magnitude': abs(energy_delta),
                'direction': 'increase' if energy_delta > 0 else 'decrease',
                'from': self.energy_history[-2],
                'to': energy
            })
        
        return phase_shifts
    
    def _compute_self_similarity(self, matrix: np.ndarray) -> float:
        """计算自相似性（分形特征）"""
        if len(self.state_history) < 10:
            return 0.5
        
        current = matrix.flatten()
        correlations = []
        
        for lag in [1, 2, 5, 10, 20]:
            if len(self.state_history) > lag:
                past = self.state_history[-lag-1].flatten()
                corr = np.corrcoef(current, past)[0, 1]
                correlations.append(corr)
        
        if correlations:
            decay = np.polyfit(range(len(correlations)), correlations, 1)[0]
            return max(0, min(1, 1 - abs(decay)))
        
        return 0.5
    
    def _generate_emergent_demands(self, anomalies: List, patterns: List, phase_shifts: List, 
                                   self_similarity: float, energy: float, entropy: float,
                                   metadata: Dict) -> List[Dict]:
        """
        从涌现特征生成需求
        需求的内容完全由特征决定，不是预设的
        """
        demands = []
        
        for anomaly in anomalies:
            demand = {
                'type': 'anomaly_response',
                'trigger': anomaly,
                'content': {
                    'description': f"检测到{anomaly['type']}",
                    'z_score': anomaly.get('z_score', 0),
                    'value': anomaly.get('value', 0),
                    'direction': anomaly.get('direction', 'unknown')
                },
                'strength': min(1.0, abs(anomaly.get('z_score', 0)) / 5)
            }
            demands.append(demand)
        
        for pattern in patterns:
            demand = {
                'type': 'pattern_response',
                'trigger': pattern,
                'content': {
                    'description': f"检测到周期为{pattern['period']}的重复模式",
                    'period': pattern['period'],
                    'similarity': pattern['similarity'],
                    'occurrences': pattern['occurrences']
                },
                'strength': pattern['similarity'] * min(1.0, pattern['occurrences'] / 10)
            }
            demands.append(demand)
        
        for shift in phase_shifts:
            demand = {
                'type': 'phase_response',
                'trigger': shift,
                'content': {
                    'description': "检测到状态相变",
                    'magnitude': shift['magnitude'],
                    'direction': shift['direction'],
                    'from': shift['from'],
                    'to': shift['to']
                },
                'strength': min(1.0, shift['magnitude'])
            }
            demands.append(demand)
        
        if self_similarity > 0.85:
            demand = {
                'type': 'self_similarity',
                'trigger': {'self_similarity': self_similarity},
                'content': {
                    'description': "检测到高度自相似结构",
                    'self_similarity': self_similarity
                },
                'strength': self_similarity
            }
            demands.append(demand)
        
        return demands


# ==================== 3. 涌现式意识矩阵 ====================

class EmergentConsciousnessMatrix(BaseModule):
    """
    涌现式意识矩阵
    需求从矩阵动态中自然涌现，不预设任何需求类型
    """
    
    def __init__(self, dims: Tuple[int, int, int, int] = (64, 128, 64, 240)):
        super().__init__(name='EmergentConsciousnessMatrix')
        self.dims = dims
        self.matrix = np.zeros(dims)
        self.current_step = 0
        
        self.detector = EmergentDemandDetector()
        self.emergent_demands = []
        
        self.adaptive_params = {
            'sensitivity': 0.5,
            'inertia': 0.9
        }
        
        self.learning_history = []
        self.consciousness_energy = 0.0
    
    def update(self, sensory_input: np.ndarray) -> Dict:
        """更新意识矩阵"""
        encoded = self._encode_sensory(sensory_input)
        
        new_state = self.adaptive_params['inertia'] * self.matrix[self.current_step % self.dims[0]] + \
                    (1 - self.adaptive_params['inertia']) * encoded
        self.matrix[self.current_step % self.dims[0]] = new_state
        self.current_step += 1
        
        current_state = self.matrix[self.current_step % self.dims[0]]
        self.consciousness_energy = float(np.linalg.norm(self.matrix))
        
        metadata = {
            'step': self.current_step,
            'sensitivity': self.adaptive_params['sensitivity']
        }
        emergent_demands = self.detector.update(current_state, metadata)
        
        self.emergent_demands.extend(emergent_demands)
        
        if emergent_demands:
            self._adapt_from_demands(emergent_demands)
        
        return {
            'state': current_state,
            'energy': self.consciousness_energy,
            'emergent_demands': emergent_demands,
            'adaptive_params': self.adaptive_params
        }
    
    def _encode_sensory(self, sensory: np.ndarray) -> np.ndarray:
        target_size = self.dims[1] * self.dims[2] * self.dims[3]
        if sensory.size > target_size:
            sensory = sensory[:target_size]
        else:
            sensory = np.pad(sensory, (0, target_size - sensory.size))
        return sensory.reshape(self.dims[1], self.dims[2], self.dims[3])
    
    def _adapt_from_demands(self, demands: List[Dict]):
        avg_strength = np.mean([d.get('strength', 0.5) for d in demands])
        
        if len(demands) > 2 and avg_strength > 0.7:
            self.adaptive_params['sensitivity'] = min(0.9, self.adaptive_params['sensitivity'] + 0.01)
        elif len(self.emergent_demands) > 10:
            recent = self.emergent_demands[-50:]
            if len(recent) < 10:
                self.adaptive_params['sensitivity'] = max(0.1, self.adaptive_params['sensitivity'] - 0.005)
        
        self.adaptive_params['sensitivity'] = np.clip(self.adaptive_params['sensitivity'], 0.1, 0.95)
        
        self.learning_history.append({
            'timestamp': time.time(),
            'demand_count': len(demands),
            'avg_strength': avg_strength,
            'new_sensitivity': self.adaptive_params['sensitivity']
        })
    
    def feedback(self, demand_id: str, result: Any):
        for i, demand in enumerate(self.emergent_demands):
            if isinstance(demand, dict) and demand.get('id') == demand_id:
                demand['feedback'] = {
                    'result': result,
                    'time': time.time()
                }
                break
    
    def get_state(self) -> Dict:
        return {
            'step': self.current_step,
            'energy': self.consciousness_energy,
            'adaptive_params': self.adaptive_params,
            'emergent_demands_count': len(self.emergent_demands),
            'recent_demands': self.emergent_demands[-10:] if self.emergent_demands else []
        }


# ==================== 4. 需求调度器 ====================

class DemandScheduler:
    """需求调度器"""
    
    def __init__(self):
        self.demand_queue = []
        self.demand_history = []
        self._lock = threading.Lock()
        
        self.handlers = {}
        self.running = False
        self.worker_thread = None
    
    def register_handler(self, demand_type: str, handler: callable):
        self.handlers[demand_type] = handler
        print(f"📌 注册处理器: {demand_type}")
    
    def submit(self, demand: Demand):
        with self._lock:
            heapq.heappush(self.demand_queue, demand)
            self.demand_history.append(demand)
            print(f"📥 需求入队: [{demand.source.value}] {demand.type} (强度: {demand.strength:.2f})")
    
    def start(self):
        self.running = True
        self.worker_thread = threading.Thread(target=self._process_loop)
        self.worker_thread.daemon = True
        self.worker_thread.start()
        print("🚀 需求调度器已启动")
    
    def stop(self):
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
    
    def _process_loop(self):
        while self.running:
            demand = None
            with self._lock:
                if self.demand_queue:
                    demand = heapq.heappop(self.demand_queue)
            
            if demand:
                self._process_demand(demand)
            else:
                time.sleep(0.01)
    
    def _process_demand(self, demand: Demand):
        # [积木] 处理端防自激：同类需求短窗口去重。
        # 恒定状态反复产生同类需求（如 pattern_response/self_similarity 恒定为空转误报），
        # 若反复处理会"处理→再检测→再入队→再处理"自激振荡耗尽资源崩溃。此处全局兜底切断。
        now = time.time()
        last = getattr(self, '_last_processed', {})
        if demand.type in last and now - last[demand.type] < 1.5:
            return  # 同类需求刚处理过（<1.5s），跳过防自激
        last[demand.type] = now
        self._last_processed = last

        print(f"⚙️ 处理需求: [{demand.source.value}] {demand.type}")
        
        handler = self.handlers.get(demand.type)
        if handler is None:
            handler = self.handlers.get('default')
        
        if handler:
            try:
                result = handler(demand)
                demand.result = result
                print(f"✅ 需求完成: {demand.id}")
            except Exception as e:
                print(f"❌ 需求失败: {demand.id} - {e}")
                demand.error = str(e)
        else:
            print(f"⚠️ 无处理器: {demand.type}")
    
    def get_status(self) -> Dict:
        with self._lock:
            return {
                'queue_size': len(self.demand_queue),
                'total_processed': len(self.demand_history),
                'pending': [{'id': d.id, 'type': d.type, 'source': d.source.value} 
                           for d in self.demand_queue[:10]]
            }


# ==================== 5. 感知模块 ====================

class SimulatedPerception:
    def __init__(self):
        self.frame_count = 0
    
    def capture(self) -> np.ndarray:
        self.frame_count += 1
        
        if self.frame_count < 30:
            sensory = np.random.randn(64, 64) * 0.1
        elif self.frame_count < 60:
            intensity = (self.frame_count - 30) / 30
            sensory = np.random.randn(64, 64) * 0.1 + np.sin(np.linspace(0, 2*np.pi, 64*64).reshape(64, 64)) * intensity
        else:
            sensory = np.sin(np.linspace(0, 4*np.pi, 64*64).reshape(64, 64))
        
        return sensory
    
    def get_flow(self) -> np.ndarray:
        return np.random.randn(64, 64) * 0.1


# ==================== 6. 涌现式认知系统 ====================

class EmergentCognitiveSystem(BaseModule):
    """
    涌现式认知系统
    所有需求都是涌现的，无预设
    """
    
    def __init__(self, use_real_perception: bool = False):
        super().__init__(name='EmergentCognitiveSystem')
        self.consciousness = EmergentConsciousnessMatrix()
        self.scheduler = DemandScheduler()
        self.perception = SimulatedPerception()
        
        self.running = False
        self._register_handlers()
        
        print("=" * 60)
        print("🌊 涌现式认知系统")
        print("所有需求从矩阵动态中自然涌现，无预设")
        print("=" * 60)
    
    def _register_handlers(self):
        self.scheduler.register_handler('anomaly_response', self._handle_anomaly)
        self.scheduler.register_handler('pattern_response', self._handle_pattern)
        self.scheduler.register_handler('phase_response', self._handle_phase)
        self.scheduler.register_handler('self_similarity', self._handle_self_similarity)
        self.scheduler.register_handler('draw', self._handle_user_draw)
        self.scheduler.register_handler('analyze', self._handle_user_analyze)
        self.scheduler.register_handler('process', self._handle_user_process)
        self.scheduler.register_handler('default', self._handle_default)
    
    def submit_user_demand(self, instruction: str, context: Dict = None) -> str:
        intent, params = self._decode_instruction(instruction)
        
        demand = Demand(
            id=f"user_{int(time.time()*1000)}",
            source=DemandSource.USER,
            source_id="user_input",
            type=intent,
            content={"instruction": instruction, "params": params, "context": context},
            priority=DemandPriority.NORMAL,
            urgency=1.0,
            strength=1.0
        )
        
        self.scheduler.submit(demand)
        return demand.id
    
    def _decode_instruction(self, instruction: str) -> Tuple[str, Dict]:
        instruction_lower = instruction.lower()
        
        if any(k in instruction_lower for k in ['画', '绘制', '生成图片']):
            return 'draw', {'concept': instruction}
        elif any(k in instruction_lower for k in ['分析', '检查']):
            return 'analyze', {'target': instruction}
        elif any(k in instruction_lower for k in ['处理', '转换']):
            return 'process', {'operation': instruction}
        else:
            return 'unknown', {'raw': instruction}
    
    def _update_consciousness_loop(self):
        while self.running:
            sensory = self.perception.capture()

            if sensory is not None:
                result = self.consciousness.update(sensory.flatten())

                # [积木] 涌现需求节流：恒定状态（同类需求反复出现）去重，
                # 切断"检测→submit→再检测"自激振荡空转（防资源耗尽崩溃/OOM）
                # 注意：不能按完整 content 签名（similarity 等数值微变导致签名每次都不同，
                # 节流失效），必须按需求类型集合去重——恒定状态持续产生同类误报时跳过。
                demands = result.get('emergent_demands', [])
                type_sig = tuple(sorted({d.get('type') for d in demands})) if demands else ()
                if type_sig and type_sig == getattr(self, '_last_demand_sig', None):
                    time.sleep(0.05)
                    continue
                self._last_demand_sig = type_sig

                for emergent_demand in demands:
                    demand = Demand(
                        id=f"emergent_{int(time.time()*1000)}_{len(self.consciousness.emergent_demands)}",
                        source=DemandSource.CONSCIOUSNESS,
                        source_id=emergent_demand.get('type', 'unknown'),
                        type=emergent_demand.get('type', 'unknown'),
                        content=emergent_demand.get('content', {}),
                        priority=self._strength_to_priority(emergent_demand.get('strength', 0.5)),
                        urgency=emergent_demand.get('strength', 0.5),
                        trigger=emergent_demand.get('trigger'),
                        strength=emergent_demand.get('strength', 0.5)
                    )
                    self.scheduler.submit(demand)

            time.sleep(0.05)
    
    def _strength_to_priority(self, strength: float) -> DemandPriority:
        if strength > 0.8:
            return DemandPriority.HIGH
        elif strength > 0.5:
            return DemandPriority.NORMAL
        elif strength > 0.2:
            return DemandPriority.LOW
        else:
            return DemandPriority.BACKGROUND
    
    # ==================== 需求处理器 ====================
    
    def _handle_anomaly(self, demand: Demand) -> Dict:
        print(f"🔍 响应异常: {demand.content}")
        return {'success': True, 'action': 'anomaly_acknowledged', 'trigger': demand.trigger}
    
    def _handle_pattern(self, demand: Demand) -> Dict:
        print(f"🔄 响应模式: {demand.content}")
        return {'success': True, 'action': 'pattern_acknowledged', 'trigger': demand.trigger}
    
    def _handle_phase(self, demand: Demand) -> Dict:
        print(f"⚡ 响应相变: {demand.content}")
        return {'success': True, 'action': 'phase_acknowledged', 'trigger': demand.trigger}
    
    def _handle_self_similarity(self, demand: Demand) -> Dict:
        print(f"🌀 响应自相似性: {demand.content}")
        return {'success': True, 'action': 'self_similarity_acknowledged', 'trigger': demand.trigger}
    
    def _handle_user_draw(self, demand: Demand) -> Dict:
        print(f"🎨 用户要求画图: {demand.content}")
        return {'success': True, 'output': f"画了{demand.content.get('params', {}).get('concept', '东西')}"}
    
    def _handle_user_analyze(self, demand: Demand) -> Dict:
        print(f"📈 用户要求分析: {demand.content}")
        return {'success': True, 'analysis': f"分析完成: {demand.content.get('params', {}).get('target', '数据')}"}
    
    def _handle_user_process(self, demand: Demand) -> Dict:
        print(f"⚙️ 用户要求处理: {demand.content}")
        return {'success': True, 'processed': "处理完成"}
    
    def _handle_default(self, demand: Demand) -> Dict:
        print(f"🤖 默认处理: {demand.type}")
        return {'success': True, 'message': '已接收'}
    
    def start(self):
        self.running = True
        self.scheduler.start()
        
        self.update_thread = threading.Thread(target=self._update_consciousness_loop)
        self.update_thread.daemon = True
        self.update_thread.start()
        
        print("🚀 涌现式认知系统已启动")
    
    def stop(self):
        self.running = False
        self.scheduler.stop()
        print("🛑 系统已停止")
    
    def get_status(self) -> Dict:
        return {
            'consciousness': self.consciousness.get_state(),
            'scheduler': self.scheduler.get_status(),
            'perception': {'mode': 'simulated'}
        }


# ==================== 7. 使用示例 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("涌现式认知系统 - 需求从矩阵动态中自然涌现")
    print("=" * 70)
    
    system = EmergentCognitiveSystem()
    
    print("\n👤 用户需求注入:")
    user_demand_id = system.submit_user_demand("画一个红色的苹果")
    print(f"   用户需求ID: {user_demand_id}")
    
    system.start()
    
    print("\n📡 模拟感知输入，等待涌现需求...")
    print("\n📊 观察涌现需求：")
    
    for i in range(10):
        time.sleep(1)
        status = system.get_status()
        print(f"   第{i+1}秒: "
              f"能量={status['consciousness']['energy']:.3f}, "
              f"灵敏度={status['consciousness']['adaptive_params']['sensitivity']:.3f}, "
              f"总涌现需求={status['consciousness']['emergent_demands_count']}, "
              f"队列待处理={status['scheduler']['queue_size']}")
    
    system.stop()
    print("\n✅ 演示完成")
    print("\n📊 总结：")
    status = system.get_status()
    print(f"   总涌现需求数: {status['consciousness']['emergent_demands_count']}")
    print(f"   最终灵敏度: {status['consciousness']['adaptive_params']['sensitivity']:.3f}")
    print(f"   总处理需求: {status['scheduler']['total_processed']}")
    
    print("\n🌊 最近的涌现需求类型:")
    for demand in status['consciousness']['recent_demands']:
        print(f"   - {demand.get('type', 'unknown')} (强度: {demand.get('strength', 0):.3f})")
