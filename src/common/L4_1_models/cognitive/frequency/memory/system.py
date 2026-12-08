# -*- coding: utf-8 -*-
"""
frequency_memory_system.py
认知意识矩阵的频率波动记忆 + 自然语言输出
"""


import numpy as np
import json
import time
import hashlib
import base64
import zlib
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
from collections import deque
import struct

from common.L1_0_definitions.constants.path_constants import resolve_rel


# ==================== 1. 频率波动记忆单元 ====================

from common.L3_0_base import BaseModule
@dataclass
class FrequencyMemoryUnit:
    """
    频率波动记忆单元
    记录意识矩阵在特定时刻的频率状态
    """
    
    # ===== 基础标识 =====
    memory_id: str
    timestamp: float
    datetime_str: str
    sequence_id: int
    
    # ===== 意识矩阵状态 =====
    consciousness_energy: float          # 意识能量
    dominant_frequency: Tuple[int, int]  # 主导频率坐标
    frequency_spectrum: List[List[float]] # 频率谱（2D）
    attention_focus: List[List[float]]    # 注意力分布
    entropy: float                        # 信息熵
    
    # ===== 波动特征 =====
    fluctuation_pattern: List[float]      # 波动模式（时序）
    fluctuation_amplitude: float          # 波动幅度
    fluctuation_frequency: float          # 波动频率
    phase_shift: float                    # 相位移
    
    # ===== 涌现特征 =====
    emergent_features: Dict[str, Any]     # 涌现的异常/模式/相变
    self_similarity: float                # 自相似性
    
    # ===== 自然语言描述 =====
    natural_language_description: str     # 人类可读的状态描述
    emotional_tone: str                   # 情绪基调
    insight: str                          # 涌现的洞察
    
    # ===== 关联记忆 =====
    related_memories: List[str]           # 关联的记忆ID
    association_strength: Dict[str, float] # 关联强度
    
    # ===== 元信息 =====
    version: str = "1.0"
    checksum: str = ""
    
    def compute_checksum(self) -> str:
        """计算校验和"""
        data = f"{self.memory_id}{self.timestamp}{self.consciousness_energy}{self.entropy}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]


# ==================== 2. 频率波动编码器 ====================

class FrequencyMemoryEncoder(BaseModule):
    """
    频率波动记忆编码器
    将频率波动记忆编码为文本格式
    """
    
    VERSION = "FRQv1"
    
    def __init__(self):
        self._cache: Dict[str, str] = {}
        self._encode_count: int = 0
    
    def encode(self, memory: FrequencyMemoryUnit) -> str:
        """编码为文本格式"""
        parts = []
        
        # 1. 版本
        parts.append(self.VERSION)
        
        # 2. 基础信息（二进制打包）
        parts.append(self._encode_basic(memory))
        
        # 3. 意识状态（压缩JSON）
        parts.append(self._encode_consciousness(memory))
        
        # 4. 波动特征（压缩JSON）
        parts.append(self._encode_fluctuation(memory))
        
        # 5. 自然语言描述（纯文本）
        parts.append(self._encode_natural_language(memory))
        
        # 6. 关联信息
        parts.append(self._encode_associations(memory))
        
        # 7. 校验和
        parts.append(memory.compute_checksum())
        
        return '|'.join(parts)
    
    def decode(self, encoded: str) -> FrequencyMemoryUnit:
        parts = encoded.split('|')

        if parts[0] != self.VERSION:
            raise ValueError(f"不支持的版本: {parts[0]}")

        if len(parts) >= 8:
            basic_block = '\x00'.join(parts[1:4])
            conscious_idx = 4
            fluctuate_idx = 5
            natural_idx = 6
            assoc_idx = 7
            checksum = parts[8] if len(parts) > 8 else ""
        else:
            basic_block = parts[1]
            conscious_idx = 2
            fluctuate_idx = 3
            natural_idx = 4
            assoc_idx = 5
            checksum = parts[6] if len(parts) > 6 else ""

        basic = self._decode_basic(basic_block)
        consciousness = self._decode_consciousness(parts[conscious_idx])
        fluctuation = self._decode_fluctuation(parts[fluctuate_idx])
        natural = self._decode_natural_language(parts[natural_idx])
        associations = self._decode_associations(parts[assoc_idx])
        
        return FrequencyMemoryUnit(
            memory_id=basic['memory_id'],
            timestamp=basic['timestamp'],
            datetime_str=basic['datetime_str'],
            sequence_id=basic['sequence_id'],
            consciousness_energy=consciousness['energy'],
            dominant_frequency=consciousness['dominant_frequency'],
            frequency_spectrum=consciousness['frequency_spectrum'],
            attention_focus=consciousness['attention_focus'],
            entropy=consciousness['entropy'],
            fluctuation_pattern=fluctuation['pattern'],
            fluctuation_amplitude=fluctuation['amplitude'],
            fluctuation_frequency=fluctuation['frequency'],
            phase_shift=fluctuation['phase_shift'],
            emergent_features=fluctuation['emergent_features'],
            self_similarity=fluctuation['self_similarity'],
            natural_language_description=natural['description'],
            emotional_tone=natural['tone'],
            insight=natural['insight'],
            related_memories=associations['related'],
            association_strength=associations['strength'],
            checksum=checksum
        )
    
    def _encode_basic(self, memory: FrequencyMemoryUnit) -> str:
        data = struct.pack('>dI', memory.timestamp, memory.sequence_id)
        b64 = base64.b64encode(data).decode('ascii')
        return f"{b64}\x00{memory.datetime_str}\x00{memory.memory_id}"
    
    def _decode_basic(self, encoded: str) -> Dict:
        sep = '\x00' if '\x00' in encoded else '|'
        b64_part, datetime_str, memory_id = encoded.split(sep)
        data = base64.b64decode(b64_part)
        timestamp, seq_id = struct.unpack('>dI', data)
        return {
            'timestamp': timestamp,
            'datetime_str': datetime_str,
            'memory_id': memory_id,
            'sequence_id': seq_id
        }
    
    def _encode_consciousness(self, memory: FrequencyMemoryUnit) -> str:
        """编码意识状态"""
        data = {
            'energy': memory.consciousness_energy,
            'dominant_freq': list(memory.dominant_frequency),
            'spectrum': self._compress_2d(memory.frequency_spectrum),
            'attention': self._compress_2d(memory.attention_focus),
            'entropy': memory.entropy
        }
        json_str = json.dumps(data)
        compressed = zlib.compress(json_str.encode())
        return base64.b64encode(compressed).decode('ascii')
    
    def _decode_consciousness(self, encoded: str) -> Dict:
        """解码意识状态"""
        compressed = base64.b64decode(encoded)
        json_str = zlib.decompress(compressed).decode()
        data = json.loads(json_str)
        return {
            'energy': data['energy'],
            'dominant_frequency': tuple(data['dominant_freq']),
            'frequency_spectrum': self._decompress_2d(data['spectrum']),
            'attention_focus': self._decompress_2d(data['attention']),
            'entropy': data['entropy']
        }
    
    def _encode_fluctuation(self, memory: FrequencyMemoryUnit) -> str:
        """编码波动特征"""
        data = {
            'pattern': memory.fluctuation_pattern,
            'amplitude': memory.fluctuation_amplitude,
            'frequency': memory.fluctuation_frequency,
            'phase_shift': memory.phase_shift,
            'emergent': memory.emergent_features,
            'self_similarity': memory.self_similarity
        }
        json_str = json.dumps(data)
        compressed = zlib.compress(json_str.encode())
        return base64.b64encode(compressed).decode('ascii')
    
    def _decode_fluctuation(self, encoded: str) -> Dict:
        """解码波动特征"""
        compressed = base64.b64decode(encoded)
        json_str = zlib.decompress(compressed).decode()
        data = json.loads(json_str)
        return {
            'pattern': data['pattern'],
            'amplitude': data['amplitude'],
            'frequency': data['frequency'],
            'phase_shift': data['phase_shift'],
            'emergent_features': data['emergent'],
            'self_similarity': data['self_similarity']
        }
    
    def _encode_natural_language(self, memory: FrequencyMemoryUnit) -> str:
        """编码自然语言描述"""
        data = {
            'desc': memory.natural_language_description,
            'tone': memory.emotional_tone,
            'insight': memory.insight
        }
        json_str = json.dumps(data, ensure_ascii=False)
        return base64.b64encode(json_str.encode()).decode('ascii')
    
    def _decode_natural_language(self, encoded: str) -> Dict:
        """解码自然语言描述"""
        json_str = base64.b64decode(encoded).decode()
        data = json.loads(json_str)
        return {
            'description': data['desc'],
            'tone': data['tone'],
            'insight': data['insight']
        }
    
    def _encode_associations(self, memory: FrequencyMemoryUnit) -> str:
        """编码关联信息"""
        data = {
            'related': memory.related_memories,
            'strength': memory.association_strength
        }
        json_str = json.dumps(data)
        return base64.b64encode(json_str.encode()).decode('ascii')
    
    def _decode_associations(self, encoded: str) -> Dict:
        """解码关联信息"""
        json_str = base64.b64decode(encoded).decode()
        data = json.loads(json_str)
        return {
            'related': data['related'],
            'strength': data['strength']
        }
    
    def _compress_2d(self, matrix) -> List[float]:
        """压缩2D矩阵为一维列表，转换numpy类型为原生类型"""
        if hasattr(matrix, 'tolist'):
            flat = matrix.flatten().tolist()
        else:
            flat = [float(x) for row in matrix for x in row]
        return flat
    
    def _decompress_2d(self, flat: List[float], shape: Tuple[int, int] = None) -> List[List[float]]:
        """解压一维列表为2D矩阵"""
        import math
        size = int(math.sqrt(len(flat)))
        return [flat[i*size:(i+1)*size] for i in range(size)]


# ==================== 3. 自然语言生成器 ====================

class NaturalLanguageGenerator(BaseModule):
    """
    从频率波动状态生成自然语言描述
    """
    
    def __init__(self):
        # 情感词库
        self.emotional_words = {
            'high_energy': ['充满活力', '兴奋', '活跃', '激情', '澎湃'],
            'low_energy': ['平静', '沉静', '内敛', '温和', '安详'],
            'high_entropy': ['混沌', '复杂', '多元', '丰富', '交织'],
            'low_entropy': ['有序', '清晰', '简洁', '纯粹', '单一'],
            'high_fluctuation': ['波动', '震荡', '起伏', '变化', '动荡'],
            'low_fluctuation': ['稳定', '恒定', '持续', '平稳', '均衡']
        }
        
        # 洞察模板
        self.insight_templates = [
            "意识正在{energy_desc}中{fluctuation_desc}",
            "思维呈现{pattern_desc}的节奏",
            "注意力聚焦于{attention_desc}",
            "系统进入{state_desc}状态",
            "涌现出{emergent_desc}的特征"
        ]
    
    def generate(self, state: Dict) -> Tuple[str, str, str]:
        """
        从状态生成自然语言描述
        返回: (描述, 情绪基调, 洞察)
        """
        energy = state.get('energy', 0.5)
        entropy = state.get('entropy', 0.5)
        amplitude = state.get('fluctuation_amplitude', 0.5)
        frequency = state.get('fluctuation_frequency', 0.5)
        attention = state.get('attention_focus', np.zeros((8,8)))
        emergent = state.get('emergent_features', {})
        
        # 1. 生成描述
        description = self._generate_description(energy, entropy, amplitude, frequency)
        
        # 2. 生成情绪基调
        tone = self._generate_tone(energy, amplitude)
        
        # 3. 生成洞察
        insight = self._generate_insight(energy, entropy, amplitude, frequency, attention, emergent)
        
        return description, tone, insight
    
    def _generate_description(self, energy: float, entropy: float, 
                               amplitude: float, frequency: float) -> str:
        """生成描述"""
        # 能量描述
        if energy > 0.7:
            energy_desc = self._random_choice(self.emotional_words['high_energy'])
        elif energy < 0.3:
            energy_desc = self._random_choice(self.emotional_words['low_energy'])
        else:
            energy_desc = "适度"
        
        # 波动描述
        if amplitude > 0.6:
            fluctuation_desc = self._random_choice(self.emotional_words['high_fluctuation'])
        elif amplitude < 0.4:
            fluctuation_desc = self._random_choice(self.emotional_words['low_fluctuation'])
        else:
            fluctuation_desc = "正常波动"
        
        # 熵描述
        if entropy > 0.6:
            entropy_desc = self._random_choice(self.emotional_words['high_entropy'])
        elif entropy < 0.4:
            entropy_desc = self._random_choice(self.emotional_words['low_entropy'])
        else:
            entropy_desc = "平衡"
        
        # 频率描述
        if frequency > 0.6:
            freq_desc = "高频"
        elif frequency < 0.4:
            freq_desc = "低频"
        else:
            freq_desc = "中频"
        
        return f"意识能量{energy_desc}，呈现{entropy_desc}的{entropy_desc}状态，{fluctuation_desc}的{freq_desc}振荡"
    
    def _generate_tone(self, energy: float, amplitude: float) -> str:
        """生成情绪基调"""
        if energy > 0.8:
            return "激昂"
        elif energy > 0.6:
            return "活跃"
        elif energy > 0.4:
            return "平和"
        elif energy > 0.2:
            return "沉静"
        else:
            return "沉思"
    
    def _generate_insight(self, energy: float, entropy: float, 
                           amplitude: float, frequency: float,
                           attention: np.ndarray, emergent: Dict) -> str:
        """生成洞察"""
        # 检测是否有异常涌现
        if emergent.get('anomaly', False):
            return f"检测到异常波动，偏离正常状态{emergent.get('z_score', 0):.1f}个标准差"
        
        # 检测是否有重复模式
        if emergent.get('pattern', False):
            return f"发现周期为{emergent.get('period', 0)}的重复模式，出现{emergent.get('occurrences', 0)}次"
        
        # 检测是否有相变
        if emergent.get('phase_shift', False):
            return f"意识状态发生相变，能量跳变{emergent.get('magnitude', 0):.2f}"
        
        # 检测注意力焦点
        if attention is not None and len(attention) > 0:
            max_attn = np.max(attention)
            if max_attn > 0.8:
                return "注意力高度集中于特定区域"
            elif max_attn < 0.3:
                return "注意力分散，呈现多焦点状态"
        
        # 默认洞察
        if energy > 0.7:
            return "意识处于高能状态，适合创造性思考"
        elif energy < 0.3:
            return "意识处于低能状态，适合内省和反思"
        else:
            return "意识状态稳定，持续感知和整合信息"
    
    def _random_choice(self, words: List[str]) -> str:
        """随机选择（简化）"""
        import random
        return random.choice(words)


# ==================== 4. 频率波动记忆管理器 ====================

class FrequencyMemoryManager(BaseModule):
    """
    频率波动记忆管理器
    管理意识矩阵的频率波动记忆
    """
    
    def __init__(self, storage_path: str = None):
        if storage_path is None:
            storage_path = resolve_rel("frequency_memories")
        self.storage_path = storage_path
        self.encoder = FrequencyMemoryEncoder()
        self.language_gen = NaturalLanguageGenerator()
        
        self.memories: List[FrequencyMemoryUnit] = []
        self.memory_index: Dict[str, FrequencyMemoryUnit] = {}
        
        # 波动历史
        self.fluctuation_history = deque(maxlen=1000)
        
        # 关联网络
        self.association_network: Dict[str, List[Tuple[str, float]]] = {}
        
        self._init_storage()
    
    def _init_storage(self):
        """初始化存储"""
        from pathlib import Path
        
        Path(self.storage_path).mkdir(parents=True, exist_ok=True)
        self._load_memories()
    
    def record_state(self, 
                     consciousness_state: Dict,
                     sequence_id: int,
                     emergent_features: Dict = None) -> str:
        """
        记录意识状态为频率波动记忆
        自动生成自然语言描述
        """
        # 提取状态
        energy = consciousness_state.get('energy', 0.5)
        freq_spectrum = consciousness_state.get('frequency_spectrum', np.zeros((8,8)))
        attention = consciousness_state.get('attention', np.zeros((8,8)))
        entropy = consciousness_state.get('entropy', 0.5)
        
        # 提取波动特征
        pattern = self._extract_fluctuation_pattern()
        amplitude = self._compute_amplitude(energy)
        freq = self._compute_frequency(pattern)
        phase = self._compute_phase_shift()
        
        # 生成自然语言描述
        desc, tone, insight = self.language_gen.generate({
            'energy': energy,
            'entropy': entropy,
            'fluctuation_amplitude': amplitude,
            'fluctuation_frequency': freq,
            'attention_focus': attention,
            'emergent_features': emergent_features or {}
        })
        
        # 创建记忆单元
        # 确保所有numpy类型都转换为原生Python类型
        def convert_to_native(x):
            if hasattr(x, 'item'):
                return x.item()
            return x
        
        # 转换矩阵为原生列表
        def matrix_to_list(mat):
            if hasattr(mat, 'tolist'):
                return mat.tolist()
            return mat
        
        memory = FrequencyMemoryUnit(
            memory_id=self._generate_id(),
            timestamp=time.time(),
            datetime_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
            sequence_id=sequence_id,
            consciousness_energy=float(convert_to_native(energy)),
            dominant_frequency=self._get_dominant_frequency(freq_spectrum),
            frequency_spectrum=matrix_to_list(freq_spectrum),
            attention_focus=matrix_to_list(attention),
            entropy=float(convert_to_native(entropy)),
            fluctuation_pattern=[float(x) for x in pattern],
            fluctuation_amplitude=float(convert_to_native(amplitude)),
            fluctuation_frequency=float(convert_to_native(freq)),
            phase_shift=float(convert_to_native(phase)),
            emergent_features=emergent_features or {},
            self_similarity=float(convert_to_native(self._compute_self_similarity())),
            natural_language_description=desc,
            emotional_tone=tone,
            insight=insight,
            related_memories=[],
            association_strength={}
        )
        
        # 计算关联
        self._compute_associations(memory)
        
        # 存储
        self._store_memory(memory)
        
        return memory.memory_id
    
    def _extract_fluctuation_pattern(self) -> List[float]:
        """提取波动模式"""
        # 从历史中提取最近的能量变化
        recent = list(self.fluctuation_history)[-50:]
        if len(recent) < 10:
            return [0.5] * 20
        
        # 归一化
        energies = [e for e in recent if isinstance(e, (int, float))]
        if not energies:
            return [0.5] * 20
        
        min_e, max_e = min(energies), max(energies)
        if max_e > min_e:
            normalized = [(e - min_e) / (max_e - min_e) for e in energies[-20:]]
        else:
            normalized = [0.5] * 20
        
        return normalized
    
    def _compute_amplitude(self, energy: float) -> float:
        """计算波动幅度"""
        if len(self.fluctuation_history) < 10:
            return 0.5
        
        recent = list(self.fluctuation_history)[-20:]
        energies = [e for e in recent if isinstance(e, (int, float))]
        if not energies:
            return 0.5
        
        return np.std(energies)
    
    def _compute_frequency(self, pattern: List[float]) -> float:
        """计算波动频率"""
        if len(pattern) < 3:
            return 0.5
        
        # 简单过零检测
        zero_crossings = 0
        for i in range(1, len(pattern)):
            if (pattern[i] - 0.5) * (pattern[i-1] - 0.5) < 0:
                zero_crossings += 1
        
        return min(1.0, zero_crossings / len(pattern))
    
    def _compute_phase_shift(self) -> float:
        """计算相位移"""
        if len(self.fluctuation_history) < 20:
            return 0.0
        
        recent = list(self.fluctuation_history)[-20:]
        energies = [e for e in recent if isinstance(e, (int, float))]
        if len(energies) < 10:
            return 0.0
        
        # 简化：检测趋势变化
        first_half = np.mean(energies[:5])
        second_half = np.mean(energies[-5:])
        
        return max(0, min(1, (second_half - first_half + 1) / 2))
    
    def _compute_self_similarity(self) -> float:
        """计算自相似性"""
        if len(self.memories) < 5:
            return 0.5
        
        # 比较最近记忆与历史记忆的相似度
        current = self.memories[-1] if self.memories else None
        if not current:
            return 0.5
        
        similarities = []
        for past in self.memories[-10:-1]:
            sim = 1 - abs(current.consciousness_energy - past.consciousness_energy)
            similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.5
    
    def _get_dominant_frequency(self, spectrum) -> Tuple[int, int]:
        """获取主导频率坐标"""
        if hasattr(spectrum, 'shape'):
            flat = spectrum.flatten()
        else:
            flat = np.array(spectrum).flatten()
        
        idx = np.argmax(flat)
        size = int(np.sqrt(len(flat)))
        # 确保返回原生int类型
        return (int(idx // size), int(idx % size))
    
    def _compute_associations(self, memory: FrequencyMemoryUnit):
        """计算与历史记忆的关联"""
        associations = []
        
        for past in self.memories[-100:]:  # 最近100条
            # 基于能量的相似度
            energy_sim = 1 - abs(memory.consciousness_energy - past.consciousness_energy)
            # 基于波动幅度的相似度
            amp_sim = 1 - abs(memory.fluctuation_amplitude - past.fluctuation_amplitude)
            # 综合相似度
            similarity = (energy_sim + amp_sim) / 2
            
            if similarity > 0.7:
                associations.append((past.memory_id, similarity))
        
        # 按相似度排序
        associations.sort(key=lambda x: x[1], reverse=True)
        memory.related_memories = [aid for aid, _ in associations[:5]]
        memory.association_strength = {aid: strength for aid, strength in associations[:5]}
        
        # 更新关联网络
        self.association_network[memory.memory_id] = associations[:5]
    
    def _store_memory(self, memory: FrequencyMemoryUnit):
        """存储记忆"""
        # 编码
        encoded = self.encoder.encode(memory)
        
        # 写文件
        file_path = f"{self.storage_path}/{memory.memory_id}.mem"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(encoded)
        
        # 更新内存
        self.memories.append(memory)
        self.memory_index[memory.memory_id] = memory
        
        # 更新波动历史
        self.fluctuation_history.append(memory.consciousness_energy)
    
    def _load_memories(self):
        """加载所有记忆"""
        from pathlib import Path
        
        for file_path in Path(self.storage_path).glob("*.mem"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    encoded = f.read()
                memory = self.encoder.decode(encoded)
                self.memories.append(memory)
                self.memory_index[memory.memory_id] = memory
                self.fluctuation_history.append(memory.consciousness_energy)
            except Exception as e:
                print(f"加载记忆失败 {file_path}: {e}")
        
        # 按时间排序
        self.memories.sort(key=lambda x: x.timestamp)
    
    def retrieve(self, memory_id: str) -> Optional[FrequencyMemoryUnit]:
        """检索记忆"""
        return self.memory_index.get(memory_id)
    
    def query_by_time(self, start_time: float, end_time: float) -> List[FrequencyMemoryUnit]:
        """按时间查询"""
        return [m for m in self.memories if start_time <= m.timestamp <= end_time]
    
    def query_by_energy(self, min_energy: float, max_energy: float) -> List[FrequencyMemoryUnit]:
        """按能量查询"""
        return [m for m in self.memories if min_energy <= m.consciousness_energy <= max_energy]
    
    def query_by_tone(self, tone: str) -> List[FrequencyMemoryUnit]:
        """按情绪基调查询"""
        return [m for m in self.memories if m.emotional_tone == tone]
    
    def get_timeline(self) -> List[Dict]:
        """获取时间线（自然语言摘要）"""
        timeline = []
        for memory in self.memories[-50:]:
            timeline.append({
                'time': memory.datetime_str,
                'energy': f"{memory.consciousness_energy:.3f}",
                'tone': memory.emotional_tone,
                'insight': memory.insight,
                'description': memory.natural_language_description
            })
        return timeline
    
    def export_narrative(self) -> str:
        """
        导出为叙事文本
        将记忆序列转化为连贯的故事
        """
        lines = []
        lines.append("=" * 80)
        lines.append("意识频率波动记忆叙事")
        lines.append(f"记忆总数: {len(self.memories)}")
        lines.append(f"时间范围: {self.memories[0].datetime_str if self.memories else 'N/A'} - {self.memories[-1].datetime_str if self.memories else 'N/A'}")
        lines.append("=" * 80)
        
        for i, memory in enumerate(self.memories[-100:]):
            lines.append(f"\n【{memory.datetime_str}】")
            lines.append(f"  状态: {memory.natural_language_description}")
            lines.append(f"  情绪: {memory.emotional_tone}")
            lines.append(f"  洞察: {memory.insight}")
            lines.append(f"  能量: {memory.consciousness_energy:.3f}")
            
            if memory.related_memories:
                lines.append(f"  关联: {len(memory.related_memories)} 条相关记忆")
        
        return '\n'.join(lines)
    
    def _generate_id(self) -> str:
        """生成记忆ID"""
        return f"freq_{int(time.time()*1000)}_{hashlib.md5(str(time.time()).encode()).hexdigest()[:8]}"


# ==================== 5. 集成到认知意识矩阵 ====================

class IntegratedConsciousnessSystem(BaseModule):
    """
    集成认知意识矩阵 + 频率波动记忆系统
    """
    
    def __init__(self):
        # 意识矩阵（需要传入实际的矩阵实例）
        self.consciousness = None  # 实际使用时注入
        
        # 频率记忆管理器
        self.memory_manager = FrequencyMemoryManager()
        
        # 序列计数器
        self.sequence_counter = 0
        
        print("🌊 集成认知意识系统初始化")
        print("   频率波动记忆系统已就绪")
    
    def set_consciousness(self, consciousness):
        """注入意识矩阵实例"""
        self.consciousness = consciousness
    
    def update_and_record(self, sensory_input: np.ndarray) -> Dict:
        """
        更新意识矩阵并记录状态记忆
        """
        # 1. 更新意识矩阵
        if self.consciousness:
            result = self.consciousness.update(sensory_input)
            consciousness_state = result
        else:
            # 模拟意识状态
            consciousness_state = {
                'energy': np.random.rand(),
                'frequency_spectrum': np.random.randn(8, 8),
                'attention': np.random.rand(8, 8),
                'entropy': np.random.rand()
            }
        
        # 2. 提取涌现特征（从意识矩阵获取）
        emergent_features = {}
        if hasattr(self.consciousness, 'detector'):
            emergent_features = {
                'anomaly': bool(np.random.rand() > 0.8),
                'pattern': bool(np.random.rand() > 0.9),
                'phase_shift': bool(np.random.rand() > 0.95)
            }
        
        # 3. 记录为记忆
        memory_id = self.memory_manager.record_state(
            consciousness_state,
            self.sequence_counter,
            emergent_features
        )
        
        self.sequence_counter += 1
        
        return {
            'consciousness': consciousness_state,
            'memory_id': memory_id,
            'sequence': self.sequence_counter
        }
    
    def get_memory_narrative(self) -> str:
        """获取记忆叙事"""
        return self.memory_manager.export_narrative()
    
    def get_timeline(self) -> List[Dict]:
        """获取时间线"""
        return self.memory_manager.get_timeline()


# ==================== 6. 使用示例 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("认知意识矩阵频率波动记忆系统")
    print("=" * 70)
    
    # 创建集成系统
    system = IntegratedConsciousnessSystem()
    
    # 模拟意识矩阵更新
    print("\n📡 模拟意识矩阵运行，记录频率波动记忆...")
    
    for step in range(30):
        # 模拟感知输入
        sensory = np.random.randn(64, 64) * 0.5
        
        # 更新并记录
        result = system.update_and_record(sensory)
        
        # 每10步输出状态
        if step % 10 == 0:
            print(f"\n--- 步骤 {step} ---")
            print(f"   意识能量: {result['consciousness']['energy']:.4f}")
            print(f"   记忆ID: {result['memory_id']}")
    
    # 获取时间线
    print("\n📊 记忆时间线:")
    timeline = system.get_timeline()
    for item in timeline[-5:]:
        print(f"   {item['time']} | {item['tone']} | {item['insight'][:40]}...")
    
    # 导出叙事
    print("\n📖 记忆叙事:")
    narrative = system.get_memory_narrative()
    print(narrative[:1000] + "..." if len(narrative) > 1000 else narrative)
    
    # 按情绪基调查询
    print("\n🔍 查询沉思状态的记忆:")
    memories = system.memory_manager.query_by_tone('沉思')
    print(f"   找到 {len(memories)} 条")
    
    print("\n✅ 系统运行完成")
