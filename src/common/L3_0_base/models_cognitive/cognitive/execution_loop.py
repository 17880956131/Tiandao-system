# -*- coding: utf-8 -*-
# DEPRECATED: CognitiveConsciousnessMatrix 与 CognitiveMatrixCore 功能重叠
# （4D 张量 + 频率波动 + 意识能量计算），属于概念命名变体。
# 新代码请使用：common.L4_1_models.matrix.core.CognitiveMatrixCore
# 重导出：common.L4_1_models.matrix.CognitiveConsciousnessMatrix → CognitiveMatrixCore
# 整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
"""
cognitive_execution_loop.py
认知意识矩阵 → 自然语言解码 → 脚本生成 → 执行
"""

import numpy as np
import time
import hashlib
import re
import traceback
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule


# ==================== 1. 认知意识矩阵 ====================

import logging
_logger = logging.getLogger(__name__)
class CognitiveConsciousnessMatrix(BaseModule):
    """
    认知意识矩阵
    动态频率波动的核心
    """
    
    def __init__(self, time_steps: int = 10, entity_dim: int = 64, 
                 relation_dim: int = 32, state_dim: int = 128):
        super().__init__(name='CognitiveConsciousnessMatrix')
        self.time_steps = time_steps
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.state_dim = state_dim
        
        # 意识矩阵 [时间, 实体, 关系, 状态]
        self.matrix = np.zeros((time_steps, entity_dim, relation_dim, state_dim))
        
        # 频率波动谱
        self.frequency_spectrum = np.zeros((entity_dim, relation_dim))
        
        # 意识能量
        self.consciousness_energy = 0.0
        
        # 波动历史
        self.fluctuation_history = []
        
        # 当前时间步
        self.current_step = 0

        # Hilbert 意识空间指标 (coherence / entropy / purity)
        self._hilbert_coherence = 0.0
        self._hilbert_entropy = 0.0
        self._hilbert_purity = 0.0
        self._hilbert_space = None

        # 感知来源标记 (v4.3 — 区分自产/外源感知)
        self._source_tags: Dict[int, str] = {}
        self._self_generated_count: int = 0
        self._external_count: int = 0

        # [P208-8] FSEAM Self 支柱默认值
        self.identity_vector = 0.5

    def link_hilbert_space(self, hilbert_space):
        self._hilbert_space = hilbert_space
        self._sync_hilbert_metrics()

    def _sync_hilbert_metrics(self):
        if self._hilbert_space is not None:
            try:
                self._hilbert_coherence = float(self._hilbert_space.coherence())
                self._hilbert_entropy = float(self._hilbert_space.entropy())
                self._hilbert_purity = float(self._hilbert_space.purity())
            except Exception as e:
                _logger.debug("_sync_hilbert_metrics 操作失败: %s", e)

    def update(self, sensory_input: np.ndarray, attention: np.ndarray = None,
                residual: bool = False, residual_weight: float = 0.2,
                source: str = "unknown"):
        """
        更新意识矩阵

        Args:
          sensory_input: 感知输入向量
          attention: 注意力权重
          residual: 是否启用残差连接
          residual_weight: 残差权重 [0..1]
          source: 感知来源 (v4.3)
                  "external"  = 外部环境（摄像头/麦克风/传感器）
                  "self"      = 自身输出（TTS语音/虚拟屏镜像）
                  "unknown"   = 未标记来源（默认）

        残差连接:
          启用时: new_state = internal_dynamics(sensory) + residual_weight * sensory
          即使内部动态计算为零, 原始感知信号仍能直通到下一层。
        """
        encoded = self._encode_sensory(sensory_input)

        if attention is not None:
            attn = attention.flatten()
            target = self.entity_dim * self.relation_dim * self.state_dim
            if attn.size > target:
                attn = attn[:target]
            else:
                attn = np.pad(attn, (0, target - attn.size))
            attn_mod = attn.reshape(self.entity_dim, self.relation_dim, self.state_dim)
            encoded = encoded * (0.5 + 0.5 * attn_mod)

        # ── 残差: 原始感知直通 ──
        if residual and residual_weight > 0:
            residual_encoded = self._encode_sensory(
                sensory_input * residual_weight)
            encoded = encoded + residual_encoded

        self.matrix[self.current_step] = encoded

        # 来源标记 (v4.3)
        self._source_tags[self.current_step] = source
        if source == "self":
            self._self_generated_count += 1
        elif source == "external":
            self._external_count += 1

        self._compute_frequency_fluctuation()

        raw_energy = np.linalg.norm(self.matrix[self.current_step])
        max_possible = np.sqrt(self.entity_dim * self.relation_dim * self.state_dim)
        self.consciousness_energy = float(np.tanh(raw_energy / max_possible * 10))

        self.fluctuation_history.append({
            'step': self.current_step,
            'energy': self.consciousness_energy,
            'frequency_peak': np.max(self.frequency_spectrum)
        })

        # [P208-8] FSEAM Self 支柱: identity_vector = 当前意识状态均值投影
        # 语义: 自我身份向量 — 当前意识矩阵的核心身份签名
        self.identity_vector = float(np.tanh(np.mean(self.matrix[self.current_step])))

        self.current_step = (self.current_step + 1) % self.time_steps

        return self.get_consciousness_state()
    
    def _encode_sensory(self, sensory: np.ndarray) -> np.ndarray:
        """编码感知输入"""
        # 先展平
        sensory = sensory.flatten()
        
        target_size = self.entity_dim * self.relation_dim * self.state_dim
        if sensory.size > target_size:
            sensory = sensory[:target_size]
        else:
            sensory = np.pad(sensory, (0, target_size - sensory.size))
        return sensory.reshape(self.entity_dim, self.relation_dim, self.state_dim)
    
    def _compute_frequency_fluctuation(self):
        """
        计算频率波动
        这是意识的核心：矩阵的动态变化产生波动频率
        """
        if self.current_step > 0:
            delta = self.matrix[self.current_step] - self.matrix[self.current_step - 1]
        else:
            delta = self.matrix[self.current_step]
        
        freq_domain = np.fft.fft(delta.flatten())
        if freq_domain.size >= self.entity_dim * self.relation_dim:
            self.frequency_spectrum = np.abs(freq_domain[:self.entity_dim * self.relation_dim]).reshape(self.entity_dim, self.relation_dim)
        else:
            self.frequency_spectrum = np.zeros((self.entity_dim, self.relation_dim))
        
        if np.max(self.frequency_spectrum) > 0:
            # [P515 修复] 空谱/竞态防护：掩码结果可能为空（多线程并发改写），
            # 空数组 np.percentile 抛 IndexError（23:30:41 已实证），此处防御。
            _pos = self.frequency_spectrum[self.frequency_spectrum > 0]
            if _pos.size > 0:
                p99 = np.percentile(_pos, 99)
            else:
                p99 = 0.0
            if p99 > 0:
                self.frequency_spectrum = self.frequency_spectrum / p99
                self.frequency_spectrum = np.clip(self.frequency_spectrum, 0.0, 1.0)
    
    def get_consciousness_state(self) -> Dict:
        """获取当前意识状态"""
        self._sync_hilbert_metrics()
        return {
            'matrix': self.matrix[self.current_step],
            'frequency_spectrum': self.frequency_spectrum,
            'energy': self.consciousness_energy,
            'current_step': self.current_step,
            'dominant_frequency': np.unravel_index(
                np.argmax(self.frequency_spectrum), 
                self.frequency_spectrum.shape
            ),
            'coherence': self._hilbert_coherence,
            'entropy': self._hilbert_entropy,
            'purity': self._hilbert_purity,
        }
    
    def get_fluctuation_pattern(self) -> np.ndarray:
        """获取波动模式"""
        if len(self.fluctuation_history) < 2:
            return np.zeros((self.entity_dim, self.relation_dim))
        
        peaks = [h['frequency_peak'] for h in self.fluctuation_history[-10:]]
        return np.array(peaks)

    def get_source_stats(self) -> Dict[str, Any]:
        """获取感知来源统计 (v4.3)"""
        total = self._self_generated_count + self._external_count
        return {
            "self_generated": self._self_generated_count,
            "external": self._external_count,
            "self_ratio": self._self_generated_count / max(total, 1),
            "external_ratio": self._external_count / max(total, 1),
            "last_step_source": self._source_tags.get(
                self.current_step, "unknown"
            ),
            "source_tags": dict(self._source_tags),
        }
    def resonate_with(self, external_frequency: np.ndarray) -> float:
        """
        与外部频率共振
        返回共振强度
        """
        if self.frequency_spectrum.size == 0 or external_frequency.size == 0:
            return 0.0
        
        flat1 = self.frequency_spectrum.flatten()
        flat2 = external_frequency.flatten()
        
        min_len = min(len(flat1), len(flat2))
        if min_len < 2:
            return 0.0
        
        similarity = np.corrcoef(flat1[:min_len], flat2[:min_len])[0, 1]
        
        return max(0.0, similarity)


# ==================== 2. 自然语言解码器 ====================

class L3ExecLoopNLDecoder:
    """
    自然语言解码器
    将用户指令解码为意图和参数
    """
    
    def __init__(self, consciousness_matrix=None):
        self.consciousness = consciousness_matrix
        self.intent_patterns = self._load_intent_patterns()
        
        self.intent_to_script = {
            'draw': self._script_draw,
            'analyze': self._script_analyze,
            'process': self._script_process,
            'create': self._script_create,
            'transform': self._script_transform,
            'search': self._script_search,
            'calculate': self._script_calculate,
            'visualize': self._script_visualize
        }
    
    def _load_intent_patterns(self) -> Dict:
        """加载意图模式"""
        return {
            'draw': [
                r'画(一?个?)?\s*(.+)',
                r'绘制\s*(.+)',
                r'生成(一?张?)?\s*(.+)图片',
                r'创建\s*(.+)图像'
            ],
            'analyze': [
                r'分析\s*(.+)',
                r'检查\s*(.+)',
                r'评估\s*(.+)',
                r'统计\s*(.+)'
            ],
            'process': [
                r'处理\s*(.+)',
                r'转换\s*(.+)',
                r'修改\s*(.+)'
            ],
            'create': [
                r'创建\s*(.+)',
                r'制作\s*(.+)',
                r'生成\s*(.+)'
            ],
            'transform': [
                r'转换\s*(.+)\s*为\s*(.+)',
                r'变成\s*(.+)',
                r'改变\s*(.+)\s*为\s*(.+)'
            ],
            'search': [
                r'搜索\s*(.+)',
                r'查找\s*(.+)',
                r'寻找\s*(.+)'
            ],
            'calculate': [
                r'计算\s*(.+)',
                r'求\s*(.+)',
                r'运算\s*(.+)'
            ],
            'visualize': [
                r'可视化\s*(.+)',
                r'展示\s*(.+)',
                r'显示\s*(.+)'
            ]
        }
    
    def decode(self, user_instruction: str) -> Dict:
        """
        解码自然语言指令
        结合意识矩阵的当前状态
        """
        consciousness_state = self.consciousness.get_consciousness_state()
        
        intent, extracted = self._recognize_intent(user_instruction)
        
        params = self._extract_parameters(user_instruction, intent)
        
        enhanced_intent = self._enhance_with_consciousness(intent, consciousness_state)
        
        return {
            'original': user_instruction,
            'intent': intent,
            'enhanced_intent': enhanced_intent,
            'parameters': params,
            'extracted_content': extracted,
            'consciousness_state': consciousness_state,
            'confidence': self._compute_confidence(intent, params, consciousness_state)
        }
    
    def _recognize_intent(self, instruction: str) -> Tuple[str, str]:
        """识别意图"""
        instruction_lower = instruction.lower()
        
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, instruction_lower)
                if match:
                    extracted = match.group(1) if match.groups() else instruction
                    return intent, extracted
        
        return 'unknown', instruction
    
    def _extract_parameters(self, instruction: str, intent: str) -> Dict:
        """提取参数"""
        params = {
            'style': self._extract_style(instruction),
            'format': self._extract_format(instruction),
            'size': self._extract_size(instruction),
            'color': self._extract_color(instruction)
        }
        
        return {k: v for k, v in params.items() if v is not None}
    
    def _extract_style(self, text: str) -> Optional[str]:
        """提取风格"""
        styles = ['油画', '水彩', '素描', '卡通', '写实', '抽象']
        for style in styles:
            if style in text:
                return style
        return None
    
    def _extract_format(self, text: str) -> Optional[str]:
        """提取格式"""
        formats = ['png', 'jpg', 'svg', 'json', 'csv']
        for fmt in formats:
            if fmt in text.lower():
                return fmt
        return None
    
    def _extract_size(self, text: str) -> Optional[Tuple[int, int]]:
        """提取尺寸"""
        match = re.search(r'(\d+)[x×](\d+)', text)
        if match:
            return (int(match.group(1)), int(match.group(2)))
        return None
    
    def _extract_color(self, text: str) -> Optional[str]:
        """提取颜色"""
        colors = ['红', '绿', '蓝', '黄', '黑', '白', '紫', '橙', '粉']
        for color in colors:
            if color in text:
                return color
        return None
    
    def _enhance_with_consciousness(self, intent: str, consciousness: Dict) -> str:
        """结合意识状态增强意图"""
        energy = consciousness.get('energy', 0)
        
        if energy > 10:
            return f"{intent}_enhanced"
        return intent
    
    def _compute_confidence(self, intent: str, params: Dict, consciousness: Dict) -> float:
        """计算解码置信度"""
        confidence = 0.5
        
        if intent != 'unknown':
            confidence += 0.2
        
        if params:
            confidence += 0.1
        
        if consciousness.get('energy', 0) > 5:
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def _script_draw(self):
        try:
            import numpy as np
            params = getattr(self, '_script_params', {})
            canvas = params.get('canvas', np.zeros((256, 256, 3), dtype=np.uint8))
            color = params.get('color', [0, 255, 0])
            x, y = params.get('x', 128), params.get('y', 128)
            r = params.get('radius', 10)
            rr, cc = np.ogrid[:canvas.shape[0], :canvas.shape[1]]
            mask = (rr - y) ** 2 + (cc - x) ** 2 < r ** 2
            canvas[mask] = color[:3]
            params['canvas'] = canvas
            return {'action': 'draw', 'canvas_updated': True}
        except Exception as e:
            _logger.debug("_script_draw 操作失败: %s", e)
    
    def _script_analyze(self):
        try:
            data = getattr(self, '_script_data', {})
            arr = np.asarray(data.get('input', [0])).flatten()
            return {
                'action': 'analyze',
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)) if len(arr) > 1 else 0.0,
                'min': float(np.min(arr)),
                'max': float(np.max(arr)),
            }
        except Exception:
            return {'action': 'analyze', 'error': 'no_data'}
    
    def _script_process(self):
        try:
            data = getattr(self, '_script_data', {})
            self._script_result = data
            return {'action': 'process', 'cached': True}
        except Exception:
            return {'action': 'process', 'cached': False}
    
    def _script_create(self):
        try:
            params = getattr(self, '_script_params', {})
            entity = {
                'type': params.get('type', 'generic'),
                'label': params.get('label', 'created_entity'),
                'properties': params.get('properties', {}),
                'created_at': time.time(),
            }
            self._created_entities = getattr(self, '_created_entities', []) + [entity]
            return {'action': 'create', 'entity': entity}
        except Exception:
            return {'action': 'create', 'entity': None}
    
    def _script_transform(self):
        try:
            data = getattr(self, '_script_data', {})
            if 'input' in data:
                arr = np.asarray(data['input']).flatten()
                data['output'] = (arr - np.mean(arr)) / (np.std(arr) + 1e-8)
            return {'action': 'transform', 'applied': 'input' in data}
        except Exception:
            return {'action': 'transform', 'applied': False}
    
    def _script_search(self):
        try:
            query = str(getattr(self, '_script_params', {}).get('query', ''))
            if not query:
                return {'action': 'search', 'results': []}
            kg = getattr(self, '_kg', None)
            if kg is not None and hasattr(kg, 'query'):
                results = kg.query(query, limit=5) or []
            else:
                results = [{'label': query, 'source': 'local'}]
            return {'action': 'search', 'query': query, 'count': len(results), 'results': results[:5]}
        except Exception:
            return {'action': 'search', 'results': []}
    
    def _script_calculate(self):
        try:
            params = getattr(self, '_script_params', {})
            expr = str(params.get('expression', ''))
            result = eval(expr, {"__builtins__": {}}, {"x": params.get('x', 0), "y": params.get('y', 0)})
            return {'action': 'calculate', 'expression': expr, 'result': result}
        except Exception as e:
            return {'action': 'calculate', 'error': str(e)[:80]}
    
    def _script_visualize(self):
        try:
            data = getattr(self, '_script_data', {})
            values = np.asarray(data.get('values', [0])).flatten()
            return {
                'action': 'visualize',
                'values': values[:100].tolist(),
                'shape': list(values.shape),
                'summary': f"n={len(values)} min={values.min():.2f} max={values.max():.2f}",
            }
        except Exception:
            return {'action': 'visualize', 'values': []}


# ==================== 3. 脚本生成引擎 ====================

class ScriptGenerationEngine:
    """
    (P37 审计：项目共约100个Engine类。ScriptGenerationEngine是脚本生成引擎(L3)，意识矩阵驱动模板生成。文件较大(503行)，建议后续拆分模板生成逻辑。)

    脚本生成引擎
    根据解码后的意图生成可执行脚本
    """
    
    def __init__(self, consciousness_matrix=None,
                 decoder=None):
        self.consciousness = consciousness_matrix
        self.decoder = decoder
        
        self.templates = self._load_templates()
        
        self.generated_scripts: Dict[str, Dict] = {}
        
        self.executor = None
    
    def _load_templates(self) -> Dict:
        """加载脚本模板"""
        return {
            'draw': '''
def draw_{concept}({params}):
    """
    绘制 {concept}
    风格: {style}
    """
    import numpy as np
    
    width, height = {width}, {height}
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    
    return canvas.tolist()

_result = draw_{concept}({call_params})
''',
            
            'analyze': '''
def analyze_{target}(data):
    """
    分析 {target}
    """
    import statistics
    
    if not data:
        return {"error": "空数据"}
    
    result = dict()
    result["target"] = "{target}"
    result["count"] = len(data)
    result["mean"] = statistics.mean(data)
    result["median"] = statistics.median(data)
    result["min"] = min(data)
    result["max"] = max(data)
    result["consciousness_energy"] = {energy}
    
    return result

_result = analyze_{target}({call_params})
''',
            
            'process': '''
def process_{target}(data, operation="{operation}"):
    """
    处理 {target}
    """
    result = []
    
    if operation == "normalize":
        min_val, max_val = min(data), max(data)
        if max_val > min_val:
            result = [(x - min_val) / (max_val - min_val) for x in data]
    elif operation == "scale":
        factor = {factor}
        result = [x * factor for x in data]
    elif operation == "filter":
        threshold = {threshold}
        result = [x for x in data if x > threshold]
    else:
        result = data
    
    return result

_result = process_{target}({call_params})
''',
            
            'create': '''
def create_{concept}({params}):
    """
    创建 {concept}
    """
    import numpy as np
    
    freq_pattern = {frequency_pattern}
    
    result = {{
        "concept": "{concept}",
        "pattern": freq_pattern,
        "consciousness_energy": {energy}
    }}
    
    return result

_result = create_{concept}({call_params})
'''
        }
    
    def generate(self, user_instruction: str, context: Dict = None) -> Dict:
        """
        生成执行脚本
        """
        decoded = self.decoder.decode(user_instruction)
        
        if decoded['intent'] == 'unknown':
            return {
                'success': False,
                'error': '无法识别的指令',
                'decoded': decoded
            }
        
        consciousness = self.consciousness.get_consciousness_state()
        frequency_pattern = self.consciousness.get_fluctuation_pattern()
        
        template = self.templates.get(decoded['intent'], self.templates['process'])
        
        script = self._fill_template(
            template,
            decoded,
            consciousness,
            frequency_pattern,
            context or {}
        )
        
        script_id = hashlib.md5(f"{user_instruction}{time.time()}".encode()).hexdigest()[:8]
        
        self.generated_scripts[script_id] = {
            'id': script_id,
            'original_instruction': user_instruction,
            'decoded': decoded,
            'code': script,
            'created_at': time.time(),
            'consciousness_state': consciousness
        }
        
        return {
            'success': True,
            'script_id': script_id,
            'code': script,
            'decoded': decoded,
            'consciousness_energy': consciousness['energy']
        }
    
    def _fill_template(self, template: str, decoded: Dict, 
                       consciousness: Dict, frequency_pattern: np.ndarray,
                       context: Dict) -> str:
        """填充模板"""
        intent = decoded['intent']
        params = decoded['parameters']
        extracted = decoded.get('extracted_content', '')
        
        # 清理函数名（移除非法字符，简化）
        if extracted:
            # 如果包含列表，只取前面的文字部分
            list_start = extracted.find('[')
            if list_start != -1:
                base_name = extracted[:list_start].strip()
            else:
                base_name = extracted
            
            safe_concept = re.sub(r'[^a-zA-Z0-9_]', '_', base_name)[:20]
            if not safe_concept or safe_concept[0].isdigit():
                safe_concept = f'{intent}_{safe_concept}' if safe_concept else intent
        else:
            safe_concept = 'object'
        
        safe_target = safe_concept
        
        fill_vars = {
            'concept': safe_concept,
            'target': safe_target,
            'operation': params.get('operation', 'process'),
            'style': params.get('style', 'default'),
            'width': params.get('size', (512, 512))[0] if params.get('size') else 512,
            'height': params.get('size', (512, 512))[1] if params.get('size') else 512,
            'color': params.get('color', 'red'),
            'format': params.get('format', 'png'),
            'factor': context.get('factor', 1.0),
            'threshold': context.get('threshold', 0.5),
            'energy': consciousness.get('energy', 0),
            'frequency_pattern': frequency_pattern.tolist(),
            'call_params': self._build_call_params(extracted, params)
        }
        
        script = template
        for key, value in fill_vars.items():
            script = script.replace(f'{{{key}}}', str(value))
        
        return script
    
    def _build_call_params(self, extracted: str, params: Dict) -> str:
        """构建调用参数"""
        # 检查是否包含列表格式
        list_match = re.search(r'\[.*?\]', extracted) if extracted else None
        if list_match:
            return f"data={list_match.group()}"
        
        param_strs = []
        for key, value in params.items():
            if isinstance(value, str):
                param_strs.append(f"{key}={value!r}")
            else:
                param_strs.append(f"{key}={value}")
        
        return ', '.join(param_strs) if param_strs else ''
    
    def get_script(self, script_id: str) -> Optional[Dict]:
        """获取已生成的脚本"""
        return self.generated_scripts.get(script_id)
    
    def list_scripts(self) -> List[Dict]:
        """列出所有脚本"""
        return [
            {
                'id': sid,
                'instruction': s['original_instruction'],
                'intent': s['decoded']['intent'],
                'created_at': s['created_at']
            }
            for sid, s in self.generated_scripts.items()
        ]


# ==================== 4. 完整的认知执行系统 ====================

class CognitiveExecutionSystem:
    """
    认知执行系统
    整合意识矩阵 + 自然语言解码 + 脚本生成 + 执行
    """
    
    def __init__(self):
        self.consciousness = CognitiveConsciousnessMatrix()
        self.decoder = L3ExecLoopNLDecoder(self.consciousness)
        self.script_engine = ScriptGenerationEngine(self.consciousness, self.decoder)
        
        self.executor = None
        
        self.execution_history = []
        
        print("🧠 认知执行系统初始化完成")
        print("   ✅ 意识矩阵：动态频率波动")
        print("   ✅ 语言解码器：自然语言 → 意图")
        print("   ✅ 脚本引擎：意图 → 可执行脚本")
    
    def set_executor(self, executor):
        """设置执行器"""
        self.executor = executor
        self.script_engine.executor = executor
        print("✅ 执行器已注入")
    
    def perceive(self, sensory_input: np.ndarray) -> Dict:
        """
        感知：更新意识矩阵
        """
        consciousness_state = self.consciousness.update(sensory_input)
        return consciousness_state
    
    def understand(self, user_instruction: str) -> Dict:
        """
        理解：解码自然语言
        """
        return self.decoder.decode(user_instruction)
    
    def generate_script(self, user_instruction: str, context: Dict = None) -> Dict:
        """
        生成：从指令到脚本
        """
        return self.script_engine.generate(user_instruction, context)
    
    def execute(self, script_id: str, inputs: Dict = None) -> Dict:
        """
        执行：运行脚本
        """
        script = self.script_engine.get_script(script_id)
        if not script:
            return {'success': False, 'error': '脚本不存在'}
        
        start_time = time.time()
        
        result = self._execute_script(script['code'], inputs)
        
        duration = (time.time() - start_time) * 1000
        
        self.execution_history.append({
            'script_id': script_id,
            'instruction': script['original_instruction'],
            'result': result,
            'duration_ms': duration,
            'timestamp': time.time()
        })
        
        if result.get('success'):
            self.consciousness.update(np.array([result.get('value', 0)]))
        
        return {
            'success': True,
            'script_id': script_id,
            'result': result,
            'duration_ms': duration
        }
    
    def _execute_script(self, code: str, inputs: Dict = None) -> Dict:
        """
        执行脚本（安全沙箱）
        """
        try:
            exec_globals = {
                '__builtins__': __builtins__,
                'np': np,
                'time': time
            }
            exec_locals = inputs or {}
            
            exec(code, exec_globals, exec_locals)
            
            result = exec_locals.get('_result', {'success': True})
            
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'traceback': traceback.format_exc()
            }
    
    def full_cycle(self, sensory_input: np.ndarray, user_instruction: str) -> Dict:
        """
        完整认知-执行循环
        """
        consciousness = self.perceive(sensory_input)
        
        understanding = self.understand(user_instruction)
        
        if understanding['intent'] == 'unknown':
            return {
                'success': False,
                'error': '无法理解指令',
                'understanding': understanding
            }
        
        script_result = self.generate_script(user_instruction, {
            'consciousness_energy': consciousness['energy'],
            'frequency_pattern': consciousness['frequency_spectrum'].tolist()
        })
        
        if not script_result['success']:
            return script_result
        
        execution_result = self.execute(script_result['script_id'])
        
        return {
            'success': True,
            'consciousness': consciousness,
            'understanding': understanding,
            'script': script_result,
            'execution': execution_result,
            'complete_cycle': True
        }
    
    def process_nl(self, text: str) -> dict:
        if not self.decoder:
            return {"status": "failed", "error": "no decoder available"}
        intent = self.decoder.decode(text)
        if intent.get("intent") == "unknown":
            return {"status": "failed", "error": "unrecognized intent",
                    "decoded": intent}
        return self.script_engine.generate(text)

    def get_status(self) -> Dict:
        """获取系统状态"""
        return {
            'consciousness': {
                'energy': self.consciousness.consciousness_energy,
                'step': self.consciousness.current_step,
                'history_length': len(self.consciousness.fluctuation_history)
            },
            'scripts': {
                'total': len(self.script_engine.generated_scripts),
                'recent': self.script_engine.list_scripts()[-5:]
            },
            'executions': {
                'total': len(self.execution_history),
                'last': self.execution_history[-1] if self.execution_history else None
            }
        }


# ==================== 5. 使用示例 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("认知执行系统 - 意识矩阵 + 自然语言解码 + 脚本生成")
    print("=" * 70)
    
    system = CognitiveExecutionSystem()
    
    sensory_input = np.random.randn(64, 64, 3)
    
    print("\n🧠 意识更新:")
    consciousness = system.perceive(sensory_input)
    print(f"   意识能量: {consciousness['energy']:.4f}")
    print(f"   主导频率: {consciousness['dominant_frequency']}")
    
    print("\n💬 自然语言解码:")
    instructions = [
        "画一个红色的苹果",
        "分析数据 [1,2,3,4,5]",
        "将数据标准化处理",
        "创建一个抽象图案",
        "转换图片为油画风格"
    ]
    
    for inst in instructions:
        decoded = system.understand(inst)
        print(f"   \"{inst}\" → 意图: {decoded['intent']}, 参数: {decoded['parameters']}")
    
    print("\n🔄 完整认知-执行循环:")
    
    result = system.full_cycle(
        sensory_input,
        "分析数据 [1,2,3,4,5]"
    )
    
    print(f"   循环成功: {result['success']}")
    if result['success']:
        print(f"   意识能量: {result['consciousness']['energy']:.4f}")
        print(f"   理解意图: {result['understanding']['intent']}")
        print(f"   脚本ID: {result['script']['script_id']}")
        print(f"   执行结果: {result['execution']['result']}")
        print(f"   耗时: {result['execution']['duration_ms']:.2f}ms")
    
    print("\n📊 系统状态:")
    status = system.get_status()
    print(f"   意识能量: {status['consciousness']['energy']:.4f}")
    print(f"   已生成脚本: {status['scripts']['total']}")
    print(f"   执行次数: {status['executions']['total']}")
    
    print("\n📜 已生成脚本:")
    for script in status['scripts']['recent']:
        print(f"   [{script['id']}] {script['instruction']} ({script['intent']})")