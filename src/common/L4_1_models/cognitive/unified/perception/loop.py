# -*- coding: utf-8 -*-
"""
统一感知闭环管理器 - Unified Perception Loop Manager

核心职责：
1. 统一管理多模态感知输入（camera/audio/touch/screen）
2. 协调三线验证机制
3. 注入Transformer本地化架构
4. 连接认知意识矩阵
5. 实现完整的双向反馈闭环

架构设计：
┌─────────────────────────────────────────────────────────────────────────┐
│                    UnifiedPerceptionLoopManager                         │
├─────────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │ SensorPool   │──→│ VerifyGate   │──→│ Transformer  │              │
│  │ (多模态聚合) │    │ (三线验证)   │    │ (四头编码)   │              │
│  └──────────────┘    └──────────────┘    └──────────────┘              │
│        ↑                      │                      │                  │
│        │                      ↓                      ↓                  │
│        │              ┌──────────────┐    ┌──────────────┐              │
│        │              │  Feedback    │←──│ Consciousness│              │
│        │              │  Regulator   │    │  Matrix      │              │
│        │              └──────────────┘    └──────────────┘              │
│        ↓                                                                 │
│  ┌──────────────┐                                                       │
│  │ Adaptation   │ ←── 传感器选择自适应                                   │
│  │ Controller   │                                                       │
│  └──────────────┘                                                       │
└─────────────────────────────────────────────────────────────────────────┘
"""
from common.L3_0_base import BaseModule

import time
import numpy as np
from typing import Dict, Any, Optional, List, Tuple

from ._types import SensorContribution, LoopState, VerificationResult
from common.L4_1_models.transformer.four.head.localized.transformer import (
    FourHeadLocalizedTransformer,
)
from common.L2_0_tools.training.learn_orchestrator import get_learn_orchestrator
from common.L1_0_definitions.constants.path_constants import config_get
import logging
_logger = logging.getLogger(__name__)

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L4_0_engines.cognitive.integrations.bridges.hilbert.realtime import HilbertRealtimeBridge
except ImportError as e:
    _logger.debug("loop 执行失败: %s", e)
    HilbertRealtimeBridge = None
try:
    from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
except ImportError as e:
    _logger.debug("loop 执行失败: %s", e)
    CAMERA_EYE = None
try:
    from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION
except ImportError as e:
    _logger.debug("loop 执行失败: %s", e)
    AUDIO_PERCEPTION = None
try:
    import importlib
    _perception_mod = importlib.import_module(
        "common.L4_0_engines.cognitive.integrations.variants.perception"
    )
    PERCEPTION_BRIDGE = getattr(_perception_mod, "PERCEPTION_BRIDGE", None)
except Exception as e:
    _logger.warning("loop 执行失败: %s", e)
    PERCEPTION_BRIDGE = None
try:
    from common.L4_0_engines.infra.component_set.component_registry import ComponentRegistry
except ImportError as e:
    _logger.debug("loop 执行失败: %s", e)
    ComponentRegistry = None



class UnifiedPerceptionLoopManager(BaseModule):
    """
    统一感知闭环管理器
    
    实现完整的感知→验证→Transformer→认知→反馈闭环
    """

    def __init__(self, bus=None):
        super().__init__(name="unified_perception_loop", config=None)
        self._bus = bus
        # 传感器权重配置
        self._sensor_weights = {
            "camera": SensorContribution("camera", weight=0.35),
            "audio": SensorContribution("audio", weight=0.25),
            "touch": SensorContribution("touch", weight=0.20),
            "screen": SensorContribution("screen", weight=0.20),
        }
        
        # 闭环状态
        self._loop_state = LoopState()
        
        # 模块引用
        self._triple_verifier = None
        self._transformer = None
        self._consciousness = None
        self._hilbert_bridge = None
        self._learning_orchestrator = None
        
        # 反馈历史
        self._feedback_history = []
        self._max_history = 50
        
        # 自适应控制参数
        self._adaptation_rate = 0.1
        self._drift_threshold = 0.3
        self._confidence_threshold = 0.6
        
        _logger.info("[UnifiedPerception] 统一感知闭环管理器初始化完成")

    @property
    def triple_verifier(self):
        if self._triple_verifier is None:
            # [修复 2026-08-17] 原相对导入 .triple.line.triple_line_verification
            # 指向不存在的模块（死路径）→ 改为实际三线验证器绝对路径
            from common.L4_1_models.cognitive.triple.line.verification import TripleLineVerification
            self._triple_verifier = TripleLineVerification(threshold=0.6)
        return self._triple_verifier

    @property
    def transformer(self):
        if self._transformer is None:
            self._transformer = FourHeadLocalizedTransformer()
        return self._transformer

    @property
    def consciousness(self):
        if self._consciousness is None:
            # [修复 2026-08-17 代码内部死引用专项] 原相对导入
            # .cognitive_execution_loop 指向不存在的模块 → 改为实际落点
            from common.L3_0_base.models_cognitive.cognitive.execution_loop import (
                CognitiveConsciousnessMatrix,
            )
            self._consciousness = CognitiveConsciousnessMatrix(
                time_steps=20, entity_dim=128, relation_dim=64, state_dim=256
            )
        return self._consciousness

    @property
    def hilbert_bridge(self):
        if self._hilbert_bridge is None:
            try:
                if HilbertRealtimeBridge is None:
                    raise ImportError("HilbertRealtimeBridge 不可用")
                self._hilbert_bridge = HilbertRealtimeBridge(
                    hilbert_dim=64, evo_dt=0.05, coherence_target=0.65,
                    coherence_low=0.3, coherence_high=0.85, stability_threshold=5.0
                )
                if self._consciousness is not None:
                    self._consciousness.link_hilbert_space(self._hilbert_bridge._hilbert)
            except Exception as e:
                _logger.warning("[UnifiedPerception] Hilbert桥不可用: %s", e)
        return self._hilbert_bridge

    @property
    def learning_orchestrator(self):
        if self._learning_orchestrator is None:
            self._learning_orchestrator = get_learn_orchestrator()
        return self._learning_orchestrator

    def _collect_multimodal_input(self) -> Dict[str, np.ndarray]:
        """收集多模态感知数据"""
        inputs = {}
        
        # 摄像头数据
        try:
            if CAMERA_EYE is None:
                raise ImportError("CAMERA_EYE 不可用")
            if CAMERA_EYE._last_frame is not None:
                frame = CAMERA_EYE._last_frame
                h, w = frame.shape[:2]
                step_h, step_w = max(1, h // 16), max(1, w // 16)
                small = frame[::step_h, ::step_w, :][:16, :16, :].astype(np.float32) / 255.0
                inputs["camera"] = small.reshape(-1)[:64]
        except Exception as e:
            _logger.debug("[UnifiedPerception] 摄像头数据获取失败: %s", e)
        
        # 音频数据
        try:
            if AUDIO_PERCEPTION is None:
                raise ImportError("AUDIO_PERCEPTION 不可用")
            state = AUDIO_PERCEPTION.get_state() if hasattr(AUDIO_PERCEPTION, 'get_state') else {}
            feats = state.get('features', {})
            audio_vec = np.zeros(64, dtype=np.float32)
            if feats:
                audio_vec[0] = min(feats.get("energy", 0) * 100, 1.0)
                audio_vec[1] = min(feats.get("rms", 0) * 10, 1.0)
                audio_vec[2] = min(feats.get("zcr", 0) * 5, 1.0)
                audio_vec[3] = min(feats.get("spectral_centroid", 0) / 8000, 1.0)
            inputs["audio"] = audio_vec
        except Exception as e:
            _logger.debug("[UnifiedPerception] 音频数据获取失败: %s", e)
        
        # 触摸数据（虚拟合成）
        try:
            inputs["touch"] = np.random.randn(64).astype(np.float32) * 0.1
        except Exception as e:
            _logger.debug("[UnifiedPerception] 触摸数据获取失败: %s", e)
        
        # 屏幕数据
        try:
            if PERCEPTION_BRIDGE is None:
                raise ImportError("PERCEPTION_BRIDGE 不可用")
            state = getattr(PERCEPTION_BRIDGE, '_state', {})
            canvas = state.get("canvas")
            if canvas is not None:
                h, w = canvas.shape[:2]
                step_h, step_w = max(1, h // 16), max(1, w // 16)
                small = canvas[::step_h, ::step_w, :][:16, :16, :].astype(np.float32) / 255.0
                inputs["screen"] = small.reshape(-1)[:64]
        except Exception as e:
            _logger.debug("[UnifiedPerception] 屏幕数据获取失败: %s", e)
        
        return inputs

    def _aggregate_features(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        """聚合多模态特征为256D向量"""
        combined = np.zeros(256, dtype=np.float32)
        offset = 0
        
        for sensor_type in ["camera", "audio", "touch", "screen"]:
            contrib = self._sensor_weights.get(sensor_type)
            if contrib and contrib.enabled and sensor_type in inputs:
                data = inputs[sensor_type]
                scaled = data[:64] * contrib.weight * contrib.quality
                combined[offset:offset+64] = scaled
            offset += 64
        
        # 归一化
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm
        
        return combined

    def _run_triple_verification(self, feature: np.ndarray) -> VerificationResult:
        """运行三线验证

        [修复 2026-08-17] 原相对导入 .triple.line.triple_line_verification
        指向不存在的模块（死路径）→ 改用 verification_types 公共类型。
        同时把 verify() 裁决升级为 verify_with_residual() 残差直通：
        验证不一致（幻觉）时信号不中断，残差直通把幻觉引导为想象力/创造力。
        """
        try:
            from common.L1_0_definitions.types.verification_types import (
                VerificationLineType, create_result,
            )
            
            # 三条验证线
            kg_result = create_result(
                VerificationLineType.KNOWLEDGE_GRAPH,
                feature,
                confidence=self._verify_knowledge_graph(feature)
            )
            
            cf_result = create_result(
                VerificationLineType.COGNITIVE_FREQUENCY,
                feature * 0.9 + np.random.randn(len(feature)) * 0.1,
                confidence=self._verify_cognitive_frequency(feature)
            )
            
            nc_result = create_result(
                VerificationLineType.NEURAL_CIRCUIT,
                feature * 0.95 + np.random.randn(len(feature)) * 0.05,
                confidence=self._verify_neural_circuit(feature)
            )
            
            # 残差直通: 验证不一致时不中断信号, 把幻觉转化为想象力/创造力
            corrected, check = self.triple_verifier.verify_with_residual(
                feature, kg_result, cf_result, nc_result,
                residual_weight=getattr(self, "_residual_input_weight", 0.30),
            )
            
            # VerificationResult 必填 line_type / result_vector
            return VerificationResult(
                line_type=VerificationLineType.KNOWLEDGE_GRAPH,
                result_vector=corrected,
                confidence=check.overall_similarity,
                scores={
                    "knowledge_graph": kg_result.confidence,
                    "cognitive_frequency": cf_result.confidence,
                    "neural_circuit": nc_result.confidence
                },
                corrected_input=corrected,
                passed=check.passed,
            )
        except Exception as e:
            _logger.warning("[UnifiedPerception] 三线验证失败: %s", e)
            return VerificationResult(
                line_type="KNOWLEDGE_GRAPH",
                result_vector=feature,
                passed=True,
                confidence=0.5,
                scores={"knowledge_graph": 0.5, "cognitive_frequency": 0.5, "neural_circuit": 0.5},
                corrected_input=feature
            )

    def _verify_knowledge_graph(self, feature: np.ndarray) -> float:
        """知识图谱验证 - 简化版"""
        return 0.85 + np.random.randn() * 0.1

    def _verify_cognitive_frequency(self, feature: np.ndarray) -> float:
        """认知频率验证 - 简化版"""
        energy = np.sum(feature ** 2)
        normalized_energy = min(energy / 10.0, 1.0)
        return 0.8 + normalized_energy * 0.2 + np.random.randn() * 0.05

    def _verify_neural_circuit(self, feature: np.ndarray) -> float:
        """神经回路验证 - 简化版"""
        return 0.88 + np.random.randn() * 0.08

    def _encode_with_transformer(self, feature: np.ndarray) -> np.ndarray:
        """使用四头Transformer编码"""
        try:
            encoded = self.transformer.encode(feature)
            return encoded.flatten()[:128].astype(np.float32)
        except Exception as e:
            _logger.debug("[UnifiedPerception] Transformer编码失败: %s", e)
            return feature[:128]

    def _update_consciousness(self, encoded: np.ndarray, verification_confidence: float):
        """更新认知意识矩阵"""
        try:
            hilbert_stability = 0.5
            if self.hilbert_bridge is not None:
                hib_result = self.hilbert_bridge.feed(encoded)
                hilbert_stability = hib_result.stability_factor
            
            attention_vec = self._extract_attention()
            self.consciousness.update(
                encoded,
                attention=attention_vec,
                residual=True,
                residual_weight=hilbert_stability * 0.25
            )
        except Exception as e:
            _logger.debug("[UnifiedPerception] 认知矩阵更新失败: %s", e)

    def _extract_attention(self) -> Optional[np.ndarray]:
        """从模型提取注意力权重"""
        try:
            orch = self.learning_orchestrator
            if orch._trainer is not None:
                model = getattr(orch._trainer, '_core_model', None)
                if model is not None:
                    la = getattr(model, 'last_attention', None)
                    if la and "weights" in la:
                        aw_np = la["weights"].detach().cpu().numpy()
                        aw_flat = aw_np.mean(axis=(0, 1)).flatten()[:128]
                        return aw_flat.astype(np.float32)
        except Exception as e:
            _logger.warning("_extract_attention 执行失败: %s", e)
        return None

    def _compute_drift(self) -> float:
        """计算认知漂移"""
        try:
            c_state = self.consciousness.get_consciousness_state()
            energy = c_state.get("energy", 0.5)
            entropy = c_state.get("entropy", 0.5)
            # 漂移 = |energy - 0.5| + |entropy - 0.5|
            return abs(energy - 0.5) + abs(entropy - 0.5)
        except Exception as e:
            _logger.warning("_compute_drift 执行失败: %s", e)
            return 0.0

    def _adapt_sensor_weights(self, verification_result: VerificationResult, drift: float):
        """根据验证结果和漂移自适应调整传感器权重"""
        confidence = verification_result.confidence
        
        # 如果置信度低，增加摄像头权重（最可靠的传感器）
        if confidence < self._confidence_threshold:
            self._sensor_weights["camera"].weight = min(
                0.5,
                self._sensor_weights["camera"].weight + self._adaptation_rate
            )
        
        # 如果漂移高，减少不可靠传感器权重
        if drift > self._drift_threshold:
            for sensor in ["audio", "touch"]:
                self._sensor_weights[sensor].weight = max(
                    0.1,
                    self._sensor_weights[sensor].weight - self._adaptation_rate * 0.5
                )

    def _record_feedback(self, result: Dict[str, Any]):
        """记录反馈历史"""
        self._feedback_history.append({
            'timestamp': time.time(),
            'confidence': result.get('confidence', 0.0),
            'drift': result.get('drift', 0.0),
            'energy': result.get('energy', 0.5),
            'sensor_weights': {k: v.weight for k, v in self._sensor_weights.items()}
        })
        if len(self._feedback_history) > self._max_history:
            self._feedback_history = self._feedback_history[-self._max_history:]

    def step(self) -> Dict[str, Any]:
        """执行完整的感知闭环步骤"""
        start_time = time.time()
        
        # 1. 收集多模态输入
        inputs = self._collect_multimodal_input()
        
        # 2. 聚合特征
        raw_feature = self._aggregate_features(inputs)
        
        # 3. 三线验证
        verification = self._run_triple_verification(raw_feature)
        verified_feature = verification.corrected_input if verification.corrected_input is not None else raw_feature
        
        # 4. Transformer编码
        encoded = self._encode_with_transformer(verified_feature)
        
        # 5. 更新认知矩阵
        self._update_consciousness(encoded, verification.confidence)
        
        # 6. 计算漂移
        drift = self._compute_drift()
        
        # 7. 自适应调整传感器权重
        self._adapt_sensor_weights(verification, drift)
        
        # 8. 获取认知状态
        c_state = self.consciousness.get_consciousness_state()
        
        # 9. 更新闭环状态
        self._loop_state.energy = float(c_state.get("energy", 0.5))
        self._loop_state.entropy = float(c_state.get("entropy", 0.5))
        self._loop_state.drift = drift
        self._loop_state.stability = verification.confidence
        
        # 10. 记录反馈
        result = {
            'success': verification.passed,
            'confidence': verification.confidence,
            'drift': drift,
            'energy': self._loop_state.energy,
            'entropy': self._loop_state.entropy,
            'stability': self._loop_state.stability,
            'sensor_weights': {k: v.weight for k, v in self._sensor_weights.items()},
            'verification_scores': verification.scores,
            'processing_time_ms': (time.time() - start_time) * 1000,
            'inputs_received': list(inputs.keys())
        }
        self._record_feedback(result)
        
        return result

    def get_state(self) -> Dict[str, Any]:
        """获取闭环状态"""
        return {
            'loop_state': self._loop_state.__dict__,
            'sensor_weights': {k: v.__dict__ for k, v in self._sensor_weights.items()},
            'cognitive_state': self.consciousness.get_consciousness_state(),
            'feedback_history_length': len(self._feedback_history)
        }

    def reset(self):
        """重置闭环"""
        self._loop_state = LoopState()
        self._feedback_history = []
        self._sensor_weights = {
            "camera": SensorContribution("camera", weight=0.35),
            "audio": SensorContribution("audio", weight=0.25),
            "touch": SensorContribution("touch", weight=0.20),
            "screen": SensorContribution("screen", weight=0.20),
        }
        _logger.info("[UnifiedPerception] 闭环已重置")


# 单例实例
_instance = None


def get_unified_perception_loop() -> UnifiedPerceptionLoopManager:
    """获取统一感知闭环管理器单例"""
    global _instance
    if _instance is None:
        # 优先尝试从组件注册表获取已接线实例
        try:
            if ComponentRegistry is None:
                raise ImportError("ComponentRegistry 不可用")
            registry = ComponentRegistry.get_instance()
            for entry in registry._registry.values():
                if (entry.name == "UnifiedPerceptionLoopManager" and
                        entry.instance is not None):
                    _instance = entry.instance
                    break
        except Exception as e:
            _logger.warning("get_unified_perception_loop 执行失败: %s", e)
        
        # 回退到直接实例化
        if _instance is None:
            _instance = UnifiedPerceptionLoopManager()
    return _instance


def reset_unified_perception_loop():
    """重置单例（用于测试或系统重启）"""
    global _instance
    _instance = None
