# -*- coding: utf-8 -*-
"""
matrix subpackage

v2.0: 新增配置驱动变体工厂，消除硬编码 import
"""

import importlib

from common.L2_0_tools.importer.lazy_reexport import LazyReExporter

# ── 变体工厂 (v2.0 配置驱动) ──
from .factory import (
    get_matrix_factory,
    create_matrix_component,
    get_matrix_class,
    list_matrix_variants,
)
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'CognitiveMatrixCore': 'core',
    'MatrixState': 'core',
    'get_cognitive_matrix_core': 'core',
    'FourSeparationManager': 'four_separation_manager',
    'get_four_separation_manager': 'four_separation_manager',
    'SeparationManifest': 'four_separation_manager',
    'CognitiveMatrixUnified': 'variants.unified',
    'Experience': 'variants.multimodal',
    'FeedbackLearningSystem': 'variants.multimodal',
    'LightweightImageGenerator': 'variants.multimodal',
    'MultimodalCognitiveMatrix': 'variants.multimodal',
    'RealTimeVisionEncoder': 'variants.multimodal',
    'SceneKnowledgeGraph': 'variants.multimodal',
    # === DEPRECATED 别名 — 概念变体收敛（详见 optimization_cognitive_matrix.yaml） ===
    # 这些名字原散布于 L3/L4 多处，功能与 CognitiveMatrixCore 重叠。
    # 重导出指向 core.py 末尾的废弃别名（= CognitiveMatrixCore）。
    # 旧导入路径仍可用，但建议迁移到 CognitiveMatrixCore。
    'CognitiveConsciousnessMatrix': 'core',  # DEPRECATED
    'EmergentConsciousnessMatrix': 'core',   # DEPRECATED
    'ConsciousCognitiveMatrix': 'core',      # DEPRECATED
    'CognitiveMatrix': 'core',               # DEPRECATED (简化版别名)
    'MockCognitiveMatrix': 'core',           # DEPRECATED(Mock)
    'MockConsciousnessMatrix': 'core',       # DEPRECATED(Mock)
    'align_wave': 'wave_processing',
    'analyze_spatial_relations': 'spatio_temporal',
    'analyze_spatio_temporal_correlation': 'spatio_temporal',
    'analyze_spatio_temporal_relations': 'spatio_temporal',
    'analyze_temporal_relations': 'spatio_temporal',
    'assess_complexity': 'feature_extraction',
    'assess_spatial_complexity': 'feature_extraction',
    'assess_temporal_complexity': 'feature_extraction',
    'assess_uncertainty': 'feature_extraction',
    'check_consistency': 'hallucination_detection',
    'decode_wave': 'wave_processing',
    'detect_hallucination': 'hallucination_detection',
    'encode_to_wave': 'wave_processing',
    'frequency_features': 'frequency_features',
    'extract_past_states': 'wave_processing',
    'extract_spatio_temporal_info': 'feature_extraction',
    'extract_state_vector': 'feature_extraction',
    'frequency_features': 'feature_extraction',
    'fuse_representations': 'representation_fusion',
    'fuse_results': 'representation_fusion',
    'spatio_temporal': 'representation_fusion',
    'generate_initial_wave': 'wave_processing',
    'generate_spatial_embedding': 'feature_extraction',
    'generate_spatio_temporal_pattern': 'spatio_temporal',
    'generate_spatio_temporal_result': 'spatio_temporal',
    'generate_spatio_temporal_state': 'spatio_temporal',
    'generate_wave_pattern': 'wave_processing',
    'get_cognitive_matrix': 'variants.unified',
    'get_context_for_model': 'model_interaction',
    'get_day_of_week': 'feature_extraction',
    'get_dynamic_frequency': 'frequency_features',
    'get_season': 'feature_extraction',
    'get_time_of_day': 'feature_extraction',
    'init_dependencies': 'initialization',
    'integrate_spatio_temporal_pattern': 'spatio_temporal',
    'knowledge_graph_lookup': 'knowledge_queries',
    'frequency_features': 'variants.unified',
    'neural_network_recognition': 'knowledge_queries',
    'wave_processing': 'orchestrator',
    'prevent_hallucination': 'hallucination_detection',
    'process_hybrid': 'orchestrator',
    'process_multi_modal_input': 'model_interaction',
    'spatio_temporal': 'orchestrator',
    'process_text_input': 'model_interaction',
    'process_visual_input_with_hieroglyphic': 'model_interaction',
    'process_wave': 'wave_processing',
    'processing_mode': 'processing_mode',
    'transformer_semantics': 'knowledge_queries',
    'use_feature': 'variants.unified',
    'validate_context': 'hallucination_detection',
    'weighted_aggregate': 'knowledge_queries',
}

__all__ = [
    # 变体工厂 (v2.0 配置驱动)
    'get_matrix_factory',
    'create_matrix_component',
    'get_matrix_class',
    'list_matrix_variants',
    # 核心类
    'CognitiveMatrixCore', 'MatrixState', 'get_cognitive_matrix_core',
    'CognitiveMatrixUnified',
    'Experience',
    'FeedbackLearningSystem',
    'LightweightImageGenerator',
    'MultimodalCognitiveMatrix',
    'RealTimeVisionEncoder',
    'SceneKnowledgeGraph',
    # === DEPRECATED 别名（重导出到 CognitiveMatrixCore） ===
    'CognitiveConsciousnessMatrix',
    'EmergentConsciousnessMatrix',
    'ConsciousCognitiveMatrix',
    'CognitiveMatrix',
    'MockCognitiveMatrix',
    'MockConsciousnessMatrix',
    'align_wave',
    'analyze_spatial_relations',
    'analyze_spatio_temporal_correlation',
    'analyze_spatio_temporal_relations',
    'analyze_temporal_relations',
    'assess_complexity',
    'assess_spatial_complexity',
    'assess_temporal_complexity',
    'assess_uncertainty',
    'check_consistency',
    'decode_wave',
    'detect_hallucination',
    'encode_to_wave',
    'extract_frequency_features',
    'extract_past_states',
    'extract_spatio_temporal_info',
    'extract_state_vector',
    'extract_visual_features',
    'fuse_representations',
    'fuse_results',
    'fuse_results_with_spatio_temporal',
    'generate_initial_wave',
    'generate_spatial_embedding',
    'generate_spatio_temporal_pattern',
    'generate_spatio_temporal_result',
    'generate_spatio_temporal_state',
    'generate_wave_pattern',
    'get_cognitive_matrix',
    'get_context_for_model',
    'get_day_of_week',
    'get_dynamic_frequency',
    'get_season',
    'get_time_of_day',
    'init_dependencies',
    'integrate_spatio_temporal_pattern',
    'knowledge_graph_lookup',
    'list_features',
    'neural_network_recognition',
    'orchestrate_visual_processing',
    'prevent_hallucination',
    'process_hybrid',
    'process_multi_modal_input',
    'process_spatio_temporal',
    'process_text_input',
    'process_visual_input_with_hieroglyphic',
    'process_wave',
    'select_processing_mode',
    'transformer_semantics',
    'use_feature',
    'validate_context',
    'weighted_aggregate',
]

def __getattr__(name):
    """延迟加载"""
    if name in _class_module_map:
        module_name = _class_module_map[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)

    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError as e:
        _logger.debug("__getattr__ 执行失败: %s", e)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# === LazyReExporter 标记 — 废弃别名的统一聚合点 ===
# 供扫描器/工具识别（hasattr(module, '_deprecated_reexport')）。
# 实际重导出仍由上方 _class_module_map + __getattr__ 完成，
# 此实例作为元数据快照，便于外部审计废弃别名清单。
_deprecated_reexport = LazyReExporter({
    'CognitiveConsciousnessMatrix': f'{__name__}.core',
    'EmergentConsciousnessMatrix': f'{__name__}.core',
    'ConsciousCognitiveMatrix': f'{__name__}.core',
    'CognitiveMatrix': f'{__name__}.core',
    'MockCognitiveMatrix': f'{__name__}.core',
    'MockConsciousnessMatrix': f'{__name__}.core',
})
_deprecated_reexport_map = _deprecated_reexport.symbol_map  # 公开标记属性
