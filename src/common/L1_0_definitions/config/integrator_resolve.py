# -*- coding: utf-8 -*-
r"""
配置集成器 — 模块解析 Mixin

包含:
  - _infer_brain_region: 根据模块路径和类名推断所属脑区
  - get_real_module: 统一入口，任意名字 → 真实可导入路径
  - _fuzzy_resolve: 模糊匹配，精确匹配失败时的兜底策略
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger("ConfigIntegrator")


class ConfigIntegratorResolveMixin:
    """模块解析相关方法 Mixin"""

    def _infer_brain_region(self, python_path: str, class_name: str = "") -> str:
        """根据模块路径和类名推断所属脑区

        采用三轮匹配策略:
          第一轮 (类名优先): 用真实类名做精确脑区映射
          第二轮 (路径精确匹配): 解剖学脑区 + 神经递质系统
          第三轮 (功能匹配): 功能系统 — 兜底匹配
          未匹配: association
        """
        path_lower = python_path.lower()
        cls_name = python_path.split('.')[-1] if '.' in python_path else python_path
        real_cls = (class_name or cls_name).lower()
        full_text = f"{path_lower} {real_cls}"

        # ── 第零轮: 真实类名精确映射 (最高优先级) ──────────
        # 处理通用文件路径(如 brain_core.py)中包含多类的情况
        class_name_map = {
            # 额叶 / 前额叶
            'frontal': [
                'workingmemorybuffer', 'working_memory', 'workingmemory',
                'prefrontal', 'dlpfc', 'vlpfc', 'orbitofrontal',
                'executivecontroller', 'planningengine', 'goaldirected',
                'inhibitorycontrol', 'taskscheduler',
            ],
            # 边缘系统
            'limbic': [
                'amygdala', 'hippocampus', 'hippocampusconsolidator',
                'entorhinal', 'parahippocampal', 'cingulate',
                'insula', 'hypothalamus', 'hypothalamic',
            ],
            # 丘脑
            'thalamus': [
                'thalamus', 'thalamicrelay', 'thalamicvisual',
            ],
            # 基底节
            'basal_ganglia': [
                'basalganglia', 'striatum', 'striatal',
                'substantianigra', 'globuspallidus',
            ],
            # 脑干
            'brainstem': [
                'brainstem', 'reticularformation', 'midbrain',
                'pons', 'medulla', 'locuscoeruleus',
            ],
            # 神经递质系统
            'dopaminergic': [
                'dopaminerewardsystem', 'dopaminergic',
                'dopaminemodulator', 'rewardprediction',
            ],
            'serotonergic': [
                'serotonergic', 'serotoninsystem', 'moodstabilizer',
            ],
            'gaba': [
                'gabainhibitorynetwork', 'gabaergic',
                'inhibitorynetwork', 'lateralinhibition',
            ],
            'glutamatergic': [
                'glutamatergic', 'excitatorynetwork',
            ],
            'cholinergic': [
                'cholinergic', 'acetylcholinesystem',
                'arousalcontroller', 'basalforebrain',
            ],
            'noradrenergic': [
                'noradrenergic', 'norepinephrinesystem',
                'locuscoeruleussystem', 'alertnesscontroller',
            ],
            # 运动
            'motor': [
                'motorcortex', 'motorplanner', 'premotor',
                'supplementarymotor', 'actionexecutor',
            ],
            # 记忆
            'memory': [
                'dualhilbertmemory', 'episodicmemory', 'semanticmemory',
                'memoryconsolidator', 'memorybuffer',
            ],
        }
        for region, class_keywords in class_name_map.items():
            for kw in class_keywords:
                if kw in real_cls:
                    return region

        # ── 第一轮: 解剖学脑区 (高优先级) ──────────
        anatomy_regions = [
            ('cerebellar', [
                'cerebellar', 'cerebellum', 'pontine', 'vestibular',
                'cmac', 'cerebellum_controller', 'motor_calibrator',
            ]),
            ('limbic', [
                'limbic', 'amygdala', 'cingulate', 'insula',
                'hypothalamic', 'hypothalamus',
                'hippocampus', 'hippocampal', 'parahippocampal', 'entorhinal',
            ]),
            ('brainstem', [
                'brainstem', 'brain_stem', 'midbrain', 'reticular',
                'locus_coeruleus', 'raphe', 'brainstem_processor',
            ]),
            ('frontal', [
                'frontal', 'prefrontal', 'orbitofrontal', 'dlpfc', 'vlpfc',
                'anterior_cingulate', 'frontal_lobe',
            ]),
            ('parietal', [
                'parietal', 'postcentral', 'precuneus', 'inferior_parietal',
                'spatial_processor', 'spatialclaw',
            ]),
            ('temporal', [
                'temporal', 'temporal_lobe', 'superior_temporal',
                'inferior_temporal', 'middle_temporal',
                'temporal_consiousness', 'temporal_perception',
            ]),
            ('thalamus', [
                'thalamus', 'thalamic',
            ]),
            ('basal_ganglia', [
                'basal_ganglia', 'striatal',
            ]),
            ('occipital', [
                'occipital', 'visual_cortex',
            ]),
        ]
        for region, keywords in anatomy_regions:
            for kw in keywords:
                if kw in full_text:
                    return region

        # ── 第二轮: 神经递质系统 (中高优先级) ──────────
        transmitter_regions = [
            ('gaba', [
                'gaba', 'gabaergic', 'inhibitory_system', 'neural_inhibitor',
            ]),
            ('glutamatergic', [
                'glutamate', 'glutamatergic', 'excitatory_system',
            ]),
            ('dopaminergic', [
                'dopamine', 'dopaminergic', 'reward_system',
            ]),
            ('serotonergic', [
                'serotonin', 'serotonergic',
            ]),
            ('cholinergic', [
                'acetylcholine', 'cholinergic', 'arousal_system',
            ]),
            ('noradrenergic', [
                'noradrenaline', 'norepinephrine', 'noradrenergic',
                'alertness_system',
            ]),
        ]
        for region, keywords in transmitter_regions:
            for kw in keywords:
                if kw in full_text:
                    return region

        # ── 第三轮: 功能系统 (通用匹配) ──────────
        functional_regions = [
            ('vision', [
                'vision', 'visual', 'generative_vision', 'vision_encoder',
                'visual_perception', 'vision_model', 'visual_spike',
                'visual_cognitive', 'wave_visual', 'visual_detector',
                'visual_spatial', 'image_encoder', 'image_processor',
                'yolo', 'camera', 'optical',
                'core_visual', 'visual_screen', 'visual_virtual_screen',
            ]),
            ('audio', [
                'audio', 'auditory', 'cochlear',
                'audio_encoder', 'audio_perceptor', 'audio_models',
                'audio_consciousness', 'tts', 'acoustic',
                'audio_perception', 'audio_loop', 'microphone',
            ]),
            ('language', [
                'language', 'lang_network', 'linguistic', 'semantic',
                'nlp', 'tokenizer', 'natural_language',
                'language_to_action', 'state_to_language',
                'language_consciousness', 'myth_projection',
                'concept_provenance',
            ]),
            ('memory', [
                'memory', 'working_memory', 'episodic',
                'semantic_memory', 'graph_memory', 'memory_system',
                'memory_buffer', 'hilbert_memory', 'dual_memory',
                'memory_hall', 'tianlao_memory', 'cognitive_memory',
            ]),
            ('attention', [
                'attention', 'attentional', 'selective_attention',
                'attention_system',
                'base_attention', 'base_sparse_attention',
                'multi_source_attention', 'four_head_attention',
                'bidirectional_attention', 'event_attention',
                'social_attention', 'attention_layer',
                'sparse_attention', 'msa_sparse',
            ]),
            ('consciousness', [
                'consciousness', 'conscious', 'awareness', 'subjective',
                'consciousness_field', 'consciousness_gateway',
                'consciousness_clock', 'consciousness_daemon',
                'consciousness_ensemble', 'consciousness_prover',
                'global_workspace', 'gatekeeper',
                'global_stability_controller',
                'consciousness_space', 'continuous_consciousness',
            ]),
            ('emotion', [
                'emotion', 'emotional', 'affective', 'mood', 'feelings',
                'emotion_modulator', 'emotion_evaluator',
                'empathy',
            ]),
            ('decision', [
                'decision', 'decision_making',
                'decision_system', 'decision_execution',
                'adaptive_decision', 'integrated_decision',
                'autonomous_evaluation', 'self_evaluation',
                'completeness_boundary', 'godel', 'gödel',
            ]),
            ('motor', [
                'motor', 'motor_control', 'motor_system', 'motor_cortex',
                'motor_planner', 'movement', 'action_planner',
                'motor_execution', 'motor_unit',
                'action_decoder', 'action_executor', 'motor_layer',
            ]),
            ('sensorimotor', [
                'sensorimotor', 'sensory', 'sensor', 'sensory_cache',
                'sensor_pool', 'sensor_adapter', 'sensory_mixin',
                'sensor_data_pool', 'unified_sensor_pool',
                'environment_sensor', 'env_sensor',
                'ovd', 'perception',
                'sensory_processor', 'enhanced_sensor',
                'sensory_types', 'perception_loop',
                'unified_perception',
            ]),
            ('cognitive', [
                'cognitive', 'cognition', 'thinking', 'reasoning',
                'meta_cognition', 'cognitive_matrix',
                'cognitive_enhancement', 'cognitive_stack',
                'cognitive_state', 'cognitive_context',
                'cognitive_entity', 'cognitive_namespace',
                'cognitive_perception', 'cognitive_wave',
                'cognitive_introspection', 'cognitive_attention',
                'cognitive_healing', 'cognitive_validator',
                'cognitive_curiosity', 'cognitive_integrations',
                'cognitive_association', 'deep_cognitive',
                'advanced_cognitive',
                'cognitive_consolidation', 'world_model',
                'recursive_cognition', 'active_learning',
                'web_learning', 'meta_learning',
                'cortical_traveling_wave', 'cortical_wave_belt',
            ]),
            ('learning', [
                'learning', 'learn_', 'learning_rate', 'plasticity',
                'learning_system', 'learning_engine',
                'learning_rule', 'plasticity_rule',
                'auto_learning', 'self_learning',
                'self_evolving', 'self_programming',
                'self_healing', 'self_improver',
                'evolution', 'neurogenesis', 'self_growing',
                'pretrainer', 'trainer', 'training',
                'deep_learning', 'reinforcement_learning',
                'intrinsic_motivation', 'intrinsic_reward',
                'inverse_dynamics', 'count_based_exploration',
                'aligned_vocab_trainer', 'meditation',
                'model_evolution', 'architecture_evolution',
            ]),
            ('creativity', [
                'creativity', 'creative', 'imagination', 'divergent',
                'brainstorm', 'creative_generator', 'imagination_system',
                'cognitive_matrix_bridge',
                'imagination_engine', 'imagination_pipeline',
            ]),
            ('default', [
                'default_mode', 'dmn', 'resting_state',
                'dream', 'sleep', 'dream_diary', 'dream_consolidation',
                'dream_creativity', 'base_sleep',
            ]),
            ('self_reference', [
                'self_model', 'self_awareness', 'self_reference',
                'self_representations', 'recursive_self_model',
                'self_growing', 'self_validator', 'self_healing',
                'self_programming', 'self_improv',
                'self_evaluation', 'self_assembling',
                'runtime_self_validator', 'self_updater',
                'code_introspector',
            ]),
            ('social_cognition', [
                'social', 'social_cognition',
                'empathy', 'social_processor', 'social_channel',
            ]),
            ('metacognition', [
                'meta_cognition', 'metacognition', 'meta_learning',
                'self_monitoring', 'meta_cognitive',
                'introspector',
                'monitoring_mixin', 'reflection_mixin',
                'reporting_mixin', 'adaptation_mixin',
                'meta_cognition_layer', 'meta_feature',
                'introspect', 'meta_introspector',
            ]),
            ('research', [
                'research', 'godel', 'memetics',
                'hypothesis', 'program_synthesis',
                'liquid_topology', 'liquid_state',
            ]),
            ('world_model', [
                'world_model', 'world.model',
                'layered_world', 'world_layer',
                'world_modeling', 'algorithms',
            ]),
            ('neural', [
                'neural', 'snn', 'spiking',
                'neural_matrix', 'neural_unified',
                'neural_component',
            ]),
            ('infra', [
                'infra', 'infrastructure',
                'hot_reload', 'storage', 'module_collection',
                'module_registry', 'topology_dynamic',
                'sandbox', 'security', 'compute',
            ]),
            ('agent', [
                'agent', 'agent_orchestrator',
                'agent_kernel', 'multi_agent',
                'spatialclaw',
            ]),
            ('evolution', [
                'evolution', 'self_improve',
                'architecture_evolution', 'model_evolution',
                'evolutionary', 'evolving',
            ]),
            ('communications', [
                'communication', 'messaging',
                'federated', 'distributed',
                'networking', 'oss_connector',
                'tunnel', 'service_bus',
            ]),
            ('multimodal', [
                'multimodal', 'concept_graph',
                'multimodal_concept', 'pe_field',
                'field_cognitive',
            ]),
            ('desktop', [
                'desktop', 'browser',
                'smart_browser', 'desktop_services',
            ]),
            ('knowledge', [
                'knowledge', 'knowledge_graph',
                'kg_loader', 'syntax_graph',
            ]),
            ('hardware', [
                'hardware', 'hardware_compute',
                'dynamic_compute', 'sensor',
            ]),
            ('safety', [
                'safety', 'safety_system',
                'risk_assessment',
            ]),
        ]
        for region, keywords in functional_regions:
            for kw in keywords:
                if kw in full_text:
                    return region

        return 'association'

    def get_real_module(self, name: str) -> Optional[str]:
        """
        统一入口: 给任意一个名字 → 返回可直接 import 的真实 python_path
        优先级:
          1. 直接是已注册模块ID
          2. 是 alias → 查 alias_to_module
          3. 是 shell_path → 查 shell_to_real
          4. 是 class_name → 查 class_to_module
          5. [概念等价] 别名 → 查 equiv_alias_to_canonical
          6. [变体族] 族名/变体名 → 查 variant_families
          7. [注释@module] module_id → 查 scanned_moduleid_to_path
          8. [自动扫描] 逻辑名/类名 → 查 scanned_name_to_path / scanned_classes
          9. 最后尝试: 直接作为模块路径导入
        """
        if name in self._modules:
            cfg = self._modules[name]
            if isinstance(cfg, dict):
                return cfg.get('python_path') or name
            return name

        if name in self._alias_to_module:
            resolved = self._alias_to_module[name]
            if resolved in self._modules:
                cfg = self._modules[resolved]
                if isinstance(cfg, dict):
                    return cfg.get('python_path') or resolved
                return resolved
            return resolved

        if name in self._shell_to_real:
            return self._shell_to_real[name]

        if name in self._class_to_module:
            return self._class_to_module[name]

        if name in self._equiv_alias_to_canonical:
            canonical = self._equiv_alias_to_canonical[name]
            if canonical in self._equiv_canonical_to_path:
                return self._equiv_canonical_to_path[canonical]
            if canonical in self._scanned_classes:
                return self._scanned_classes[canonical]
            if canonical in self._class_to_module:
                return self._class_to_module[canonical]

        if name in self._variant_families:
            family = self._variant_families[name]
            default_var = family.get('default', '')
            variants = family.get('variants', {})
            if default_var and default_var in variants:
                vcfg = variants[default_var]
                vpath = vcfg.get('path', '')
                if vpath:
                    return vpath
                cls_name = vcfg.get('class_name', '')
                if cls_name and cls_name in self._scanned_classes:
                    return self._scanned_classes[cls_name]

        if name in self._scanned_moduleid_to_path:
            return self._scanned_moduleid_to_path[name]

        if name in self._scanned_alias_to_class:
            cls_name = self._scanned_alias_to_class[name]
            if cls_name in self._scanned_classes:
                return self._scanned_classes[cls_name]

        if name in self._scanned_classes:
            return self._scanned_classes[name]

        if name in self._scanned_name_to_path:
            return self._scanned_name_to_path[name]

        fuzzy_result = self._fuzzy_resolve(name)
        if fuzzy_result:
            return fuzzy_result

        try:
            __import__(name)
            return name
        except Exception:
            return None

    def _fuzzy_resolve(self, name: str) -> Optional[str]:
        """
        模糊匹配: 当精确匹配失败时，通过子串/词缀/驼峰转换等方式尝试解析。

        匹配策略 (按优先级):
          1. 名称作为子串出现在扫描类名中 (如 "hibert" → "HilbertMemory")
          2. 扫描类名作为子串出现在查询名称中
          3. 名称的 snake_case 版本出现在 scanned_name_to_path 中
          4. 首字母缩写匹配
        """
        import re

        name_lower = name.lower()
        name_parts = re.split(r'[_\s\-\.]+', name_lower)

        for cls_name, mod_path in self._scanned_classes.items():
            cls_lower = cls_name.lower()
            cls_parts = re.findall(r'[A-Z][a-z]*|[a-z]+|\d+', cls_name)
            cls_parts_lower = [p.lower() for p in cls_parts]

            if name_lower in cls_lower or cls_lower in name_lower:
                return mod_path

            matched = sum(1 for np in name_parts if len(np) >= 3
                         and any(np in cp for cp in cls_parts_lower))
            if matched >= max(1, len(name_parts) // 2):
                return mod_path

            name_initials = ''.join(p[0] for p in name_parts if p)
            cls_initials = ''.join(p[0].lower() for p in cls_parts_lower if p)
            if len(name_initials) >= 2 and name_initials == cls_initials:
                return mod_path

        for sn, mod_path in self._scanned_name_to_path.items():
            if sn in name_lower or name_lower in sn:
                return mod_path

        for cls_name, mod_path in self._scanned_classes.items():
            cls_snake = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', cls_name)
            cls_snake = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', cls_snake).lower()
            if cls_snake == name_lower or cls_snake.replace('_', '') == name_lower.replace('_', ''):
                return mod_path

        return None
