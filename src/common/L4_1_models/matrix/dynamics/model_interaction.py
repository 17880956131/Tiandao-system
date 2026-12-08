# -*- coding: utf-8 -*-
"""
认知矩阵 - 模型交互
文本处理、视觉处理、多模态
"""

import time
from typing import Dict, Any


def get_context_for_model(cognitive_state: Dict[str, Any], model_type: str) -> Dict[str, Any]:
    context = {}
    if model_type == 'gpt':
        if 'text_input' in cognitive_state:
            context['previous_text'] = cognitive_state.get('text_input')
        if 'text_output' in cognitive_state:
            context['previous_output'] = cognitive_state.get('text_output')
    elif model_type == 'hieroglyphic_nn':
        if 'visual_input' in cognitive_state:
            context['previous_visual'] = cognitive_state.get('visual_input')
    if 'multi_modal_result' in cognitive_state:
        context['multi_modal_context'] = cognitive_state.get('multi_modal_result')
    return context


def process_text_input(model_manager, cognitive_state, text, get_dynamic_frequency, update_cognitive_state):
    if not model_manager:
        return None
    try:
        context = get_context_for_model(cognitive_state, 'gpt')
        frequency_features = get_dynamic_frequency()
        result = model_manager.load_model('gpt').process_with_context(text, context)
        update_cognitive_state({
            'text_input': text, 'text_output': result,
            'last_text_timestamp': time.time(), 'last_frequency_features': frequency_features
        })
        return result
    except Exception as e:
        print(f"处理文本输入失败: {e}")
    return None


def process_visual_input_with_hieroglyphic(model_manager, cognitive_state, visual_data, update_cognitive_state):
    if not model_manager:
        return None
    try:
        context = get_context_for_model(cognitive_state, 'hieroglyphic_nn')
        result = model_manager.load_model('hieroglyphic_nn').process_with_context(visual_data, context)
        update_cognitive_state({
            'visual_input': visual_data, 'visual_output': result,
            'last_visual_timestamp': time.time()
        })
        return result
    except Exception as e:
        print(f"处理视觉输入失败: {e}")
    return None


def process_multi_modal_input(model_manager, cognitive_state, inputs, update_cognitive_state):
    results = {}
    if 'text' in inputs:
        results['text'] = process_text_input(
            model_manager, cognitive_state, inputs['text'],
            lambda: None, update_cognitive_state
        )
    if 'visual' in inputs:
        results['visual'] = process_visual_input_with_hieroglyphic(
            model_manager, cognitive_state, inputs['visual'], update_cognitive_state
        )
    if 'text' in results and 'visual' in results:
        combined = {
            'text': results['text'], 'visual': results['visual'],
            'combined': f"文本: {results['text']}, 视觉: {results['visual']}"
        }
        update_cognitive_state({'multi_modal_result': combined, 'last_multi_modal_timestamp': time.time()})
        return combined
    return results

