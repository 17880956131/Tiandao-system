# -*- coding: utf-8 -*-
"""
知识查询 - 知识图、神经网络、Transformer
"""

from typing import Dict, Any, List


def knowledge_graph_lookup(features: Dict[str, Any]) -> Dict[str, Any]:
    shape = features.get('shape', 'unknown')
    color = features.get('color', 'unknown')
    if shape == 'round' and color == 'red':
        return {'concept': 'apple', 'category': 'fruit',
                'properties': ['red', 'round', 'sweet'],
                'relations': ['grows_on_tree', 'eaten_raw'], 'confidence': 0.95}
    return {'concept': 'unknown', 'category': 'unknown',
            'properties': [], 'relations': [], 'confidence': 0.1}


def neural_network_recognition(features: Dict[str, Any]) -> Dict[str, Any]:
    shape = features.get('shape', 'unknown')
    color = features.get('color', 'unknown')
    texture = features.get('texture', 'unknown')
    if shape == 'round' and color == 'red' and texture == 'smooth':
        return {'object': 'apple', 'confidence': 0.92,
                'features': {'shape_score': 0.95, 'color_score': 0.9, 'texture_score': 0.85}}
    return {'object': 'unknown', 'confidence': 0.2,
            'features': {'shape_score': 0.3, 'color_score': 0.2, 'texture_score': 0.2}}


def transformer_semantics(features: Dict[str, Any]) -> Dict[str, Any]:
    shape = features.get('shape', 'unknown')
    color = features.get('color', 'unknown')
    if shape == 'round' and color == 'red':
        return {'description': 'A red round fruit that is sweet and crunchy',
                'functions': ['eating', 'baking', 'juicing'],
                'related_concepts': ['fruit', 'tree', 'health'], 'confidence': 0.88}
    return {'description': 'An unknown object', 'functions': [],
            'related_concepts': [], 'confidence': 0.1}


def weighted_aggregate(items: List[tuple], threshold: float = 0.3) -> List[str]:
    scores = {}
    for item, weight in items:
        if item not in scores:
            scores[item] = 0.0
        scores[item] += weight
    return [item for item, score in scores.items() if score > threshold]

