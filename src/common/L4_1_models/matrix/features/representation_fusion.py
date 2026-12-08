# -*- coding: utf-8 -*-
"""
表示融合 - 融合多个表示和结果
"""

from typing import Dict, Any, List
from ..monitoring.knowledge_queries import weighted_aggregate


def fuse_representations(representations: List[Dict[str, Any]], information_theory=None) -> Dict[str, Any]:
    fused = {
        'concept': 'unknown', 'confidence': 0.0,
        'properties': [], 'functions': [], 'related_concepts': [],
        'information_metrics': {}
    }
    info_metrics = []
    total_weight = 0.0

    for i, rep in enumerate(representations):
        confidence = rep.get('confidence', 0.0)
        entropy = 0.5
        if information_theory is not None:
            probabilities = information_theory.extract_probability_distribution(rep)
            entropy = information_theory.calculate_entropy(probabilities)
        weight = (1.0 - entropy) * confidence if entropy < 1.0 else 0.0
        info_metrics.append({'index': i, 'confidence': confidence, 'entropy': entropy, 'weight': weight})
        total_weight += weight

    if total_weight > 0:
        for m in info_metrics:
            m['normalized_weight'] = m['weight'] / total_weight
    else:
        for m in info_metrics:
            m['normalized_weight'] = 1.0 / len(info_metrics)

    weighted_confidence = 0.0
    concept_votes = {}

    for i, rep in enumerate(representations):
        weight = info_metrics[i]['normalized_weight']
        confidence = rep.get('confidence', 0.0)
        weighted_confidence += confidence * weight
        concept = rep.get('concept', rep.get('object', 'unknown'))
        if concept != 'unknown':
            concept_votes[concept] = concept_votes.get(concept, 0.0) + weight
        for key in ('properties', 'functions', 'related_concepts'):
            if key in rep:
                for item in rep[key]:
                    fused[key].append((item, weight))

    if concept_votes:
        fused['concept'] = max(concept_votes, key=concept_votes.get)
    for key in ('properties', 'functions', 'related_concepts'):
        fused[key] = weighted_aggregate(fused[key])

    fused['confidence'] = weighted_confidence
    fused['information_metrics'] = {
        'entropies': [m['entropy'] for m in info_metrics],
        'weights': [m['normalized_weight'] for m in info_metrics],
        'average_entropy': sum(m['entropy'] for m in info_metrics) / len(info_metrics) if info_metrics else 0.0
    }
    return fused


def fuse_results(result1, result2, weight1, weight2):
    fused_conf = result1['confidence'] * weight1 + result2['confidence'] * weight2
    best = result1 if result1['confidence'] > result2['confidence'] else result2
    if fused_conf > 0.8:
        certainty = 'high'
    elif fused_conf > 0.6:
        certainty = 'medium'
    elif fused_conf > 0.4:
        certainty = 'low'
    else:
        certainty = 'very_low'
    return {'recognition': best['recognition'], 'confidence': fused_conf,
            'certainty': certainty, 'response': best['response'],
            'fusion_weights': {'flow1': weight1, 'flow2': weight2}}


def fuse_results_with_spatio_temporal(result1, result2, result3, weight1, weight2, weight3):
    fused_conf = result1['confidence'] * weight1 + result2['confidence'] * weight2 + result3['confidence'] * weight3
    results = [(result1['confidence'], result1), (result2['confidence'], result2), (result3['confidence'], result3)]
    results.sort(key=lambda x: x[0], reverse=True)
    best = results[0][1]
    if fused_conf > 0.8:
        certainty = 'high'
    elif fused_conf > 0.6:
        certainty = 'medium'
    elif fused_conf > 0.4:
        certainty = 'low'
    else:
        certainty = 'very_low'
    return {'recognition': best['recognition'], 'confidence': fused_conf,
            'certainty': certainty, 'response': best['response'],
            'fusion_weights': {'flow1': weight1, 'flow2': weight2, 'spatio_temporal': weight3}}

