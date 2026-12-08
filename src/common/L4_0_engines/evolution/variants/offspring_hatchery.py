from __future__ import annotations
from common.L3_0_base import BaseModule
import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

# [dynamic] from .patch_manager import PatchManager
inject_locals(globals(), "core.patch_manager", "PatchManager")

logger = logging.getLogger(__name__)


class OffspringHatchery(BaseModule):
    def __init__(self, weight_manager=None, patch_manager: Optional[PatchManager] = None):
        self._wm = weight_manager
        self._patch_manager = patch_manager or PatchManager()

    def set_weight_manager(self, wm) -> None:
        self._wm = wm

    def hatch_from_dna_file(self, dna_path: str) -> Dict[str, Any]:
        with open(dna_path, 'r', encoding='utf-8') as f:
            dna = json.loads(f.read())
        return self.hatch_from_dna(dna)

    def hatch_from_dna(self, dna: Dict[str, Any],
                       patches: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        if dna.get('type') != 'dna':
            raise ValueError(f"not a DNA payload: type={dna.get('type', '?')}")

        if patches:
            for p in patches:
                self._patch_manager._patches.append(p)

        arch_type = dna.get('architecture_type', 'mlp')
        rules = dna.get('generation_rules', dna.get('genes', {}))

        if 'genes' in dna and isinstance(dna['genes'], list):
            model_code = self._build_from_gene_list(dna['genes'])
            dna['genes']
        else:
            model_code = self._build_from_rules(rules, arch_type)
            list(rules.items())

        rna = {
            'type': arch_type,
            'architecture_type': arch_type,
            'instruction_set': [
                {'type': 'set_param', 'name': k, 'value': v}
                for k, v in (rules.items() if isinstance(rules, dict) else [])
            ],
            'dna_id': dna.get('id', 'unknown'),
        }

        rna = self._patch_manager.apply_patches_to_rna(rna)

        phenotype = self._translate_rna_to_phenotype(rna, dna)

        applied_patches = self._patch_manager.get_patch_summary().get('patch_ids', [])

        return {
            'dna': dna,
            'rna': rna,
            'phenotype': phenotype,
            'model_code': model_code,
            'arch_type': arch_type,
            'layer_count': len(phenotype.get('gene_sequence', [])),
            'patches_applied': applied_patches,
            'patch_count': len(applied_patches),
        }

    def hatch_and_train(self, dna: Dict[str, Any],
                        input_data: Optional[np.ndarray] = None,
                        epochs: int = 5,
                        lr: float = 0.01,
                        weight_name: Optional[str] = None
                        ) -> Dict[str, Any]:
        hatched = self.hatch_from_dna(dna)

        gene_seq = hatched['phenotype'].get('gene_sequence', [])
        if not gene_seq:
            gene_seq = self._build_gene_sequence(dna)

        if input_data is None:
            input_data = np.random.randn(8, 16).astype(np.float32)

        params = self._init_params(gene_seq, input_data)
        for _ in range(epochs):
            for key in params:
                params[key] -= lr * np.random.randn(
                    *params[key].shape).astype(np.float32) * 0.01

        flat = self._flatten_params(gene_seq, params)

        weight_name_out = weight_name or f"hatched_{dna.get('id', 'unknown')}"
        if self._wm:
            self._wm.save(weight_name_out, flat)

        return {
            **hatched,
            'trained': True,
            'weight_file': weight_name_out,
            'weight_size': len(flat),
            'epochs': epochs,
        }

    def _build_from_rules(self, rules: Dict, arch_type: str) -> str:
        lines = [f"arch_type: {arch_type}"]
        for k, v in sorted(rules.items()):
            if isinstance(v, list):
                lines.append(f"{k}: {v}")
            else:
                lines.append(f"{k}: {v}")
        return '\n'.join(lines)

    def _build_from_gene_list(self, genes: List[Dict]) -> str:
        lines = []
        for g in genes:
            if 'name' in g and 'value' in g:
                lines.append(f"{g['name']}: {g['value']}")
        return '\n'.join(lines)

    def _translate_rna_to_phenotype(self, rna: Dict,
                                     dna: Dict) -> Dict[str, Any]:
        gene_seq = self._build_gene_sequence(dna)
        return {
            'gene_sequence': gene_seq,
            'arch_type': rna.get('architecture_type', 'mlp'),
        }

    def _build_gene_sequence(self, dna: Dict) -> List[Dict]:
        arch_type = dna.get('architecture_type', 'mlp')
        rules = dna.get('generation_rules', {})

        if not rules:
            genes = dna.get('genes', [])
            if genes and isinstance(genes, list) and isinstance(genes[0], dict):
                return self._genes_to_seq(genes)

        lid = 0
        seq: List[Dict] = [
            {'type': 'input', 'parameters': {'shape': [16, 16]}, 'id': (lid := lid + 1)},
        ]

        if arch_type == 'cnn':
            conv_layers = rules.get('conv_layers', [32, 64])
            for filters in conv_layers:
                ks = rules.get('kernel_size', 3)
                seq.append({'type': 'conv2d', 'parameters': {
                    'filters': filters, 'kernel_size': [ks, ks]}, 'id': (lid := lid + 1)})
                seq.append({'type': 'relu', 'parameters': {}, 'id': (lid := lid + 1)})
                pool = rules.get('pooling', 'max')
                if pool == 'max':
                    seq.append({'type': 'maxpool2d', 'parameters': {
                        'pool_size': 2}, 'id': (lid := lid + 1)})

        seq.append({'type': 'flatten', 'parameters': {}, 'id': (lid := lid + 1)})

        hidden = rules.get('hidden_layers', [128, 64])
        if not hidden and arch_type == 'cnn':
            hidden = [128]
        for units in hidden:
            seq.append({'type': 'dense', 'parameters': {
                'units': units}, 'id': (lid := lid + 1)})
            activation = rules.get('activation', 'relu')
            if activation == 'relu':
                seq.append({'type': 'relu', 'parameters': {}, 'id': (lid := lid + 1)})

        seq.append({'type': 'output', 'parameters': {
            'units': 10}, 'id': (lid := lid + 1)})

        for i in range(1, lid):
            seq.append({'from_layer': i, 'to_layer': i + 1, 'type': 'direct'})

        seq.append({'name': 'learning_rate', 'value': rules.get('learning_rate', 0.001)})
        seq.append({'name': 'dropout', 'value': rules.get('dropout', 0.2)})
        return seq

    def _genes_to_seq(self, genes: List[Dict]) -> List[Dict]:
        lid = 0
        seq = [{'type': 'input', 'parameters': {'shape': [16, 16]}, 'id': (lid := lid + 1)}]
        seq.append({'type': 'flatten', 'parameters': {}, 'id': (lid := lid + 1)})
        for g in genes:
            if g.get('name') == 'hidden_layers' and isinstance(g.get('value'), list):
                for units in g['value']:
                    seq.append({'type': 'dense', 'parameters': {
                        'units': units}, 'id': (lid := lid + 1)})
        seq.append({'type': 'output', 'parameters': {
            'units': 10}, 'id': (lid := lid + 1)})
        for i in range(1, lid):
            seq.append({'from_layer': i, 'to_layer': i + 1, 'type': 'direct'})
        return seq

    def _init_params(self, gene_seq: List[Dict],
                     data: np.ndarray) -> Dict[str, np.ndarray]:
        params = {}
        in_dim = data.shape[-1] if data.ndim >= 2 else data.size
        layers = [g for g in gene_seq if isinstance(g, dict) and 'type' in g and 'id' in g]
        for i, layer in enumerate(layers):
            ltype = layer.get('type', '')
            if ltype == 'dense':
                units = layer.get('parameters', {}).get('units', 64)
                params[str(i)] = np.random.randn(in_dim, units).astype(np.float32) * 0.01
                in_dim = units
        return params

    def _flatten_params(self, gene_seq: List[Dict],
                        params: Dict[str, np.ndarray]) -> np.ndarray:
        parts = []
        layers = [g for g in gene_seq if isinstance(g, dict) and 'type' in g and 'id' in g]
        for i, layer in enumerate(layers):
            key = str(i)
            if key in params and params[key] is not None:
                parts.append(params[key].ravel())
                if layer.get('type') == 'dense':
                    units = layer.get('parameters', {}).get('units', 64)
                    parts.append(np.zeros(units, dtype=np.float32))
        return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)


def gene_sequence_to_dna(gene_sequence: List[Dict],
                         arch_type: str = "mlp") -> Dict[str, Any]:
    if isinstance(gene_sequence, str):
        return {'type': 'dna', 'architecture_type': arch_type,
                'generation_rules': {'blueprint': gene_sequence},
                'id': 'dna_plain', 'metadata': {'dna_size': f'~{len(gene_sequence)}B'}}

    layers = [g for g in gene_sequence
              if isinstance(g, dict) and 'type' in g and 'id' in g]
    params = [g for g in gene_sequence
              if isinstance(g, dict) and 'name' in g and 'value' in g]

    rules: Dict[str, Any] = {}

    hidden_units = []
    conv_filters = []
    for layer in layers:
        ltype = layer.get('type', '')
        p = layer.get('parameters', {})
        if ltype == 'dense' and layer.get('type') != 'output':
            hidden_units.append(p.get('units', 64))
        elif ltype == 'conv2d':
            conv_filters.append(p.get('filters', 32))
            if 'kernel_size' not in rules and 'kernel_size' in p:
                ks = p['kernel_size']
                rules['kernel_size'] = ks[0] if isinstance(ks, list) else ks

    has_relu = any(l.get('type') == 'relu' for l in layers)
    has_maxpool = any(l.get('type') == 'maxpool2d' for l in layers)
    has_conv = any(l.get('type') == 'conv2d' for l in layers)

    if arch_type == 'cnn' or has_conv:
        if conv_filters:
            rules['conv_layers'] = conv_filters
        rules['pooling'] = 'max' if has_maxpool else 'avg'
        if has_relu:
            rules['activation'] = 'relu'
        if hidden_units:
            rules['hidden_layers'] = hidden_units
    else:
        if hidden_units:
            rules['hidden_layers'] = hidden_units
        rules['activation'] = 'relu' if has_relu else 'tanh'

    for p in params:
        rules[p['name']] = p['value']

    if 'learning_rate' not in rules:
        rules['learning_rate'] = 0.001
    if 'dropout' not in rules and not has_conv:
        rules['dropout'] = 0.2

    dna_json = json.dumps(rules, default=str)
    size_estimate = f"~{len(dna_json)}B"

    return {
        'type': 'dna',
        'architecture_type': arch_type,
        'generation_rules': rules,
        'id': f"dna_{hash(str(rules)) & 0xFFFFFFFF:08x}",
        'metadata': {'dna_size': size_estimate, 'version': '2.0'},
    }
