import copy
import random
import time
import numpy as np
from common.L3_0_base import BaseModule


class GeneticSystem(BaseModule):
    """
    DNA/RNA/表现型 三级生物学类比遗传系统

    DNA:  存储遗传信息的蓝图（基因编码）
    RNA:  转录DNA生成系统指令集
    表现型: 根据指令集构建的实际模型
    """

    ARCH_TEMPLATES = {
        'mlp': {
            'genes': [
                {'name': 'hidden_layers', 'value': [128, 64], 'type': 'list_int'},
                {'name': 'activation', 'value': 'relu', 'type': 'categorical', 'options': ['relu', 'tanh', 'sigmoid']},
                {'name': 'learning_rate', 'value': 0.001, 'type': 'float', 'min': 1e-5, 'max': 0.1},
                {'name': 'dropout', 'value': 0.2, 'type': 'float', 'min': 0.0, 'max': 0.5},
                {'name': 'batch_size', 'value': 32, 'type': 'int', 'min': 8, 'max': 256},
            ],
            'architecture_type': 'mlp',
            'type': 'dna',
        },
        'cnn': {
            'genes': [
                {'name': 'conv_layers', 'value': [32, 64, 128], 'type': 'list_int'},
                {'name': 'kernel_size', 'value': 3, 'type': 'int', 'min': 1, 'max': 7},
                {'name': 'pooling', 'value': 'max', 'type': 'categorical', 'options': ['max', 'avg']},
                {'name': 'learning_rate', 'value': 0.001, 'type': 'float', 'min': 1e-5, 'max': 0.1},
                {'name': 'dropout', 'value': 0.3, 'type': 'float', 'min': 0.0, 'max': 0.5},
            ],
            'architecture_type': 'cnn',
            'type': 'dna',
        },
    }

    def __init__(self):
        self.generation = 0

    # ---- DNA ----

    def create_dna(self, arch_type: str) -> dict:
        template = self.ARCH_TEMPLATES.get(arch_type)
        if template is None:
            raise ValueError(f"unknown arch_type: {arch_type}, expected: {list(self.ARCH_TEMPLATES)}")
        dna = copy.deepcopy(template)
        dna['id'] = f"dna_{int(time.time()*1000)}"
        dna['created_at'] = time.time()
        return dna

    # ---- DNA → RNA ----

    def transcribe_to_rna(self, dna: dict) -> dict:
        instructions = []
        for gene in dna.get('genes', []):
            instructions.append({
                'type': gene['type'],
                'name': gene['name'],
                'content': gene['value'],
            })
        return {
            'type': dna.get('architecture_type', dna.get('type', 'unknown')),
            'architecture_type': dna.get('architecture_type', '?'),
            'instructions': instructions,
        }

    # ---- RNA → 表现型 ----

    def translate_to_phenotype(self, rna: dict) -> dict:
        weights = []
        arch = {'type': rna.get('type', 'mlp'), 'layers': []}
        for inst in rna.get('instructions', []):
            if inst['type'] in ('list_int',):
                for val in inst['content']:
                    weights.append(np.random.randn(val, val).astype(np.float32))
                    arch['layers'].append({'units': val, 'name': inst['name']})
            elif inst['type'] in ('float', 'int'):
                weights.append(np.array([inst['content']], dtype=np.float32))
                arch['layers'].append({'param': inst['name'], 'value': inst['content']})
        return {
            'type': rna.get('type', '?'),
            'weights': weights,
            'architecture': arch,
        }

    # ---- 变异 ----

    def mutate_dna(self, dna: dict, mutation_rate: float = 0.2) -> dict:
        mutated = copy.deepcopy(dna)
        for gene in mutated.get('genes', []):
            if random.random() > mutation_rate:
                continue
            gt = gene['type']
            if gt == 'float':
                r = (gene.get('max', 1.0) - gene.get('min', 0.0)) * 0.1
                gene['value'] = max(gene.get('min', -1e9), min(gene.get('max', 1e9),
                                    gene['value'] + random.uniform(-r, r)))
            elif gt == 'int':
                r = max(1, int((gene.get('max', 100) - gene.get('min', 0)) * 0.1))
                gene['value'] = max(gene.get('min', 0), min(gene.get('max', 1000),
                                    gene['value'] + random.randint(-r, r)))
            elif gt == 'list_int':
                for idx in range(len(gene['value'])):
                    if random.random() < 0.2:
                        gene['value'][idx] = max(1, gene['value'][idx] + random.randint(-16, 16))
            elif gt == 'categorical':
                opts = gene.get('options', [])
                if opts:
                    gene['value'] = random.choice(opts)
        return mutated

    # ---- 交叉 ----

    def crossover_dna(self, dna1: dict, dna2: dict) -> dict:
        offspring = copy.deepcopy(dna1)
        for i, gene in enumerate(offspring.get('genes', [])):
            if i < len(dna2.get('genes', [])) and random.random() > 0.5:
                gene['value'] = copy.deepcopy(dna2['genes'][i]['value'])
        return offspring
