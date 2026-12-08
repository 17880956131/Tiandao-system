import copy
import hashlib
import json
import os
import random
import time
import tempfile

from common.L4_0_engines.evolution.genetics.genetic_system import GeneticSystem


class EnhancedGeneticSystem(GeneticSystem):
    """
    增强版遗传系统：KB级DNA打包传输 + 动态代码生成

    DNA  → 存储生成规则（KB级）
    RNA  → 动态生成模型实例
    表现型 → 根据指令构建的实际模型
    """

    ARCH_TEMPLATES = {
        'mlp': {
            'generation_rules': {
                'hidden_layers': [128, 64],
                'activation': 'relu',
                'learning_rate': 0.001,
                'dropout': 0.2,
                'batch_size': 32,
            },
            'architecture_type': 'mlp',
            'type': 'dna',
            'metadata': {'dna_size': '~2KB', 'version': '2.0'},
        },
        'cnn': {
            'generation_rules': {
                'conv_layers': [32, 64, 128],
                'kernel_size': 3,
                'pooling': 'max',
                'learning_rate': 0.001,
                'dropout': 0.3,
            },
            'architecture_type': 'cnn',
            'type': 'dna',
            'metadata': {'dna_size': '~1.5KB', 'version': '2.0'},
        },
    }

    def __init__(self):
        super().__init__()

    def create_dna(self, arch_type: str) -> dict:
        template = self.ARCH_TEMPLATES.get(arch_type)
        if template is None:
            raise ValueError(f"unknown arch_type: {arch_type}")
        dna = copy.deepcopy(template)
        dna['id'] = f"edna_{int(time.time()*1000)}"
        dna['created_at'] = time.time()
        return dna

    def transcribe_to_rna(self, dna: dict) -> dict:
        instruction_set = []
        rules = dna.get('generation_rules', {})
        dtype_map = {
            'hidden_layers': 'create_layers', 'conv_layers': 'create_conv_layers',
            'activation': 'set_activation', 'learning_rate': 'set_hyperparam',
            'dropout': 'set_hyperparam', 'pooling': 'set_pooling',
            'kernel_size': 'set_hyperparam', 'batch_size': 'set_hyperparam',
        }
        for name, value in rules.items():
            instruction_set.append({
                'type': dtype_map.get(name, 'set_param'),
                'name': name,
                'value': value,
            })
        return {
            'type': dna.get('architecture_type', dna.get('type', 'unknown')),
            'architecture_type': dna.get('architecture_type', '?'),
            'instruction_set': instruction_set,
        }

    def mutate_dna(self, dna: dict, mutation_rate: float = 0.2) -> dict:
        mutated = copy.deepcopy(dna)
        rules = mutated.get('generation_rules', {})
        for key, val in rules.items():
            if random.random() > mutation_rate:
                continue
            if isinstance(val, list):
                for idx in range(len(val)):
                    if random.random() < 0.2:
                        val[idx] = max(1, val[idx] + random.randint(-16, 16))
            elif isinstance(val, float):
                val = val + random.uniform(-val * 0.1, val * 0.1)
                rules[key] = max(1e-6, val)
            elif isinstance(val, int):
                rules[key] = max(1, val + random.randint(-1, 1))
            elif isinstance(val, str):
                opts = ['relu', 'tanh', 'sigmoid'] if key == 'activation' else ['max', 'avg']
                rules[key] = random.choice(opts)
        return mutated

    def crossover_dna(self, dna1: dict, dna2: dict) -> dict:
        offspring = copy.deepcopy(dna1)
        rules1 = dna1.get('generation_rules', {})
        rules2 = dna2.get('generation_rules', {})
        for key in rules1:
            if key in rules2 and random.random() > 0.5:
                offspring['generation_rules'][key] = copy.deepcopy(rules2[key])
        return offspring

    def package_dna_for_transfer(self, dna: dict, name: str = "dna_package") -> str:
        payload = json.dumps(dna, default=str, ensure_ascii=False)
        sha = hashlib.sha256(payload.encode()).hexdigest()[:12]
        tmpdir = tempfile.gettempdir()
        path = os.path.join(tmpdir, f"{name}_{sha}.json")
        with open(path, 'w', encoding='utf-8') as f:
            f.write(payload)
        return path

    def extract_dna_from_package(self, path: str) -> dict:
        if not os.path.exists(path):
            return None
        with open(path, 'r', encoding='utf-8') as f:
            return json.loads(f.read())

    def get_genetic_summary(self, dna: dict) -> dict:
        rules = dna.get('generation_rules', {})
        return {
            'architecture_type': dna.get('architecture_type', '?'),
            'dna_size': dna.get('metadata', {}).get('dna_size', '?'),
            'generation_rules_count': len(rules),
            'rules': dict(rules),
        }
