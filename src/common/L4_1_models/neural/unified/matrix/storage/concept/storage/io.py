# -*- coding: utf-8 -*-
"""概念矩阵存储 — I/O 持久化"""

import torch
import json
from pathlib import Path


from common.L3_0_base import BaseModule
class ConceptStorageIO(BaseModule):
    """概念矩阵存储的 save/load 操作"""

    def save_storage(self, path: str):
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            'unified_matrix': self.unified_matrix,
            'concept_embeddings': self.concept_embeddings,
            'input_projection': self.input_projection.state_dict(),
            'output_projection': self.output_projection.state_dict(),
            'concept_counter': self.concept_counter,
            'concept_subnetworks': {k: v['index'] for k, v in
                                    self.concept_subnetworks.items()}
        }, save_dir / "concept_matrix.pt")
        with open(save_dir / "concept_info.json", 'w') as f:
            json.dump({
                'input_dim': self.input_dim, 'hidden_dim': self.hidden_dim,
                'concept_dim': self.concept_dim, 'num_concepts': self.num_concepts,
                'concept_counter': self.concept_counter,
                'concept_names': list(self.concept_subnetworks.keys())
            }, f, indent=2)
        print(f"[ConceptMatrixStorage] saved to {path}")

    def load_storage(self, path: str):
        checkpoint = torch.load(Path(path) / "concept_matrix.pt")
        self.unified_matrix = checkpoint['unified_matrix']
        self.concept_embeddings = checkpoint['concept_embeddings']
        self.input_projection.load_state_dict(checkpoint['input_projection'])
        self.output_projection.load_state_dict(checkpoint['output_projection'])
        self.concept_counter = checkpoint['concept_counter']
        with open(Path(path) / "concept_info.json", 'r') as f:
            info = json.load(f)
        self.input_dim = info['input_dim']
        self.hidden_dim = info['hidden_dim']
        self.concept_dim = info['concept_dim']
        self.num_concepts = info['num_concepts']
        import torch.nn as nn
        for name in info['concept_names']:
            if name not in self.concept_subnetworks:
                subnet = nn.Sequential(nn.Linear(self.concept_dim, self.hidden_dim),
                                      nn.ReLU(), nn.Linear(self.hidden_dim, self.concept_dim))
                idx = checkpoint['concept_subnetworks'].get(name, -1)
                self.concept_subnetworks[name] = {'module': subnet, 'index': idx}
        print(f"[ConceptMatrixStorage] loaded from {path}")
