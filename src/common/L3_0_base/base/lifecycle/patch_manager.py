from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule
import copy
import hashlib
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class PatchManager(BaseModule):
    def __init__(self):
        self._patches: List[Dict[str, Any]] = []
        self._history: List[Dict[str, Any]] = []
        self._diagnosis_rules = _build_diagnosis_rules()

    def create_function_patch(self, function_name: str, patch_code: str,
                               insertion_point: str = "after",
                               description: str = "") -> Dict[str, Any]:
        patch = {
            'patch_id': self._gen_id("fp"),
            'type': 'function_replacement',
            'target': function_name,
            'insertion_point': insertion_point,
            'description': description or f"patch: {function_name}",
            'content': {
                'code': patch_code,
                'position': insertion_point,
            },
            'module': function_name.split('.')[0] if '.' in function_name else function_name,
            'created_at': time.time(),
        }
        self._patches.append(patch)
        self._history.append({'action': 'create', 'patch_id': patch['patch_id'],
                              'type': 'function_replacement', 'time': time.time()})
        return patch

    def create_parameter_patch(self, module: str, parameter: str,
                                new_value: Any, description: str = "") -> Dict[str, Any]:
        patch = {
            'patch_id': self._gen_id("pp"),
            'type': 'parameter_override',
            'target': f"{module}.{parameter}",
            'module': module,
            'parameter': parameter,
            'description': description or f"override {module}.{parameter}={new_value}",
            'content': {
                'module': module,
                'parameter': parameter,
                'new_value': new_value,
                'original_value': None,
            },
            'created_at': time.time(),
        }
        self._patches.append(patch)
        self._history.append({'action': 'create', 'patch_id': patch['patch_id'],
                              'type': 'parameter_override', 'time': time.time()})
        return patch

    def create_code_injection_patch(self, target_file: str, code_snippet: str,
                                     position: str = "end",
                                     description: str = "") -> Dict[str, Any]:
        patch = {
            'patch_id': self._gen_id("ci"),
            'type': 'code_injection',
            'target': target_file,
            'description': description or f"inject into {target_file}",
            'content': {
                'file': target_file,
                'code': code_snippet,
                'position': position,
            },
            'created_at': time.time(),
        }
        self._patches.append(patch)
        self._history.append({'action': 'create', 'patch_id': patch['patch_id'],
                              'type': 'code_injection', 'time': time.time()})
        return patch

    def create_constraint_patch(self, module: str, parameter: str,
                                  constraint: str, description: str = "") -> Dict[str, Any]:
        patch = {
            'patch_id': self._gen_id("ct"),
            'type': 'constraint_guard',
            'target': f"{module}.{parameter}",
            'module': module,
            'description': description or f"guard {module}.{parameter}: {constraint}",
            'content': {
                'module': module,
                'parameter': parameter,
                'constraint': constraint,
            },
            'created_at': time.time(),
        }
        self._patches.append(patch)
        self._history.append({'action': 'create', 'patch_id': patch['patch_id'],
                              'type': 'constraint_guard', 'time': time.time()})
        return patch

    def apply_patches_to_rna(self, rna: Dict[str, Any]) -> Dict[str, Any]:
        patched = copy.deepcopy(rna)
        instructions = patched.get('instructions', patched.get('instruction_set', []))

        for patch in self._patches:
            instructions.append({
                'type': 'patch_application',
                'patch_id': patch['patch_id'],
                'patch_type': patch['type'],
                'target': patch.get('target', ''),
                'content': patch.get('content', {}),
                'description': patch.get('description', ''),
            })

        if 'instructions' in patched:
            patched['instructions'] = instructions
        else:
            patched['instruction_set'] = instructions

        patched['patched'] = True
        patched['patch_count'] = len(self._patches)
        return patched

    def apply_patches_to_gene_sequence(self, gene_sequence: List[Dict]) -> List[Dict]:
        patched = copy.deepcopy(gene_sequence)

        for patch in self._patches:
            if patch['type'] == 'parameter_override':
                content = patch['content']
                module = content.get('module', '')
                param = content.get('parameter', '')
                new_val = content.get('new_value')

                for gene in patched:
                    if not isinstance(gene, dict):
                        continue
                    if gene.get('type') == module or gene.get('name') == param:
                        if 'parameters' in gene and isinstance(gene['parameters'], dict):
                            if param in gene['parameters']:
                                gene['parameters'][param] = new_val
                    if gene.get('name') == param:
                        gene['value'] = new_val

            elif patch['type'] == 'constraint_guard':
                content = patch['content']
                module = content.get('module', '')
                param = content.get('parameter', '')
                constraint = content.get('constraint', '')

                for gene in patched:
                    if not isinstance(gene, dict):
                        continue
                    if gene.get('type') == module:
                        if 'parameters' in gene and isinstance(gene['parameters'], dict):
                            current = gene['parameters'].get(param)
                            if current is not None:
                                gene['parameters'][f"{param}_orig"] = current
                                gene['parameters'][f"{param}_constraint"] = constraint
                                gene['parameters']['_patched_by'] = patch['patch_id']
                    if gene.get('name') == param:
                        gene['_constraint'] = constraint
                        gene['_patched_by'] = patch['patch_id']

            elif patch['type'] == 'function_replacement':
                for gene in patched:
                    if not isinstance(gene, dict):
                        continue
                    if gene.get('type') == patch.get('module', ''):
                        gene['_patch_code'] = patch['content'].get('code', '')
                        gene['_patched_by'] = patch['patch_id']

        patched.append({
            'name': '_applied_patches',
            'value': [p['patch_id'] for p in self._patches],
        })
        return patched

    def generate_patch_from_diagnosis(self, diagnosis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        issue_type = diagnosis.get('issue_type', '')
        signal = diagnosis.get('signal', diagnosis)
        errors = diagnosis.get('errors', [])

        for rule in self._diagnosis_rules:
            if rule['match'](issue_type, signal, errors, diagnosis):
                return rule['generate'](self, issue_type, signal, diagnosis)

        return None

    def generate_patches_from_anomaly(self, anomaly: Dict[str, Any]) -> List[Dict[str, Any]]:
        results = []
        energy = anomaly.get('energy', 0.5)
        entropy = anomaly.get('entropy', 0.5)
        error_rate = anomaly.get('error_rate', 0.0)
        anomalies = anomaly.get('anomalies', [])

        diagnosis_map: Dict[str, Dict] = {}

        if energy < 0.3:
            diagnosis_map['energy_low'] = {'issue_type': 'low_energy', 'energy': energy}
        if entropy > 0.7:
            diagnosis_map['entropy_high'] = {'issue_type': 'high_entropy', 'entropy': entropy}
        if error_rate > 0.1:
            diagnosis_map['error_rate_high'] = {'issue_type': 'high_error_rate',
                                                  'error_rate': error_rate}

        for anom in anomalies:
            a_type = anom.get('type', 'unknown')
            diagnosis_map.setdefault(f'anomaly_{a_type}', {
                'issue_type': 'anomaly_detected',
                'anomaly_type': a_type,
                'details': anom,
            })

        for key, diag in diagnosis_map.items():
            diag['issue_type'] = diag.get('issue_type', key)
            diag.setdefault('signal', anomaly)
            patch = self.generate_patch_from_diagnosis(diag)
            if patch:
                results.append(patch)

        return results

    def get_patch_summary(self) -> Dict[str, Any]:
        type_counts: Dict[str, int] = {}
        for p in self._patches:
            t = p.get('type', 'unknown')
            type_counts[t] = type_counts.get(t, 0) + 1

        return {
            'total_patches': len(self._patches),
            'patch_types': type_counts,
            'patch_ids': [p['patch_id'] for p in self._patches],
            'history_count': len(self._history),
            'targets': list(set(p.get('target', '') for p in self._patches)),
        }

    def validate_patch(self, patch: Dict[str, Any]) -> bool:
        required = ['patch_id', 'type', 'content']
        for r in required:
            if r not in patch:
                return False
        valid_types = {'function_replacement', 'parameter_override',
                       'code_injection', 'constraint_guard'}
        if patch['type'] not in valid_types:
            return False
        return True

    def clear_patches(self) -> None:
        self._patches.clear()
        logger.info("all patches cleared")

    def _gen_id(self, prefix: str) -> str:
        return f"{prefix}_{int(time.time()*1000)}_{hashlib.md5(str(time.time_ns()).encode()).hexdigest()[:6]}"


def _build_diagnosis_rules() -> List[Dict[str, Any]]:
    return [
        {
            'match': lambda it, s, e, d: it in ('energy_overflow', 'high_energy'),
            'generate': lambda pm, it, s, d: pm.create_constraint_patch(
                module='cognitive_matrix', parameter='max_energy',
                constraint='if energy > 1e6: energy = 1e6',
                description='guard: energy overflow'),
        },
        {
            'match': lambda it, s, e, d: it in ('low_energy',) and s.get('energy', 1) < 0.3,
            'generate': lambda pm, it, s, d: pm.create_parameter_patch(
                module='cognitive_matrix', parameter='energy_threshold',
                new_value=max(0.1, s.get('energy', 0.5) * 1.5),
                description='raise energy floor'),
        },
        {
            'match': lambda it, s, e, d: it in ('high_entropy',) and s.get('entropy', 0) > 0.7,
            'generate': lambda pm, it, s, d: pm.create_parameter_patch(
                module='cognitive_matrix', parameter='entropy_decay',
                new_value=0.95,
                description='accelerate entropy decay'),
        },
        {
            'match': lambda it, s, e, d: it in ('high_error_rate',) and d.get('error_rate', 0) > 0.1,
            'generate': lambda pm, it, s, d: pm.create_parameter_patch(
                module='environment_health', parameter='error_rate_threshold',
                new_value=0.08,
                description='tighten error tolerance'),
        },
        {
            'match': lambda it, s, e, d: it == 'anomaly_detected',
            'generate': lambda pm, it, s, d: pm.create_constraint_patch(
                module=d.get('anomaly_type', 'unknown'), parameter='guard',
                constraint='if anomaly_score > 0.8: trigger_mitigation()',
                description=f"guard: {d.get('anomaly_type', 'unknown')} anomaly"),
        },
        {
            'match': lambda it, s, e, d: it in ('memory_pressure',),
            'generate': lambda pm, it, s, d: pm.create_parameter_patch(
                module='resource_manager', parameter='max_memory_usage',
                new_value=0.7,
                description='reduce memory ceiling'),
        },
        {
            'match': lambda it, s, e, d: it in ('stagnation', 'performance_stagnation'),
            'generate': lambda pm, it, s, d: pm.create_parameter_patch(
                module='model_evolution', parameter='mutation_rate',
                new_value=0.35,
                description='increase mutation rate to escape stagnation'),
        },
    ]
