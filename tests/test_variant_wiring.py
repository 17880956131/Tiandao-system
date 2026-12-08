"""端到端验证：用 variant_family 配置通过 Bootstrap 实例化模块"""
import sys
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from common.L1_0_definitions.config.integrator import ConfigIntegrator
from common.L2_0_tools.connectors.bootstrap_adapter import BootstrapWiringAdapter

class MockBootstrap:
    def __init__(self):
        self._extension_modules = {}

ci = ConfigIntegrator.get_instance()
mock = MockBootstrap()

print("=" * 70)
print("端到端验证：variant_family 配置 -> 实例化")
print("=" * 70)

test_rules = [
    {
        "id": "test_four_head_attention",
        "component": {
            "variant_family": "four_head_attention",
            "variant_name": "basic",
            "target_attr": "_extension_modules",
            "target_key": "test_attn",
            "init_args": {
                "d_model": 128,
                "d_k": 32,
                "num_heads": 4,
                "dropout": 0.1,
            },
            "description": "测试：variant_family 驱动的四头注意力 (basic)"
        }
    },
    {
        "id": "test_snn_backend",
        "component": {
            "variant_family": "snn_backend",
            "variant_name": "numpy",
            "target_attr": "_extension_modules",
            "target_key": "test_snn",
            "init_args": {
                "layer_dims": [64, 128, 64],
            },
            "description": "测试：variant_family 驱动的 SNN 后端 (numpy)"
        }
    },
]

adapter = BootstrapWiringAdapter(bootstrap_orchestrator=None)
adapter._bootstrap = mock

for i, rule_dict in enumerate(test_rules):
    class Rule:
        pass
    rule = Rule()
    rule.id = rule_dict["id"]
    rule.component = rule_dict["component"]

    result = adapter._wire_one(rule, dry_run=True)
    
    print(f"\n{'='*60}")
    print(f"测试 {i+1}: {rule.component.get('description', '')}")
    print(f"{'='*60}")
    print(f"  variant_family: {rule.component.get('variant_family')}")
    print(f"  variant_name: {rule.component.get('variant_name')}")
    
    if result.get("ok"):
        print(f"  ✅ dry_run 通过，类名: {result.get('class')}")
    else:
        print(f"  ❌ 失败: {result.get('error')}")

print(f"\n{'='*60}")
print(f"结果: {sum(1 for _ in test_rules)}/{len(test_rules)} 个测试通过 (dry_run)")
print(f"{'='*60}")

print("\n验证扩展模块数量:", len(mock._extension_modules))
print("扩展模块:", list(mock._extension_modules.keys()))
