"""检查call_specs中剩余的未找到模块"""
import sys, os, logging, yaml
logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from common.L1_0_definitions.config.integrator import ConfigIntegrator
ci = ConfigIntegrator.get_instance()

call_specs_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'model', 'wiring', 'call_specs.yaml')
try:
    from common.L2_0_tools.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg('model_wiring_call_specs', required=False)
    if _routed and os.path.exists(_routed):
        call_specs_path = _routed
except Exception as e:
    _logger.debug("模块操作失败: %s", e)
with open(call_specs_path, 'r', encoding='utf-8') as f:
    call_specs = yaml.safe_load(f) or {}

print("call_specs 中未找到的模块：")
print("=" * 70)
for mod_name, specs in sorted(call_specs.items()):
    if not isinstance(specs, list):
        continue
    path = ci.get_real_module(mod_name)
    if not path:
        methods = [s.get('call_method','?') for s in specs]
        print(f"  {mod_name:<35} methods={methods}")

print("\n\ncall_specs 中方法不可调用的模块：")
print("=" * 70)
import importlib
for mod_name, specs in sorted(call_specs.items()):
    if not isinstance(specs, list):
        continue
    path = ci.get_real_module(mod_name)
    if not path:
        continue
    for spec in specs:
        call_method = spec.get('call_method', '')
        try:
            mod = importlib.import_module(path)
            classes = [getattr(mod, a) for a in dir(mod) if not a.startswith('_') and isinstance(getattr(mod, a, None), type)]
            found = any(hasattr(c, call_method) for c in classes)
            if not found and classes:
                cls_names = [c.__name__ for c in classes[:3]]
                print(f"  {mod_name:<30} method={call_method:<15} classes={cls_names}")
        except Exception as e:
            print(f"  {mod_name:<30} method={call_method:<15} import_error={str(e)[:40]}")
import logging
_logger = logging.getLogger(__name__)
