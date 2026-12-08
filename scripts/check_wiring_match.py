import os
import sys
import yaml

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import logging
_logger = logging.getLogger(__name__)
def _config_path(config_name, fallback_rel):
    """P327: 配置路径优先走智能配置路由，路由不可用时降级为项目内相对路径（L8 不崩）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(config_name, required=False)
        if routed:
            return routed
    except Exception as e:
        _logger.debug("_config_path 操作失败: %s", e)
    return os.path.join(_PROJECT_ROOT, *fallback_rel.split('/'))


_WIRING_PATH = _config_path('model_wiring_wiring_integrations', 'configs/model/wiring/wiring_integrations.yaml')
with open(_WIRING_PATH, 'r', encoding='utf-8') as f:
    data = yaml.safe_load(f)
    tool_names = list(data.get('tool_integrations', {}).keys())

print('wiring_integrations.yaml 中的工具集 (', len(tool_names), '个):')
for name in sorted(tool_names):
    print('  -', name)

not_degraded = [
    'common/L4_1_models/cognitive/quickstart/research/integration.py',
    'common/L4_1_models/multimodal/concept/graph/integration.py',
    'common/L4_1_models/cognitive/chinese/enhanced/integration.py',
    'common/L4_1_models/neural/real/time/weight/integration.py',
    'common/L4_1_models/cognitive/markov/cpu/integration.py',
    'common/L4_1_models/cognitive/ds4/patterns/integration.py',
    'common/L4_1_models/cognitive/event/attention/integration.py',
    'common/L4_1_models/neural/model/subspace/integration.py',
    'common/L4_0_engines/infra/hot_reload/hot/reload/integration.py',
    'common/L3_0_base/models_cognitive/verification/integration.py',
    'common/L2_0_tools/engines_toolkit/integration.py',
]

print()
print('检查未降解文件 vs 配置对应关系:')
for fpath in not_degraded:
    fname = fpath.split('/')[-2] if 'integration' in fpath else fpath.split('/')[-1].replace('.py', '')
    matched = []
    for t in tool_names:
        if fname in t or t in fpath:
            matched.append(t)
    print(' ', fpath)
    if matched:
        print('    可能匹配:', matched)
    else:
        print('    无匹配')
