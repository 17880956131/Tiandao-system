import json
import os
import sys
from collections import Counter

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


_AB_PATH = _config_path('ab_classification', 'configs/wiring/ab_classification.json')
if not os.path.exists(_AB_PATH):
    print('接线型 A/B 分类输入不存在，安全检查退出。')
    print('  期望输入: %s' % _AB_PATH)
    print('  说明: A/B 分类为一次性治理产物（见 configs/model/wiring/wiring_migration.yaml），'
          '分类器脚本已归档，不再生成。')
    sys.exit(0)

with open(_AB_PATH, 'r', encoding='utf-8') as f:
    data = json.load(f)

a_files = [f for f in data['files'] if f['verdict'] == 'A']

def is_degraded(fpath):
    if not os.path.exists(fpath):
        return True
    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    return ('已降解' in content or '薄壳' in content or 'deprecated' in content.lower() 
            or '重导出' in content or 're-export' in content.lower() or 'DEPRECATED' in content)

# 找出文件名包含 integration / bridge / registry / orchestrator 的A类文件
keywords = ['integration', 'bridge', 'registry', 'orchestrator', 'pipeline', 'coordinator', 'dispatcher']
keyword_files = []
for f in a_files:
    basename = os.path.basename(f['file']).lower()
    for kw in keywords:
        if kw in basename:
            keyword_files.append((kw, f))
            break

print('接线型关键词A类文件统计:')
print()
kw_counts = Counter(kw for kw, f in keyword_files)
for kw, count in sorted(kw_counts.items(), key=lambda x: -x[1]):
    print('  %s: %d个' % (kw, count))

print()
print('未降解的接线型文件:')
not_degraded_wiring = []
for kw, f in keyword_files:
    fpath = os.path.join('src', f['file'])
    if not is_degraded(fpath):
        not_degraded_wiring.append((kw, f))
        
print('  总数:', len(not_degraded_wiring), '个')
print()
for kw, f in sorted(not_degraded_wiring, key=lambda x: x[1]['lines']):
    print('  [%-12s] %4d行  cls=%d  func=%d  %s' % (kw, f['lines'], f['n_classes'], f['n_funcs'], f['file']))
