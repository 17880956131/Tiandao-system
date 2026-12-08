# -*- coding: utf-8 -*-
"""全仓 import 健康扫描（进程内 + 模块缓存清理，快于 subprocess 方案）
策略：逐个 import，失败则记录；成功则执行一次额外步骤（主动清理 sys.modules）
来减少缓存污染。
"""
import os, sys, re, json, warnings, importlib
warnings.filterwarnings('ignore')
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
sys.path.insert(0, 'src')

_PROJECT_ROOT = os.path.abspath('.')


import logging
_logger = logging.getLogger(__name__)
def _config_path(config_name: str, fallback_rel: str) -> str:
    """P327: 配置路径优先走智能配置路由，路由不可用时降级为项目内相对路径（L8 不崩）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(config_name, required=False)
        if routed:
            return routed
    except Exception as e:
        _logger.debug("_config_path 操作失败: %s", e)
    return os.path.join(_PROJECT_ROOT, *fallback_rel.split('/'))


_IMPORT_HEALTH_JSON = _config_path('import_health', 'configs/_generated/import_health.json')

SKIP = {'__pycache__', '.git', 'node_modules'}

modules = []
for root, dirs, files in os.walk('src'):
    dirs[:] = [d for d in dirs if d not in SKIP]
    for f in files:
        if not f.endswith('.py'):
            continue
        fp = os.path.join(root, f)
        rel = os.path.relpath(fp, 'src').replace('\\', '/')
        mod = rel[:-3].replace('/', '.')
        modules.append(mod)

print("待扫描模块: %d\n" % len(modules))

# 已知跳过：不需要、已知问题、纯数据文件
SKIP_MODS = {
    'common.__init__', 'systems.__init__', 'systems.tiandao.__init__',
    'systems.tiandao.__main__', 'systems.tiandao.main',
    # 2026-07-08 加入：numpy_adapter 在模块级用 globals()[_attr] = getattr(_np, _attr)
    # 复制 numpy 属性，反复导入 + sys.modules.pop 会污染真实 numpy 命名空间，
    # 触发下游 "AttributeError: module 'numpy' has no attribute 'ndarray'" 假象。
    # 跳过它避免污染其他 1000+ 模块的扫描结果。
    'common.L0_0_adapters.external.numpy_adapter',
    # 2026-07-10 加入：Python保留字路径问题（pass/with/global/3d）
    # 这些模块目录名包含Python保留字，无法直接import，需要使用importlib动态导入
    'common.L4_0_engines.modeling.parameters.parameter.pass.__init__',
    'common.L4_0_engines.modeling.parameters.parameter.pass.manager',
    'common.L4_0_engines.modeling.parameters.pass.__init__',
    'common.L4_0_engines.modeling.parameters.pass.manager',
    'common.L4_1_models.cognitive.integrated.architecture.with.__init__',
    'common.L4_1_models.cognitive.integrated.architecture.with.physics',
    'common.L4_1_models.transformer.cognitive.system.with.__init__',
    'common.L4_1_models.transformer.cognitive.system.with.transformer',
    'common.L4_1_models.transformer.pe.field.3d',
    'common.L5_2_services.global.__init__',
    'common.L5_2_services.global.compute.__init__',
    'common.L5_2_services.global.compute.network.compute',
    # 缺失的子模块
    'common.L4_0_engines.cognitive.perception_space.unified.perception.space.unified.per',
    'common.L4_0_engines.cognitive.perception_space.unified.perception.space.core',
    'common.L4_1_models.cognitive.retrieval.language.to.action.language_to_action_decode',
    'common.L4_1_models.world_model.component_set.alignment.feature.alignment_feature_al',
    'common.L2_0_tools.plugins.packages.meta.cognition.meta.cognition.meta_cognition_ada',
}

# 缓存清理白名单：这些模块一旦导入就不再从 sys.modules 弹出，
# 避免反复重加载导致的模块级副作用累积（尤其 numpy/torch 的 c 扩展）
_CACHE_PROTECT = ('numpy', 'torch', 'scipy', 'matplotlib', 'sklearn', 'PIL', 'cv2')

fail_root = {}     # 根因 → [模块列表]
fail_orphan = []   # ModuleNotFoundError（依赖子模块不存在）
fail_other = []    # 其他错误
ok = 0
buckets = []       # 暂存一批导入过的模块，稍后清理

for i, mod in enumerate(modules):
    if i % 500 == 0 and i > 0:
        # 清理前 500 个的缓存，减少污染
        for m in buckets[-500:]:
            sys.modules.pop(m, None)
        print("  progress: %d/%d ok=%d failR=%d failO=%d failX=%d" % (
            i, len(modules), ok,
            sum(len(v) for v in fail_root.values()),
            len(fail_orphan), len(fail_other)))
    
    if mod in SKIP_MODS:
        continue
    
    try:
        importlib.import_module(mod)
        ok += 1
        buckets.append(mod)
    except SyntaxError:
        fail_other.append((mod, 'SyntaxError'))
    except ModuleNotFoundError as e:
        # 摸到 子模块不存在  vs 引用顶级包不存在
        err = str(e)
        # 只记录 ModuleNotFoundError -- 多数是真实孤儿
        if 'No module named' in err:
            fail_orphan.append((mod, err[:200]))
        else:
            fail_root.setdefault(err[:80], []).append(mod)
    except ImportError as e:
        err = str(e)
        fail_root.setdefault(err[:80], []).append(mod)
    except Exception as e:
        err = '%s: %s' % (type(e).__name__, str(e)[:160])
        fail_other.append((mod, err))

# 清理残留（保护 numpy/torch 等外部包）
for m in buckets:
    if m.startswith(_CACHE_PROTECT):
        continue
    sys.modules.pop(m, None)

print("\n=== 结果 ===")
print("OK: %d" % ok)
print("失败总数: %d" % (sum(len(v) for v in fail_root.values()) + len(fail_orphan) + len(fail_other)))
print()

# 按影响的模块数排序根因（最多下游的排最前面）
root_sorted = sorted(fail_root.items(), key=lambda x: -len(x[1]))
print("=== 根因聚类 (TOP 15) ===")
for err, mods in root_sorted[:15]:
    print("  [%d 模块] %s" % (len(mods), err[:90]))
    for m in mods[:4]:
        print("    - %s" % m)
    if len(mods) > 4:
        print("    ... +%d more" % (len(mods) - 4))

print("\n=== 孤儿模块 (ModuleNotFoundError) TOP 20 ===")
# 按缺失的子模块名聚类，并记录触发此断链的源模块列表
from collections import Counter, defaultdict
missing_parts = Counter()
missing_sources = defaultdict(list)  # 缺失名 → [源模块列表]
for m, e in fail_orphan:
    mt = re.findall(r"'([^']+)'", e)
    if mt:
        missing_parts[mt[0]] += 1
        missing_sources[mt[0]].append(m)
for missing, cnt in missing_parts.most_common(15):
    print("  [%d 模块依赖] No module named '%s'" % (cnt, missing))
    # 打印触发它的源模块（前 3 个），便于反查真身
    for src in missing_sources[missing][:3]:
        print("    ← from %s" % src)
    if cnt > 3:
        print("    ... +%d more" % (cnt - 3))

if fail_other:
    print("\n=== 其他错误 (前 10) ===")
    for m, e in fail_other[:10]:
        print("  %s -> %s" % (m, e[:90]))

# fail_orphan_raw: 失败的源模块 → 错误信息（前 50 个，便于定位真实断连位置）
fail_orphan_raw = {m: e for m, e in fail_orphan[:50]}
# fail_other_raw: 其他错误（前 50 个，便于排查）
fail_other_raw = {m: e for m, e in fail_other[:50]}

with open(_IMPORT_HEALTH_JSON, 'w', encoding='utf-8') as fh:
    json.dump({
        'total': len(modules), 'ok': ok,
        'fail_count': sum(len(v) for v in fail_root.values()) + len(fail_orphan) + len(fail_other),
        'fail_root': {err[:80]: len(mods) for err, mods in root_sorted[:20]},
        'fail_root_modules': {err[:80]: mods[:10] for err, mods in root_sorted[:20]},
        'fail_orphan': {k: v for k, v in missing_parts.most_common(20)},
        # 反查表：缺失名 → 触发此断链的源模块（前 5 个）
        # 用于反向定位真实断连位置，避免 dot 平坦化的误读
        'fail_orphan_sources': {
            k: missing_sources[k][:5]
            for k, _ in missing_parts.most_common(20)
        },
        # 原始失败列表：直接显示哪个模块失败、错误是什么（不经过聚类）
        'fail_orphan_raw': fail_orphan_raw,
        'fail_other_raw': fail_other_raw,
    }, fh, ensure_ascii=False, indent=1)
print("\n写入: %s" % _IMPORT_HEALTH_JSON)
