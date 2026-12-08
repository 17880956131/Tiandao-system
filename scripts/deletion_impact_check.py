# -*- coding: utf-8 -*-
"""删除影响 / 衍射真实性检查 (诚实版, 只读不改代码)

回答的问题:
  如果删掉这 341 个连接文件, 金字塔基类能否把它们"衍射"回来?
  = 这些文件里有没有金字塔基类没有的、且被别处引用的独有逻辑?

方法 (纯静态, 客观):
  1. AST 解析每个连接文件, 统计它定义的 真实类/函数 及其代码行数
     - 区分: 真实现(有方法体) vs 纯重导出壳(只有 import + __all__)
  2. 建全仓反向引用索引: 每个连接模块被哪些 .py 文件 import
     - 分别统计: 被"其他连接文件"引用 vs 被"非连接文件(要保留的代码)"引用
  3. 判定每个连接文件删除后的后果

诚实声明的局限(必须写进报告):
  - 这是纯静态分析。动态导入(importlib 字符串)、YAML 驱动的类加载、
    getattr 反射, 本工具【抓不到】。因此真实的"被引用/会断裂"数量
    只会【比本报告更多】, 不会更少。本报告是【下界】。
"""
import os, sys, re, ast, json, yaml
from collections import defaultdict
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

SKIP_DIRS = {'__pycache__', '.git', 'node_modules', 'archive'}


def module_of(relpath):
    return relpath[:-3].replace('\\', '/').replace('/', '.')


# ---- 0. 连接文件集合 ----
# [P327] 配置驱动：优先路由查询，失败降级原路径（L8）
_cfg_path = None
try:
    _src_dir = os.path.join(os.getcwd(), 'src')
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    from common.L2_0_tools.config.config_router import get_config_path as _get_config_path
    _cfg_path = _get_config_path("wiring_index", required=False)
except Exception:  # noqa: BLE001
    _cfg_path = None
_cfg_path = _cfg_path if (_cfg_path and os.path.exists(_cfg_path)) else 'configs/model/wiring/wiring_index.yaml'
idx = yaml.safe_load(open(_cfg_path, encoding='utf-8'))
glue_modules = {}          # module_path -> file info
for g in idx['files']:
    m = g['file'][:-3].replace('/', '.')
    glue_modules[m] = g
glue_set = set(glue_modules.keys())
print("连接文件模块数: %d" % len(glue_set))


# ---- 1. 全仓 import 反向索引 ----
# importers[target_module] = set(importer_file_module)
importers = defaultdict(set)
all_src_modules = []
for dp, dirs, files in os.walk('src'):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
    for f in files:
        if not f.endswith('.py'):
            continue
        fp = os.path.join(dp, f)
        rel = os.path.relpath(fp, 'src')
        mod = module_of(rel)
        all_src_modules.append(mod)
        try:
            tree = ast.parse(open(fp, encoding='utf-8').read())
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module:
                    # 记录: 这个文件 import 了 node.module (以及 module.symbol)
                    importers[node.module].add(mod)
                    for a in node.names:
                        importers[node.module + '.' + a.name].add(mod)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    importers[a.name].add(mod)

print("全仓 .py 模块: %d, 反向索引条目: %d" % (len(all_src_modules), len(importers)))


# ---- 2. 逐连接文件: 真实定义 + 引用者 ----
def analyze_defs(fp):
    """返回 (real_classes, real_funcs, total_body_lines, is_reexport_shell, defined_names)"""
    try:
        src = open(fp, encoding='utf-8').read()
        tree = ast.parse(src)
    except Exception:
        return 0, 0, 0, True, []
    real_classes = 0
    real_funcs = 0
    body_lines = 0
    defined = []
    for node in tree.body:  # 只看顶层
        if isinstance(node, ast.ClassDef):
            defined.append(node.name)
            # 类里有没有非平凡方法
            has_real_method = False
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    bl = (sub.end_lineno or sub.lineno) - sub.lineno
                    # 非平凡: 方法体>1行 且不是纯 pass/...
                    stmts = [s for s in sub.body
                             if not isinstance(s, ast.Pass)
                             and not (isinstance(s, ast.Expr)
                                      and isinstance(s.value, (ast.Constant, ast.Str)))]
                    if stmts and bl >= 1:
                        has_real_method = True
                        body_lines += bl
            if has_real_method:
                real_classes += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.append(node.name)
            bl = (node.end_lineno or node.lineno) - node.lineno
            stmts = [s for s in node.body
                     if not isinstance(s, ast.Pass)
                     and not (isinstance(s, ast.Expr)
                              and isinstance(s.value, (ast.Constant, ast.Str)))]
            if stmts and bl >= 1:
                real_funcs += 1
                body_lines += bl
    is_shell = (real_classes == 0 and real_funcs == 0)
    return real_classes, real_funcs, body_lines, is_shell, defined


results = []
for mod, g in glue_modules.items():
    fp = 'src/' + g['file']
    if not os.path.exists(fp):
        continue
    rc, rf, bl, is_shell, defined = analyze_defs(fp)

    # 引用者: 谁 import 了这个连接模块 (模块本身 或 它定义的符号)
    refs = set()
    refs |= importers.get(mod, set())
    for name in defined:
        refs |= importers.get(mod + '.' + name, set())
    # 也检查父包 + 符号 (from parent import symbol 形式)
    parent = '.'.join(mod.split('.')[:-1])
    leaf = mod.split('.')[-1]
    refs |= importers.get(parent + '.' + leaf, set())

    refs.discard(mod)  # 排除自引用
    ext_refs = refs - glue_set        # 被"要保留的非连接文件"引用
    glue_refs = refs & glue_set       # 被"其他连接文件"引用

    results.append({
        'module': mod,
        'file': g['file'],
        'layer': g['layer'],
        'type': g['type'],
        'real_classes': rc,
        'real_funcs': rf,
        'body_lines': bl,
        'is_reexport_shell': is_shell,
        'ext_ref_count': len(ext_refs),
        'glue_ref_count': len(glue_refs),
        'ext_refs_sample': sorted(ext_refs)[:5],
    })

# ---- 3. 判定分类 ----
CAT = {
    'BREAKS_UNIQUE': [],   # 有真实独有逻辑 + 被保留代码引用 → 删了必断, 基类衍射不回来
    'ORPHAN_UNIQUE': [],   # 有真实独有逻辑 + 无人引用 → 独有但已是死码
    'SHELL_USED': [],      # 纯重导出壳 + 被引用 → 底层在别处, 可重连
    'SHELL_ORPHAN': [],    # 纯重导出壳 + 无人引用 → 真的可安全删
}
for r in results:
    if not r['is_reexport_shell']:
        if r['ext_ref_count'] > 0:
            CAT['BREAKS_UNIQUE'].append(r)
        else:
            CAT['ORPHAN_UNIQUE'].append(r)
    else:
        if r['ext_ref_count'] > 0:
            CAT['SHELL_USED'].append(r)
        else:
            CAT['SHELL_ORPHAN'].append(r)

total_unique_lines = sum(r['body_lines'] for r in results if not r['is_reexport_shell'])

print("\n" + "=" * 60)
print("删除影响 / 衍射真实性 判定结果")
print("=" * 60)
print("连接文件总数: %d" % len(results))
print("其中含【真实独有逻辑】(非纯壳): %d" % (
    len(CAT['BREAKS_UNIQUE']) + len(CAT['ORPHAN_UNIQUE'])))
print("其中【纯重导出壳】: %d" % (
    len(CAT['SHELL_USED']) + len(CAT['SHELL_ORPHAN'])))
print("这些独有逻辑总代码行数: %d 行" % total_unique_lines)
print()
print("四象限判定:")
print("  [X] BREAKS_UNIQUE 删了必断(独有逻辑+被保留代码引用): %d" % len(CAT['BREAKS_UNIQUE']))
print("      → 这些是金字塔基类【衍射不出来】的, 删了系统就少功能")
print("  [O] ORPHAN_UNIQUE 独有逻辑但当前无人引用: %d" % len(CAT['ORPHAN_UNIQUE']))
print("  [S] SHELL_USED 纯壳但被引用(底层在别处,可重连): %d" % len(CAT['SHELL_USED']))
print("  [-] SHELL_ORPHAN 纯壳且无人引用(可安全删): %d" % len(CAT['SHELL_ORPHAN']))

# 按层统计 BREAKS_UNIQUE
print("\n=== [X] 衍射不出来(删了必断) 按层分布 ===")
by_layer = defaultdict(int)
by_layer_lines = defaultdict(int)
for r in CAT['BREAKS_UNIQUE']:
    by_layer[r['layer']] += 1
    by_layer_lines[r['layer']] += r['body_lines']
for l in sorted(by_layer):
    print("  %-8s %3d 个文件, %5d 行独有逻辑" % (l, by_layer[l], by_layer_lines[l]))

# TOP 20 最关键(被引用最多 + 逻辑最多)
print("\n=== [X] 删了影响最大的 TOP 20 (被保留代码引用数 × 独有逻辑) ===")
top = sorted(CAT['BREAKS_UNIQUE'],
             key=lambda r: -(r['ext_ref_count'] * 10 + r['body_lines']))[:20]
for r in top:
    print("  %-6s %-3s 被%2d处引用 %4d行  %s" % (
        r['layer'], r['type'][:3], r['ext_ref_count'], r['body_lines'],
        r['file']))

out = {
    'note': '纯静态分析,是下界。动态/YAML导入未计入,真实断裂只会更多。',
    'total_glue': len(results),
    'summary': {k: len(v) for k, v in CAT.items()},
    'total_unique_logic_lines': total_unique_lines,
    'breaks_by_layer': dict(by_layer),
    'breaks_by_layer_lines': dict(by_layer_lines),
    'BREAKS_UNIQUE': sorted(CAT['BREAKS_UNIQUE'],
                            key=lambda r: -r['ext_ref_count']),
    'ORPHAN_UNIQUE': CAT['ORPHAN_UNIQUE'],
    'SHELL_USED': CAT['SHELL_USED'],
    'SHELL_ORPHAN': CAT['SHELL_ORPHAN'],
}
with open('configs/model/wiring/deletion_impact.json', 'w', encoding='utf-8') as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("\n写入: configs/model/wiring/deletion_impact.json")
print("\n[诚实声明] 本报告为纯静态下界。动态导入/YAML类加载/getattr反射未计入,")
print("           真实的'被引用/会断裂'只会比此更多。")
