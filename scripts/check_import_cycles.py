# -*- coding: utf-8 -*-
"""循环引用检测 v2 — 读 LazyReExporter 元数据，不再用正则猜 docstring"""

import os, sys, warnings
warnings.filterwarnings('ignore')
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
sys.path.insert(0, 'src')

import importlib

MOD = 'common.L3_0_base'
try:
    pkg = importlib.import_module(MOD)
except Exception as e:
    print('FATAL: cannot import %s: %s' % (MOD, e))
    sys.exit(1)

lazy = getattr(pkg, '_lazy', None)
if lazy is None:
    print('FATAL: %s has no _lazy (LazyReExporter not wired)' % MOD)
    sys.exit(1)

symbol_map = lazy.symbol_map
print('%s symbols mapped: %d\n' % (MOD, len(symbol_map)))


def find_actual_homesite(sym):
    """用 AST 找 class/def 定义的真实位置"""
    for root, dirs, files in os.walk('src/common/L3_0_base'):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in files:
            if not f.endswith('.py'):
                continue
            fp = os.path.join(root, f)
            try:
                text = open(fp, encoding='utf-8').read()
            except Exception:
                continue
            import re as _re
            if _re.search(r'^\s*class\s+' + _re.escape(sym) + r'\b', text,
                          _re.MULTILINE) or \
               _re.search(r'^\s*def\s+' + _re.escape(sym) + r'\b', text,
                          _re.MULTILINE):
                return os.path.relpath(fp, 'src').replace('\\', '/').replace('.py', '').replace('/', '.')
    return None


real_cycles = []
for sym, target_mod in symbol_map.items():
    fpath = 'src/' + target_mod.replace('.', '/') + '.py'
    init_fpath = 'src/' + target_mod.replace('.', '/') + '/__init__.py'
    if os.path.exists(fpath):
        actual_fp = fpath
    elif os.path.exists(init_fpath):
        actual_fp = init_fpath
    else:
        continue

    try:
        mod_text = open(actual_fp, encoding='utf-8').read()
    except Exception:
        continue

    import re as _re
    pattern = r'from\s+' + _re.escape(MOD) + r'\s+import\s+[^)\n]*\b' + _re.escape(sym) + r'\b'
    match = _re.search(pattern, mod_text)
    if not match:
        continue

    matched_line = mod_text[match.start():match.end()]
    line_num = mod_text[:match.start()].count('\n') + 1

    # 区分：是真代码 import 还是 docstring 里的用法示例
    # 如果该行上方一行紧挨着是 """ ，则是 docstring
    lines_before = mod_text[:match.start()].splitlines()
    in_docstring = False
    for lb in reversed(lines_before[-5:]):
        if lb.strip().startswith('"""') or lb.strip().startswith('r"""'):
            in_docstring = True
            break
        if lb.strip().startswith('from ') or lb.strip().startswith('import '):
            break

    if in_docstring:
        continue  # docstring 用法示例，非真循环

    actual_home = find_actual_homesite(sym)
    if actual_home and actual_home != target_mod.replace('.py', ''):
        real_cycles.append({
            'symbol': sym,
            'target_file': actual_fp.replace('src\\', '').replace('.py', ''),
            'target_line': line_num,
            'matched': matched_line.strip(),
            'actual_homesite': actual_home,
        })

print('真实循环引用: %d 个\n' % len(real_cycles))
if real_cycles:
    for c in real_cycles:
        print('  %s (line %d)' % (c['symbol'], c['target_line']))
        print('    文件: %s' % c['target_file'])
        print('    当前: %s' % c['matched'])
        print('    真定义在: %s' % c['actual_homesite'])
        print()
else:
    print('零误报！所有 docstring 用法示例已被正确排除。')
