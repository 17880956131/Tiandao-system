"""
循环依赖检测（简化版）
"""
import os
import ast
from collections import defaultdict

SRC_DIR = os.path.join('src', 'common')

def fp_to_mod(fp):
    rel = os.path.relpath(fp, SRC_DIR).replace('\\', '.').replace('/', '.')
    if rel.endswith('.__init__.py'):
        return rel[:-12]
    if rel.endswith('.py'):
        return rel[:-3]
    return rel

# 构建依赖图
graph = defaultdict(set)
modules = set()

for root, dirs, files in os.walk(SRC_DIR):
    dirs[:] = [d for d in dirs if not d.startswith('__')]
    for f in files:
        if not f.endswith('.py'):
            continue
        fp = os.path.join(root, f)
        mod = fp_to_mod(fp)
        modules.add(mod)
        try:
            with open(fp, 'r', encoding='utf-8') as fh:
                tree = ast.parse(fh.read())
        except Exception:
            continue
        for node in ast.walk(tree):
            imp = None
            if isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith('common.'):
                    imp = node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith('common.'):
                        imp = alias.name
                        break
            if imp and imp in modules:
                graph[mod].add(imp)

# Tarjan 算法找 SCC
index_counter = [0]
stack = []
lowlink = {}
index = {}
on_stack = set()
sccs = []

def strongconnect(v):
    index[v] = index_counter[0]
    lowlink[v] = index_counter[0]
    index_counter[0] += 1
    stack.append(v)
    on_stack.add(v)
    
    for w in graph.get(v, set()):
        if w not in index:
            strongconnect(w)
            lowlink[v] = min(lowlink[v], lowlink[w])
        elif w in on_stack:
            lowlink[v] = min(lowlink[v], index[w])
    
    if lowlink[v] == index[v]:
        scc = []
        while True:
            w = stack.pop()
            on_stack.remove(w)
            scc.append(w)
            if w == v:
                break
        if len(scc) > 1:
            sccs.append(scc)

import sys
sys.setrecursionlimit(10000)
for mod in sorted(modules):
    if mod not in index:
        strongconnect(mod)

sccs.sort(key=lambda x: -len(x))
print(f"总模块数: {len(modules)}")
print(f"循环依赖 SCC: {len(sccs)}")
for i, scc in enumerate(sccs[:10]):
    print(f"\nSCC-{i+1} ({len(scc)} modules):")
    for m in scc[:8]:
        print(f"  - {m}")
    if len(scc) > 8:
        print(f"  ... 还有 {len(scc)-8} 个")
