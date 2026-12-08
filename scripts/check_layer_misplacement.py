# -*- coding: utf-8 -*-
"""扫描 L2_0_tools 中"本质是器官(推理时数据流经)却站在工具层"的错位文件
石蕊测试第3条：推理时数据流经它 → 器官 → 应在 L4
识别信号：
  器官正向: 类名含 Encoder/Decoder/Attention/Neuron/Network/WorldModel/Layer/Cell/Transformer/Embedding
           且含 forward( 方法（推理入口）
  过程排除: 类名含 Trainer/Optimizer/Exporter/Manager/Pipeline/Loader/Scheduler/Registry/Sanitizer/Bridge/Adapter
"""
import os, re, ast
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

ORGAN = re.compile(r'(Encoder|Decoder|Attention|Neuron|Network|WorldModel|Layer|'
                   r'Cell|Transformer|Embedding|Perceptor|Cortex|Matrix|Spik)', re.I)
PROCESS = re.compile(r'(Trainer|Optimizer|Exporter|Manager|Pipeline|Loader|Scheduler|'
                     r'Registry|Sanitizer|Bridge|Adapter|Integrator|Controller|'
                     r'Config|Migration|Provenance|Overlay|Diff|Sync)', re.I)

candidates = []
for root, dirs, files in os.walk('src/common/L2_0_tools'):
    dirs[:] = [d for d in dirs if d != '__pycache__']
    for f in files:
        if not f.endswith('.py') or f == '__init__.py':
            continue
        fp = os.path.join(root, f)
        try:
            text = open(fp, encoding='utf-8').read()
            tree = ast.parse(text)
        except Exception:
            continue
        has_forward = bool(re.search(r'def forward\(', text))
        organ_classes = []
        process_classes = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                if ORGAN.search(node.name) and not PROCESS.search(node.name):
                    m = sum(1 for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
                    organ_classes.append((node.name, m))
                elif PROCESS.search(node.name):
                    process_classes.append(node.name)
        # 判定为错位器官：有器官类 + 有 forward + 器官类占主导
        if organ_classes and has_forward and len(organ_classes) >= len(process_classes):
            rel = os.path.relpath(fp, 'src/common/L2_0_tools').replace('\\', '/')
            candidates.append({
                'file': rel,
                'organs': organ_classes,
                'processes': process_classes,
                'has_forward': has_forward,
            })

candidates.sort(key=lambda x: -sum(m for _, m in x['organs']))
print("L2 中疑似错位器官文件（应归位 L4）: %d 个\n" % len(candidates))
for c in candidates:
    organs = ', '.join('%s(%dm)' % (n, m) for n, m in c['organs'][:3])
    proc = (' | 混过程类: ' + ','.join(c['processes'][:2])) if c['processes'] else ''
    print("  %-46s  %s%s" % (c['file'], organs, proc))
