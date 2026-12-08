# -*- coding: utf-8 -*-
# 编码损坏扫描 v2：更精准
import os, re, ast
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
SKIP = {'__pycache__', '.git', 'node_modules'}

suspects = []
for root, dirs, files in os.walk('src'):
    dirs[:] = [d for d in dirs if d not in SKIP]
    for f in files:
        if not f.endswith('.py'):
            continue
        fp = os.path.join(root, f)
        try:
            text = open(fp, encoding='utf-8').read()
        except Exception:
            continue
        if not text.strip():
            continue
        lines = text.splitlines()
        nlines = len(lines)
        nchars = len(text)
        maxlen = max((len(l) for l in lines), default=0)

        reasons = []
        # A 单行挤压：文件里有 class/def 关键字，但物理行数极少（说明代码被压平）
        has_code_kw = ('def ' in text or 'class ' in text)
        semicolon_density = text.count(';')
        if has_code_kw and nlines <= 5 and nchars > 200:
            reasons.append('squashed')
        # B 超长行（>400）且含代码关键字
        if maxlen > 400 and has_code_kw:
            reasons.append('longline(%d)' % maxlen)
        # C 替换字符
        if '\ufffd' in text:
            reasons.append('replacement_char')
        # D 三引号紧跟代码关键字（词边界，排除 importer 类）
        if re.search(r'"""(import |from |class |def |@\w)', text):
            reasons.append('docstring_glue')
        # E 尾部垃圾 )"""
        for l in lines:
            if re.search(r'\)"""\s*$', l) and 'r"""' not in l:
                reasons.append('trailing_garbage')
                break
        # F 定义了 class/def 但 AST 解析后模块体为空或异常少（被吞）
        if has_code_kw:
            try:
                tree = ast.parse(text)
                ndef = sum(1 for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)))
                classdef_textcount = text.count('class ') + text.count('def ')
                # 文本里有很多 def/class 但顶层 AST 一个都没有 = 被吞进 docstring
                if classdef_textcount >= 2 and ndef == 0:
                    reasons.append('defs_swallowed')
            except SyntaxError:
                reasons.append('syntax_error')

        if reasons:
            rel = os.path.relpath(fp, 'src').replace('\\', '/')
            suspects.append((rel, nlines, maxlen, ','.join(sorted(set(reasons)))))

suspects.sort(key=lambda x: -x[2])
print("疑似损坏文件: %d 个\n" % len(suspects))
print("%-60s %5s %6s %s" % ('file', 'lines', 'maxL', 'reason'))
for rel, nl, ml, r in suspects:
    print("%-60s %5d %6d %s" % (rel, nl, ml, r))
