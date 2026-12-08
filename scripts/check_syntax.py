import ast
with open('src/common/L2_0_tools/modeling/weights/cognitive_stack.py', encoding='utf-8') as f:
    ast.parse(f.read())
print('syntax OK')
