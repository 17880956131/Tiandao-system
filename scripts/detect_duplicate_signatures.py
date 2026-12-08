#!/usr/bin/env python3
"""同签名类检测：搜索继承相同基类的不同实现。"""
import ast
import os
import sys
from collections import defaultdict

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")

# 关键基类名关注列表
KEY_BASES = [
    "BaseModule", "BaseStage", "BaseEnsemble", "BaseBusinessSystem",
    "BaseWorldModel", "BaseMemory", "BaseCognitiveModule", "BaseMetaCognition",
    "BaseAttention", "BaseEncoder", "BaseDecoder", "BaseNeuralLayer",
    "BaseOptimizer", "BasePipeline", "BaseAgent", "BasePerception",
    "BaseStatefulMixin", "BaseEntityManager", "BaseSecurityModule",
    "BaseModel", "BaseHandler", "BaseProcessor", "BaseController",
    "nn.Module", "ABC",
]

def find_class_inheritance(root_dir):
    base_to_classes = defaultdict(list)
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
        for fname in filenames:
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(dirpath, fname)
            relpath = os.path.relpath(fpath, root_dir)
            try:
                with open(fpath, encoding="utf-8") as fh:
                    tree = ast.parse(fh.read())
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        base_name = None
                        if isinstance(base, ast.Name):
                            base_name = base.id
                        elif isinstance(base, ast.Attribute):
                            base_name = base.attr
                        if base_name:
                            base_to_classes[base_name].append((node.name, relpath))
    return base_to_classes

def main():
    base_to_classes = find_class_inheritance(SRC_DIR)

    print("=" * 70)
    print("同签名类检测 — 继承相同基类的不同实现 (≥3 个子类)")
    print("=" * 70)

    interesting = []
    for base_name in KEY_BASES:
        if base_name in base_to_classes and len(base_to_classes[base_name]) >= 3:
            interesting.append((base_name, base_to_classes[base_name]))

    for base_name, classes in sorted(interesting, key=lambda x: len(x[1]), reverse=True):
        print(f"\n  基类: {base_name} → {len(classes)} 个子类:")
        for cls_name, cls_file in classes:
            print(f"    - {cls_name} ({cls_file})")

    # 也列出继承数 >= 5 的非关键基类
    print()
    print("=" * 70)
    print("其他基类 (≥5 个子类):")
    print("=" * 70)
    for base_name in sorted(base_to_classes.keys()):
        if base_name not in KEY_BASES and len(base_to_classes[base_name]) >= 5:
            classes = base_to_classes[base_name]
            print(f"\n  基类: {base_name} → {len(classes)} 个子类:")
            for cls_name, cls_file in classes[:8]:
                print(f"    - {cls_name} ({cls_file})")
            if len(classes) > 8:
                print(f"    ... 及另外 {len(classes) - 8} 个")

    return base_to_classes

if __name__ == "__main__":
    main()
